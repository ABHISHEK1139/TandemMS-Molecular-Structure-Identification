"""Build Kaggle GPU Training Kernel for CASMI26 v23 Peak-Token + 2D GINE Graph Scorer.

Generates `kaggle_v23_train/train_v23_kernel.py` + `kernel-metadata.json`.
Single source of truth: embeds `src/models/v23_peak_graph.py` verbatim and
strictly excludes the 400 `timstoof_holdout` InChIKey14s so local holdout
evaluation stays 100% leak-free.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "kernels/07_pending_and_unsubmitted/kaggle_v23_train"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_holdout_keys() -> list[str]:
    rec_path = ROOT / "artifacts" / "timstoof_holdout" / "records.jsonl"
    if not rec_path.is_file():
        raise FileNotFoundError(f"Missing holdout records: {rec_path}")
    keys = []
    for line in rec_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            if "key14" in obj:
                keys.append(str(obj["key14"]))
    return sorted(set(keys))


def build_v23_train_kernel() -> tuple[Path, Path]:
    model_src = (ROOT / "src" / "models" / "v23_peak_graph.py").read_text(encoding="utf-8")
    model_src = (
        model_src.replace("from __future__ import annotations\r\n", "")
        .replace("from __future__ import annotations\n", "")
    )
    holdout_keys = load_holdout_keys()

    train_body = f'''# -*- coding: utf-8 -*-
"""CASMI26 v23 Training Kernel: High-Res Peak-Token Transformer + 2D GINE Graph + Multi-FP."""
from __future__ import annotations

import ast
import collections
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

T0 = time.time()


def log(*a):
    print(*a, flush=True)


def heartbeat():
    while True:
        time.sleep(60)
        log(f"HEARTBEAT {{round(time.time() - T0)}}s")


threading.Thread(target=heartbeat, daemon=True).start()

log("ENV python", sys.version.split()[0], "| torch", torch.__version__,
    "| cuda", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")

try:
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    wh = sorted(Path("/kaggle/input").rglob("rdkit-*.whl"))
    assert wh, "rdkit wheel dataset not attached"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wh[0].parent), "rdkit==2026.03.3"], check=True)
    from rdkit import Chem, RDLogger, rdBase
    RDLogger.DisableLog("rdApp.*")
log("RDKit", rdBase.rdkitVersion)

# ===== EMBEDDED MODEL MODULE: src/models/v23_peak_graph.py =====
{model_src}
# ===== END EMBEDDED MODEL MODULE =====

HOLDOUT_EXCLUDE_KEYS = set({json.dumps(holdout_keys)})

CFG = {{
    "seed": 20261112,
    "fp_bits": FP_TOTAL_BITS,
    "max_peaks": MAX_PEAKS,
    "min_peaks": 3,
    "width": 256,
    "heads": 8,
    "layers": 4,
    "embedding": 256,
    "gnn_hidden": 128,
    "gnn_layers": 4,
    "n_freq": 14,
    "dropout": 0.1,
    "temperature": 0.08,
    "aux_weight": 0.5,
    "fp_score_weight": 2.0,
    "batch_size": 96,
    "hard_negatives": 24,
    "negative_pool": 128,
    "epochs": 32,
    "steps_per_epoch": 600,
    "timstof_frac": 0.70,
    "patience": 6,
    "lr": 2.5e-4,
    "weight_decay": 1e-4,
    "val_fraction": 0.05,
    "val_candidates": 256,
    "max_validation_molecules": 1000,
    "train_budget_s": 52 * 60,
}}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def discover_sources() -> list[tuple[str, Path]]:
    train_hits = sorted(Path("/kaggle/input").rglob("train.parquet"))
    assert train_hits, "competition train.parquet not found under /kaggle/input"
    sources = [("comp", train_hits[0])]
    for mb in sorted(Path("/kaggle/input").rglob("spectra.parquet")):
        if "massbank" in str(mb).lower():
            sources.append(("massbank", mb))
            break
    log("Sources:", [(s, str(p)) for s, p in sources])
    return sources


ALIASES = {{
    "smiles": ["smiles", "canonical_smiles", "normalized_smiles"],
    "mzs": ["ms2_mzs", "mzs"],
    "intensities": ["ms2_normalized_intensities", "intensities"],
    "precursor": ["precursor_mz"],
    "adduct": ["adduct"],
    "mode": ["ionization_mode", "ion_mode"],
    "ce": ["collision_energy_ev", "collision_energy"],
    "instr": ["instrument_type"],
}}


def prepare_cache(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    sources = discover_sources()

    smiles_cache = {{}}
    molecules = {{}}  # key14 -> (can_smi, formula, mass, fp_packed, n_masks, eu, ev, em)
    rows = []
    reject = collections.Counter()
    seen_digest = set()

    px = open(work / "peaks.bin", "wb")
    mx = open(work / "metadata.bin", "wb")
    try:
        for src_idx, (src_name, path) in enumerate(sources):
            accepted, total = 0, 0
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=8192):
                df = batch.to_pandas()
                cmap = {{k: next((c for c in names if c in df.columns), None) for k, names in ALIASES.items()}}
                if not all(cmap[k] for k in ("smiles", "mzs", "intensities", "precursor")):
                    log("Skipping", path, "missing columns", cmap)
                    break
                n_b = len(df)
                col_smi = df[cmap["smiles"]].tolist()
                col_mzs = df[cmap["mzs"]].tolist()
                col_int = df[cmap["intensities"]].tolist()
                col_prc = df[cmap["precursor"]].tolist()
                col_add = df[cmap["adduct"]].tolist() if cmap["adduct"] else [""] * n_b
                col_mod = df[cmap["mode"]].tolist() if cmap["mode"] else [""] * n_b
                col_ce = df[cmap["ce"]].tolist() if cmap["ce"] else [None] * n_b
                col_ins = df[cmap["instr"]].tolist() if cmap["instr"] else [""] * n_b
                for smi_raw, mzs, ints, prc_raw, ad, mo, ce, inst in zip(
                    col_smi, col_mzs, col_int, col_prc, col_add, col_mod, col_ce, col_ins
                ):
                    total += 1
                    smi = str(smi_raw or "")
                    if not smi:
                        reject["invalid_structure"] += 1
                        continue
                    try:
                        if smi not in smiles_cache:
                            try:
                                smiles_cache[smi] = featurize_structure_v23(smi)
                            except Exception:
                                smiles_cache[smi] = None
                        st = smiles_cache[smi]
                        if st is None:
                            reject["invalid_structure"] += 1
                            continue
                        key14 = st[0]
                        if key14 in HOLDOUT_EXCLUDE_KEYS:
                            reject["excluded_holdout"] += 1
                            continue
                        prec = float(prc_raw)
                        if not np.isfinite(prec) or prec <= 0:
                            reject["invalid_precursor"] += 1
                            continue
                        pk, length = featurize_peaks(mzs, ints, prec, CFG["max_peaks"])
                        if length < CFG["min_peaks"]:
                            reject["too_few_peaks"] += 1
                            continue
                        mt, ai = featurize_metadata(prec, ad, mo, ce, inst)
                        digest = hashlib.sha256(key14.encode() + pk.astype("<f2").tobytes() + mt.astype("<f4").tobytes() + bytes([ai])).digest()
                        if digest in seen_digest:
                            reject["duplicate_spec"] += 1
                            continue
                        seen_digest.add(digest)
                        if key14 not in molecules:
                            molecules[key14] = st[1:]
                        pk.astype("<f2").tofile(px)
                        mt.astype("<f4").tofile(mx)
                        is_tims = int("timstof" in str(inst).lower())
                        rows.append((key14, length, ai, src_idx, is_tims))
                        accepted += 1
                    except Exception:
                        reject["invalid_spectrum"] += 1
            log(f"PREPARED {{src_name}}: {{accepted:,}}/{{total:,}} accepted ({{round(time.time()-T0,1)}}s)")
    finally:
        px.close()
        mx.close()

    keys = sorted(molecules)
    lookup = {{k: i for i, k in enumerate(keys)}}
    n_mol = len(keys)

    mol_rows = []
    fp_arr = np.empty((n_mol, FP_PACKED_BYTES), dtype=np.uint8)
    node_off = np.zeros(n_mol + 1, dtype=np.int64)
    edge_off = np.zeros(n_mol + 1, dtype=np.int64)
    nm_list, eu_list, ev_list, em_list = [], [], [], []
    for i, k in enumerate(keys):
        can_smi, form, mass, fp_p, nm, eu, ev, em = molecules[k]
        mol_rows.append((k, can_smi, form, mass))
        fp_arr[i] = fp_p
        node_off[i + 1] = node_off[i] + len(nm)
        edge_off[i + 1] = edge_off[i] + len(eu)
        nm_list.append(nm)
        eu_list.append(eu)
        ev_list.append(ev)
        em_list.append(em)

    del molecules, smiles_cache
    gc.collect()

    mol_df = pd.DataFrame(mol_rows, columns=["key", "smiles", "formula", "mass"])
    spec_df = pd.DataFrame(rows, columns=["key", "length", "adduct_id", "source", "is_timstof"])
    spec_df["mol_idx"] = spec_df["key"].map(lookup)

    comp_keys = sorted(spec_df.loc[spec_df["source"].eq(0), "key"].unique())
    order = sorted(comp_keys, key=lambda k: hashlib.sha256((str(CFG["seed"]) + k).encode()).hexdigest())
    n_val = max(50, int(len(comp_keys) * CFG["val_fraction"]))
    val_set = set(order[:n_val])
    mol_df["split"] = ["validation" if k in val_set else "train" for k in keys]
    spec_df["split"] = spec_df["key"].map(dict(zip(mol_df["key"], mol_df["split"])))

    mol_df.to_parquet(work / "molecules.parquet", index=False)
    spec_df.to_parquet(work / "spectra.parquet", index=False)
    np.save(work / "fp_packed.npy", fp_arr)
    np.savez(
        work / "graph_csr.npz",
        node_off=node_off,
        edge_off=edge_off,
        node_masks=np.concatenate(nm_list),
        edge_u=np.concatenate(eu_list),
        edge_v=np.concatenate(ev_list),
        edge_masks=np.concatenate(em_list),
    )
    audit = {{
        "spectra": len(spec_df),
        "molecules": len(mol_df),
        "validation_molecules": len(val_set),
        "excluded_holdout_keys": len(HOLDOUT_EXCLUDE_KEYS),
        "rejected": dict(reject),
    }}
    (work.parent / "v23_data_audit.json").write_text(json.dumps(audit, indent=2))
    (work.parent / "v23_config.json").write_text(json.dumps(CFG, indent=2))
    log("DATA_AUDIT", json.dumps(audit))
    return audit


def hard_pools(mol_df: pd.DataFrame, allowed: np.ndarray, count: int) -> dict[int, np.ndarray]:
    allowed = np.asarray(allowed)
    groups = collections.defaultdict(list)
    formulas = mol_df["formula"].values
    masses = mol_df["mass"].values
    for i in allowed:
        groups[formulas[i]].append(int(i))
    order = allowed[np.argsort(masses[allowed], kind="stable")]
    s_masses = masses[order]
    pools = {{}}
    for i in allowed:
        same = [j for j in groups[formulas[i]] if j != i]
        pos = int(np.searchsorted(s_masses, masses[i]))
        nearby = order[max(0, pos - count) : min(len(order), pos + count + 1)].tolist()
        nearby.sort(key=lambda j: (abs(masses[j] - masses[i]), j))
        seen = {{int(i)}}
        out = []
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(j)
            if len(out) >= count:
                break
        pools[int(i)] = np.asarray(out, dtype=np.int64)
    return pools


class V23MemDataset:
    def __init__(self, work: Path):
        self.mol = pd.read_parquet(work / "molecules.parquet")
        self.spec = pd.read_parquet(work / "spectra.parquet")
        n = len(self.spec)
        self.x = np.memmap(work / "peaks.bin", mode="r", dtype="<f2", shape=(n, CFG["max_peaks"], 4))
        self.meta = np.memmap(work / "metadata.bin", mode="r", dtype="<f4", shape=(n, 5))
        self.fp_packed = np.load(work / "fp_packed.npy")
        g = np.load(work / "graph_csr.npz")
        self.node_off = g["node_off"]
        self.edge_off = g["edge_off"]
        self.node_masks = g["node_masks"]
        self.edge_u = g["edge_u"]
        self.edge_v = g["edge_v"]
        self.edge_masks = g["edge_masks"]
        self.lengths = self.spec["length"].values
        self.adduct = self.spec["adduct_id"].values
        self.by_mol = {{int(i): g2.index.to_numpy() for i, g2 in self.spec.groupby("mol_idx", sort=False)}}
        self.train_all = np.where(self.mol["split"].eq("train"))[0]
        tims_mols = set(self.spec.loc[self.spec["is_timstof"].eq(1) & self.spec["split"].eq("train"), "mol_idx"].unique())
        self.train_tims = np.array(sorted(tims_mols), dtype=np.int64)
        other_mols = set(self.train_all.tolist()) - tims_mols
        self.train_other = np.array(sorted(other_mols), dtype=np.int64)
        self.val = np.where(self.mol["split"].eq("validation"))[0]
        log(f"Splits: train_all={{len(self.train_all):,}} (tims={{len(self.train_tims):,}}, other={{len(self.train_other):,}}), val={{len(self.val):,}}")

    def spec_batch(self, rows: np.ndarray, device: torch.device, augment: bool = False):
        x = torch.tensor(np.asarray(self.x[rows]), device=device, dtype=torch.float32)
        if augment:
            it = (x[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            x[:, :, 1] = it.sqrt()
            x[:, :, 2] = torch.log1p(100.0 * it) / np.log(101.0)
        return (
            x,
            torch.tensor(self.lengths[rows], device=device, dtype=torch.long),
            torch.tensor(np.asarray(self.meta[rows]), device=device, dtype=torch.float32),
            torch.tensor(self.adduct[rows], device=device, dtype=torch.long),
        )

    def mol_batch(self, mol_ids: np.ndarray, device: torch.device):
        fp_u = unpack_bits(self.fp_packed[mol_ids], FP_TOTAL_BITS)
        fp_t = torch.from_numpy(fp_u).to(device)
        nms, eus, evs, ems, bvecs = [], [], [], [], []
        off = 0
        for g_idx, mid in enumerate(mol_ids):
            ns, ne = int(self.node_off[mid]), int(self.node_off[mid + 1])
            es, ee = int(self.edge_off[mid]), int(self.edge_off[mid + 1])
            n_a = ne - ns
            nms.append(self.node_masks[ns:ne])
            bvecs.append(np.full(n_a, g_idx, dtype=np.int64))
            if ee > es:
                eus.append(self.edge_u[es:ee].astype(np.int64) + off)
                evs.append(self.edge_v[es:ee].astype(np.int64) + off)
                ems.append(self.edge_masks[es:ee].astype(np.int32))
            off += n_a
        nm_t = torch.from_numpy(np.concatenate(nms)).to(device)
        if eus:
            ei_t = torch.from_numpy(np.stack([np.concatenate(eus), np.concatenate(evs)], axis=0)).to(device)
            em_t = torch.from_numpy(np.concatenate(ems)).to(device)
        else:
            ei_t = torch.empty((2, 0), device=device, dtype=torch.long)
            em_t = torch.empty((0,), device=device, dtype=torch.int32)
        b_t = torch.from_numpy(np.concatenate(bvecs)).to(device)
        return fp_t, nm_t, ei_t, em_t, b_t


@torch.inference_mode()
def evaluate_val(model: PeakGraphScorerV23, data: V23MemDataset, candidates: dict[int, np.ndarray], device: torch.device) -> float:
    model.eval()
    mrrs = []
    for i, ids in candidates.items():
        sr = data.by_mol[i]
        sr = sr[data.spec["source"].values[sr] == 0]
        if not len(sr):
            continue
        z_sum, p_sum, n = 0.0, 0.0, 0
        for st in range(0, len(sr), CFG["batch_size"]):
            b = sr[st : st + CFG["batch_size"]]
            z, p = model.encode_spectra(*data.spec_batch(b, device))
            z_sum = z_sum + z.sum(0)
            p_sum = p_sum + p.sum(0)
            n += len(b)
        fp_t, nm_t, ei_t, em_t, b_t = data.mol_batch(ids, device)
        gx, gea = model.unpack_graph_masks(nm_t, em_t)
        zm = model.encode_molecules(fp_t, gx, ei_t, gea, b_t)
        scores = ((zm @ (z_sum / n)) / CFG["temperature"] + CFG["fp_score_weight"] * (fp_t @ (p_sum / n)) / CFG["fp_bits"]).cpu().numpy()
        rank = 1 + int(np.sum(scores[1:] >= scores[0]))
        mrrs.append(1.0 / rank if rank <= 25 else 0.0)
    return float(np.mean(mrrs))


def train():
    seed_all(CFG["seed"])
    rng = np.random.default_rng(CFG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "GPU required"
    torch.set_num_threads(4)

    work = Path("/kaggle/working/v23_cache")
    out_dir = Path("/kaggle/working")
    prepare_cache(work)
    data = V23MemDataset(work)

    # Positive class weights for auxiliary multi-scale fingerprint BCE
    counts = np.zeros(CFG["fp_bits"], dtype=np.float64)
    for st in range(0, len(data.train_all), 4096):
        counts += unpack_bits(data.fp_packed[data.train_all[st : st + 4096]], CFG["fp_bits"]).sum(0)
    pos_weight = torch.tensor(np.clip((len(data.train_all) - counts) / (counts + 1.0), 1.0, 20.0), device=device, dtype=torch.float32)

    pools = hard_pools(data.mol, data.train_all, CFG["negative_pool"])
    val_pools = hard_pools(data.mol, np.arange(len(data.mol)), CFG["val_candidates"] - 1)
    candidates = {{int(i): np.r_[i, val_pools[int(i)]] for i in data.val[: CFG["max_validation_molecules"]]}}
    del val_pools
    gc.collect()

    model = PeakGraphScorerV23(CFG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"], eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    best_mrr, bad, history = -1.0, 0, []
    deadline = time.monotonic() + CFG["train_budget_s"]
    n_tims_b = int(round(CFG["batch_size"] * CFG["timstof_frac"]))
    n_oth_b = CFG["batch_size"] - n_tims_b

    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        losses = []
        ep_t0 = time.monotonic()
        for step in range(CFG["steps_per_epoch"]):
            if time.monotonic() > deadline:
                break
            b_tims = rng.choice(data.train_tims, min(n_tims_b, len(data.train_tims)), replace=False)
            if len(data.train_other) >= n_oth_b:
                b_oth = rng.choice(data.train_other, n_oth_b, replace=False)
                batch_ids = np.concatenate([b_tims, b_oth])
            else:
                batch_ids = b_tims
            sr = np.array([rng.choice(data.by_mol[int(i)]) for i in batch_ids])
            neg = np.stack([rng.choice(pools[int(i)], CFG["hard_negatives"], replace=len(pools[int(i)]) < CFG["hard_negatives"]) for i in batch_ids])

            all_mol_ids = np.concatenate([batch_ids, neg.reshape(-1)])
            fp_all, nm_all, ei_all, em_all, b_all = data.mol_batch(all_mol_ids, device)
            fp_pos = fp_all[: len(batch_ids)]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                z_s, fp_pred = model.encode_spectra(*data.spec_batch(sr, device, augment=True))
                gx, gea = model.unpack_graph_masks(nm_all, em_all)
                zm_all = model.encode_molecules(fp_all, gx, ei_all, gea, b_all)
                m_pos = zm_all[: len(batch_ids)]
                m_neg = zm_all[len(batch_ids) :].reshape(len(batch_ids), CFG["hard_negatives"], -1)
                positive = (z_s @ m_pos.T) / CFG["temperature"]
                negative = torch.einsum("bd,bkd->bk", z_s, m_neg) / CFG["temperature"]
                dup = np.isin(neg, batch_ids)
                for r in range(len(neg)):
                    seen = set()
                    for j, k in enumerate(neg[r]):
                        if int(k) in seen:
                            dup[r, j] = True
                        seen.add(int(k))
                negative = negative.masked_fill(torch.tensor(dup, device=device), float("-inf"))
                ret_loss = F.cross_entropy(torch.cat([positive, negative], dim=1), torch.arange(len(batch_ids), device=device))
                aux_loss = F.binary_cross_entropy_with_logits(fp_pred, fp_pos, pos_weight=pos_weight)
                loss = ret_loss + CFG["aux_weight"] * aux_loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        sched.step()
        if not losses:
            break
        val_mrr = evaluate_val(model, data, candidates, device)
        rec = dict(epoch=ep, loss=float(np.mean(losses)), val_mrr25=val_mrr, graph_gate=float(model.graph_gate.item()), seconds=round(time.monotonic() - ep_t0, 1))
        history.append(rec)
        log("EPOCH", json.dumps(rec))
        ckpt = dict(state_dict={{k: v.detach().cpu() for k, v in model.state_dict().items()}}, cfg=CFG, epoch=ep, val_mrr25=val_mrr)
        atomic_save(ckpt, out_dir / "v23_last.pt")
        if val_mrr > best_mrr:
            best_mrr = val_mrr
            bad = 0
            atomic_save(ckpt, out_dir / "v23_best_holdout_safe.pt")
        else:
            bad += 1
        (out_dir / "v23_history.json").write_text(json.dumps(history, indent=2))
        if bad >= CFG["patience"] or time.monotonic() > deadline:
            break

    shutil.rmtree(work, ignore_errors=True)
    log(f"V23_DONE best_val_mrr25={{best_mrr:.4f}} total_s={{round(time.time()-T0, 1)}}")


if __name__ == "__main__":
    train()
'''
    script_path = OUT_DIR / "train_v23_kernel.py"
    script_path.write_text(train_body, encoding="utf-8")

    # Syntax & compiler verify generated script (catches late __future__ etc.)
    import ast
    ast.parse(train_body)
    compile(train_body, str(script_path), "exec")

    meta = {
        "id": "abhishek6545/casmi26-v23-peak-graph-train",
        "title": "CASMI26 v23 Peak Graph Train",
        "code_file": "train_v23_kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": [
            "samartalwar/casmi-2026-spectral-library-massbankharmonized",
            "metric/rdkit-2026-3-3-wheel",
        ],
        "kernel_sources": [],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": [],
    }
    meta_path = OUT_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[v23-builder] Built {script_path} ({len(train_body.splitlines())} lines, AST OK) + {meta_path}")
    return script_path, meta_path


if __name__ == "__main__":
    build_v23_train_kernel()
