"""One bounded frozen-MIST structure-projection experiment; no NP selection.

Stages are prepare (identities/decoys), encode (frozen GPU features), train,
and export (the unchanged NP candidate plan). Each stage writes new artifacts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/mist2026_projection_20261212"
REPO = ROOT / "artifacts/external_models/mist2026/MIST-main"
ARCHIVE = ROOT / "assets/mist2026/canopus_metadata/canopus_compact.tar.gz"
LABELS = ROOT / "assets/mist2026/canopus_metadata/labels.tsv"
CHECKPOINT = ROOT / "assets/mist2026/mist_canopus_aug.ckpt"
POOL = ROOT / "artifacts/v3_clean/candidate_union.parquet"
NP_ROOT = ROOT / "artifacts/mist_np_gate_20261212"
PLAN = NP_ROOT / "inference/candidate_plan.json"
SEED = 20261212
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
TE = rdMolStandardize.TautomerEnumerator()
RDLogger.DisableLog("rdApp.warning")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(smi):
    # Workers receive SMILES only. Full default official tautomer enumeration.
    RDLogger.DisableLog("rdApp.warning")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"Unparseable selected SMILES: {smi}")
    raw = Chem.MolToInchiKey(m).split("-")[0]
    cm = TE.Canonicalize(m)
    key = Chem.MolToInchiKey(cm).split("-")[0]
    if len(raw) != 14 or len(key) != 14:
        raise ValueError(f"Bad selected identity: {smi}")
    return smi, {"raw": raw, "key": key, "formula": re.sub(r"[+-]\d*$", "", rdMolDescriptors.CalcMolFormula(m)), "formal_charge": Chem.GetFormalCharge(m)}


def partition(key):
    value = int(hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest()[:16], 16)
    return "val" if value / 2**64 < .1 else "train"


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(smi)
    return FPGEN.GetFingerprint(m)


def packed(v):
    return np.packbits(np.asarray(v, dtype=np.uint8), bitorder="little")


def arrays(split="train"):
    with tarfile.open(ARCHIVE, "r:gz") as t:
        prefix = f"data/compact/canopus/{split}/part_00000/"
        return {name: np.load(io.BytesIO(t.extractfile(prefix + name + ".npy").read()), allow_pickle=False)
                for name in ("names", "structure_ids", "form_vec", "ion_vec", "intens", "peak_type", "lengths", "instruments", "fingerprints")}


def forbidden():
    q = read_json(NP_ROOT / "primary_queries.json")["rows"]
    if len(q) != 613 or len({x["official_key14"] for x in q}) != 612:
        raise ValueError("NP exclusion cohort changed")
    result = {v for x in q for v in (x["raw_key14"], x["official_key14"])}
    for row in read_json(NP_ROOT / "truth.json")["rows"]:
        result.update(row["official_aliases"])
    return result


def prepare(workers):
    if (OUT / "prepared.json").exists():
        raise FileExistsError("prepared manifest already exists")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("official RDKit version required")
    if sha(ARCHIVE) != "a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8":
        raise ValueError("compact release hash mismatch")
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    labs = pd.read_csv(LABELS, sep="\t", dtype=str, keep_default_na=False).set_index("spec", verify_integrity=True)
    a = arrays()
    bad = forbidden()
    cache_path = OUT / "identity_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            smi, identity = json.loads(line)
            cache[smi] = identity
    def ensure(smis, executor):
        needed = sorted(set(smis) - set(cache))
        with cache_path.open("a", encoding="utf-8") as f:
            for smi, val in executor.map(canonical, needed, chunksize=1):
                cache[smi] = val
                f.write(json.dumps([smi, val]) + "\n")
                f.flush()
    rows, rep = [], {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        base = [str(n).rsplit("_collision ", 1)[0] for n in a["names"]]
        if any(n not in labs.index for n in base):
            raise ValueError("unmapped compact spectrum")
        ensure(labs.loc[base, "smiles"].tolist(), executor)
        fp_parity_failures, root_failures = [], []
        for i, spec in enumerate(base):
            label = labs.loc[spec]
            smi = str(label.smiles)
            identity = cache[smi]
            raw = str(label.inchikey).split("-")[0]
            if raw != str(a["structure_ids"][i]) or identity["raw"] != raw:
                raise ValueError(f"raw label identity mismatch {spec}")
            if identity["raw"] in bad or identity["key"] in bad:
                continue
            # Validate every surviving positive against the released packed FP.
            v = fp(smi)
            if not np.array_equal(packed(v), a["fingerprints"][i]):
                fp_parity_failures.append(spec)
            length = int(a["lengths"][i]); cls = np.flatnonzero(a["peak_type"][i, :length] == 3)
            if len(cls) != 1 or identity["formula"] != str(label.formula):
                root_failures.append(spec)
            row = {"row": i, "spec": spec, "name": str(a["names"][i]), "key": identity["key"], "raw": raw,
                   "smiles": smi, "formula": str(label.formula), "split": partition(identity["key"])}
            rows.append(row)
            # The lexicographically first released training SMILES is authoritative.
            old = rep.get(identity["key"])
            if old is None or smi < old["smiles"]:
                rep[identity["key"]] = {"smiles": smi, "formula": row["formula"]}
        if fp_parity_failures or root_failures:
            save_json(OUT / "invalid_data.json", {"fp_parity_failures": fp_parity_failures, "root_failures": root_failures})
            raise RuntimeError("compact positive parity failed; STOP")
        sys.path.insert(0, str(REPO / "src"))
        from mist.utils import chem_utils
        for row in rows:
            i = row["row"]; cls = int(np.flatnonzero(a["peak_type"][i, :int(a["lengths"][i])] == 3)[0])
            np.testing.assert_array_equal(a["form_vec"][i, cls], chem_utils.formula_to_dense(row["formula"]))
            if int(a["ion_vec"][i, cls]) != chem_utils.get_ion_idx(str(labs.loc[row["spec"], "ionization"])):
                raise RuntimeError(f"root adduct mismatch {row['spec']}")
        formula_alias_rows = [r for r in rows if r["formula"] != rep[r["key"]]["formula"]]
        rows = [r for r in rows if r["formula"] == rep[r["key"]]["formula"]]
        print(f"[prepare] {len(rows)} rows/{len(rep)} keys; all compact positive FP/root/ion parity PASS; formula-alias rows excluded={len(formula_alias_rows)}", flush=True)
        pool = pd.read_parquet(POOL, columns=["canonical_smiles", "inchikey14", "molecular_formula"])
        pool = pool[pool.molecular_formula.isin({x["formula"] for x in rows}) & ~pool.inchikey14.isin(bad)]
        pool = pool.sort_values(["molecular_formula", "canonical_smiles", "inchikey14"]).drop_duplicates("canonical_smiles")
        groups = {}
        for formula, g in pool.groupby("molecular_formula", sort=True):
            smis = g.canonical_smiles.tolist()
            groups[formula] = (smis, [fp(s) for s in smis])
        # Only identities proposed as hard decoys are canonicalized. Large catalog is untouched.
        selected = {}
        for index, (key, positive) in enumerate(sorted(rep.copy().items())):
            formula = positive["formula"]; split = partition(key)
            smis, fps = groups.get(formula, ([], []))
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp(positive["smiles"]), fps))
            order = np.argsort(-sims, kind="stable")
            accepted, considered = [], 0
            while len(accepted) < 16 and considered < len(order):
                take = order[considered:considered + (24 if split == "train" else 48)]
                ensure([smis[j] for j in take], executor)
                for j in take:
                    smi = smis[j]; info = cache[smi]; cand = info["key"]
                    if info["formula"] != formula:
                        raise RuntimeError("candidate formula column mismatch")
                    if info["raw"] in bad or cand in bad or cand == key or partition(cand) != split or cand in {x["key"] for x in accepted}:
                        continue
                    # Freeze one input representation per official identity. Existing positives win.
                    if cand not in rep:
                        rep[cand] = {"smiles": smi, "formula": formula}
                    if rep[cand]["formula"] != formula:
                        continue
                    accepted.append({"key": cand, "raw_candidate_smiles": smi, "raw_morgan_tanimoto": float(sims[j])})
                    if len(accepted) == 16:
                        break
                considered += len(take)
            selected[key] = accepted
            if index % 250 == 0:
                print(f"[prepare] decoys {index + 1}/{len({r['key'] for r in rows})}; cache={len(cache)} elapsed={time.monotonic()-start:.1f}s", flush=True)
    split_summary = {}
    for split in ("train", "val"):
        rr = [r for r in rows if r["split"] == split]; keys = {r["key"] for r in rr}
        counts = [len(selected[k]) for k in sorted(keys)]
        split_summary[split] = {"all_rows": len(rr), "all_structures": len(keys),
                                "eligible_rows": sum(bool(selected[r["key"]]) for r in rr),
                                "eligible_structures": sum(c > 0 for c in counts),
                                "zero_decoy_structures": counts.count(0), "decoy_histogram": dict(Counter(map(str, counts)))}
    if split_summary["train"]["eligible_structures"] < 1000 or split_summary["val"]["eligible_structures"] < 100:
        raise RuntimeError(f"insufficient decoy coverage: {split_summary}")
    train_ids = {k for r in rows if r["split"] == "train" for k in [r["key"], *[x["key"] for x in selected[r["key"]]]]}
    val_ids = {k for r in rows if r["split"] == "val" for k in [r["key"], *[x["key"] for x in selected[r["key"]]]]}
    if train_ids & val_ids or (train_ids | val_ids) & bad:
        raise RuntimeError("identity partition/exclusion failed")
    # Same exact fingerprint map is used for head training and validation.
    rep = {k: rep[k] for k in sorted(train_ids | val_ids)}
    save_json(OUT / "representations.json", rep)
    save_json(OUT / "prepared.json", {"seed": SEED, "rows": rows, "selected": selected, "summary": split_summary,
              "hashes": {"archive": sha(ARCHIVE), "labels": sha(LABELS), "pool": sha(POOL), "primary_queries": sha(NP_ROOT / "primary_queries.json"),
                         "truth": sha(NP_ROOT / "truth.json"), "representations": sha(OUT / "representations.json"), "source": sha(__file__)},
              "np_forbidden_count": len(bad), "identity_cache_count": len(cache), "split_contract": "SHA256(seed|official_key) first64bit /2^64 <.1 val, else train; positives AND negatives",
              "fp_parity_checked_positive_rows": len(rows) + len(formula_alias_rows), "fp_parity_failures": 0, "root_formula_adduct_parity_failures": 0,
              "formula_alias_positive_rows_excluded": formula_alias_rows,
              "training_identity_count_including_negatives": len(train_ids), "validation_identity_count_including_negatives": len(val_ids),
              "identity_intersection": 0, "seconds": time.monotonic()-start,
              "pretraining_limitation": "New head is NP-disjoint. Frozen CANOPUS EMA has known NP measured overlap and unmeasured synthetic overlap; new split does not purge base encoder."})
    print(json.dumps(split_summary, indent=2), flush=True)


def torch_setup():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this fixed experiment")
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch


def load_model():
    torch = torch_setup()
    if sha(CHECKPOINT) != "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195":
        raise RuntimeError("checkpoint hash mismatch")
    sys.path.insert(0, str(REPO / "src"))
    from mist.models.scaled_mist import ScaledMIST
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = ScaledMIST(**ck["config"]["model"])
    model.load_state_dict(ck["ema_model"], strict=True)
    model.requires_grad_(False).cuda().eval()
    return torch, model


def tensor_batch(a, indices, torch):
    mapping = {"form_vec": "form_vec", "ion_vec": "ion_vec", "intens": "intens", "peak_type": "types", "lengths": "num_peaks", "instruments": "instruments"}
    return {dst: torch.from_numpy(a[src][indices].astype(np.float32 if src in {"form_vec", "intens"} else np.int64)).cuda() for src, dst in mapping.items()}


def encode():
    if (OUT / "encoded.npz").exists():
        raise FileExistsError("encoded features already exist")
    prepared = read_json(OUT / "prepared.json"); a = arrays(); torch, model = load_model()
    rows = prepared["rows"]; h, pred = [], []
    start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for offset in range(0, len(rows), 8):
            batch = tensor_batch(a, [r["row"] for r in rows[offset:offset+8]], torch)
            encoded = model.encoder(batch)
            predictions = model.decoder(encoded)[-1]
            if offset == 0:
                direct, _ = model(batch)
                torch.testing.assert_close(predictions, direct, rtol=0, atol=0)
                if encoded.shape != (len(rows[offset:offset+8]), 1024):
                    raise RuntimeError("wrong h0 shape")
            h.append(encoded.float().cpu().numpy()); pred.append(predictions.float().cpu().numpy())
            if offset % 800 == 0:
                print(f"[encode] {min(offset+8,len(rows))}/{len(rows)} elapsed={time.monotonic()-start:.1f}s", flush=True)
    h = np.concatenate(h); pred = np.concatenate(pred)
    if not np.isfinite(h).all() or not np.isfinite(pred).all() or np.any(np.linalg.norm(h,axis=1) <= 1e-12):
        raise RuntimeError("nonfinite or zero encoded inputs")
    np.savez_compressed(OUT / "encoded.npz", h0=h, predicted_fp=pred, rows=np.asarray([r["row"] for r in rows]))
    save_json(OUT / "encoding.json", {"rows": len(rows), "h0_shape": list(h.shape), "forward_decoder_exact_parity_first8": True,
              "seconds": time.monotonic()-start, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "checkpoint_sha256": sha(CHECKPOINT), "prepared_sha256": sha(OUT / "prepared.json"), "encoded_sha256": sha(OUT / "encoded.npz"),
              "encoder_frozen": all(not p.requires_grad for p in model.parameters()), "encoder_eval": not model.training,
              "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "rdkit": rdBase.rdkitVersion,
              "python": platform.python_version(), "numpy": np.__version__, "tf32": False,
              "encoding_source_sha256": sha(__file__), "official_encoder_source_sha256": sha(REPO / "src/mist/models/modules.py")})


def normalized(x, torch):
    norms = torch.linalg.vector_norm(x, dim=-1)
    if not torch.isfinite(x).all() or not torch.isfinite(norms).all() or (norms <= 1e-12).any():
        raise RuntimeError("nonfinite or zero embedding")
    return x / norms.unsqueeze(-1)


def audit_pretrain(prepared):
    rep = read_json(OUT / "representations.json")
    if sha(OUT / "representations.json") != prepared["hashes"]["representations"]:
        raise RuntimeError("representation manifest changed")
    positive_variants = 0; positive_fp_variants = 0; decoy_variants = 0; decoy_fp_variants = 0; exact_fp_decoys = 0
    actual_minus_mined = []
    for row in prepared["rows"]:
        chosen = rep[row["key"]]["smiles"]
        positive_variants += chosen != row["smiles"]
        positive_fp_variants += fp(chosen) != fp(row["smiles"])
    for key, decoys in prepared["selected"].items():
        positive_fp = fp(rep[key]["smiles"])
        for decoy in decoys:
            actual = fp(rep[decoy["key"]]["smiles"]); mined = fp(decoy["raw_candidate_smiles"])
            decoy_variants += rep[decoy["key"]]["smiles"] != decoy["raw_candidate_smiles"]
            decoy_fp_variants += actual != mined
            exact_fp_decoys += actual == positive_fp
            actual_minus_mined.append(DataStructs.TanimotoSimilarity(positive_fp, actual) - decoy["raw_morgan_tanimoto"])
    report = {"positive_literal_representation_variant_rows": int(positive_variants), "positive_fp_variant_rows": int(positive_fp_variants),
              "decoy_literal_representation_variants": int(decoy_variants), "decoy_fp_variants": int(decoy_fp_variants),
              "identical_fp_decoy_pairs": int(exact_fp_decoys),
              "actual_minus_mined_tanimoto_min_max": [float(min(actual_minus_mined)), float(max(actual_minus_mined))],
              "mining_contract": "nearest raw-pool Morgan aliases, canonical identity/partition filtered until16 unique IDs or formula exhausted; head uses frozen per-ID representative. Actual head fingerprints need not be nearest16.",
              "validation_metric": "per-spectrum worst-tie reciprocal rank -> average within official identity -> average eligible validation identities", "zero_negative_validation_rows_excluded": True,
              "prepared_sha256": sha(OUT / "prepared.json"), "representations_sha256": sha(OUT / "representations.json"), "source_sha256": sha(__file__)}
    save_json(OUT / "audit_pretrain.json", report)


def head_inputs(prepared, torch):
    representations = read_json(OUT / "representations.json")
    if sha(OUT / "representations.json") != prepared["hashes"]["representations"]:
        raise RuntimeError("representation manifest changed")
    encoding = read_json(OUT / "encoding.json")
    if encoding["prepared_sha256"] != sha(OUT / "prepared.json") or encoding["encoded_sha256"] != sha(OUT / "encoded.npz") or encoding["checkpoint_sha256"] != sha(CHECKPOINT):
        raise RuntimeError("encoded inputs or their identity/checkpoint bindings changed")
    keys = sorted(representations); index = {k:i for i,k in enumerate(keys)}
    bits = np.stack([np.asarray(fp(representations[k]["smiles"]), dtype=np.float32) for k in keys])
    data = np.load(OUT / "encoded.npz", allow_pickle=False)
    np.testing.assert_array_equal(data["rows"], np.asarray([r["row"] for r in prepared["rows"]]))
    h = normalized(torch.from_numpy(data["h0"]).cuda(), torch)
    choices = np.zeros((len(prepared["rows"]), 17), dtype=np.int64); mask = np.zeros_like(choices, dtype=bool)
    for i, row in enumerate(prepared["rows"]):
        kk = [row["key"], *[x["key"] for x in prepared["selected"][row["key"]]]]
        choices[i, :len(kk)] = [index[k] for k in kk]; mask[i, :len(kk)] = True
    return bits, h, choices, mask, keys


def validate(head, bits, h, choices, mask, ids, prepared, torch):
    ranks = []; old_ranks = []; grouped = defaultdict(list); old_grouped = defaultdict(list)
    pred = np.load(OUT / "encoded.npz", allow_pickle=False)["predicted_fp"]
    with torch.inference_mode():
        for begin in range(0, len(ids), 64):
            ii = ids[begin:begin+64]
            x = torch.from_numpy(bits[choices[ii]]).cuda()
            z = normalized(head(x), torch)
            scores = torch.einsum("bcd,bd->bc", z, h[ii]).cpu().numpy()
            for i, sc in zip(ii, scores):
                valid = mask[i]; rank = int(np.sum(sc[valid] >= sc[0]))
                candidate_bits = bits[choices[i, valid]]
                p = pred[i]; old_scores = (candidate_bits @ p) / (np.linalg.norm(candidate_bits, axis=1)*np.linalg.norm(p)+1e-12)
                old_rank = int(np.sum(old_scores >= old_scores[0]))
                grouped[prepared["rows"][i]["key"]].append(1/rank); old_grouped[prepared["rows"][i]["key"]].append(1/old_rank)
                ranks.append(rank); old_ranks.append(old_rank)
    return {"n_rows": len(ranks), "n_structures": len(grouped), "structure_MRR@25": float(np.mean([np.mean(v) for v in grouped.values()])),
            "structure_R@1": float(np.mean([np.mean([x==1 for x in v]) for v in grouped.values()])),
            "spectrum_R@1": float(np.mean(np.asarray(ranks)==1)), "spectrum_MRR@25": float(np.mean(1/np.asarray(ranks))),
            "baseline_predicted_fp_structure_MRR@25": float(np.mean([np.mean(v) for v in old_grouped.values()])),
            "rank_histogram": dict(Counter(map(str, ranks))), "ties": "worst rank; every equal score alternative precedes target"}


def train():
    if (OUT / "head.pt").exists() or (OUT / "training.json").exists():
        raise FileExistsError("one-seed training already exists")
    torch = torch_setup(); prepared = read_json(OUT / "prepared.json")
    audit_pretrain(prepared)
    bits, h, choices, mask, keys = head_inputs(prepared, torch)
    eligible = [i for i,r in enumerate(prepared["rows"]) if mask[i].sum() > 1]
    train_ids = np.asarray([i for i in eligible if prepared["rows"][i]["split"] == "train"])
    val_ids = np.asarray([i for i in eligible if prepared["rows"][i]["split"] == "val"])
    head = torch.nn.Linear(4096,1024).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    start = time.monotonic(); history = []; best = -1; stale = 0; best_state = None
    rng = np.random.default_rng(SEED); torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,21):
        head.train(); order = rng.permutation(train_ids); losses=[]
        for begin in range(0,len(order),64):
            ids = order[begin:begin+64]
            x = torch.from_numpy(bits[choices[ids]]).cuda()
            z = normalized(head(x), torch)
            logits = torch.einsum("bcd,bd->bc",z,h[ids])/.07
            logits = logits.masked_fill(~torch.from_numpy(mask[ids]).cuda(), -torch.inf)
            loss = torch.nn.functional.cross_entropy(logits,torch.zeros(len(ids),dtype=torch.long,device="cuda"))
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        head.eval(); val=validate(head,bits,h,choices,mask,val_ids,prepared,torch)
        log={"epoch":epoch,"mean_train_NCE":float(np.mean(losses)),"validation":val,"seconds":time.monotonic()-start}; history.append(log)
        with (OUT / "epochs.jsonl").open("a") as f: f.write(json.dumps(log)+"\n")
        print(json.dumps(log),flush=True)
        score=val["structure_MRR@25"]
        if score > best:
            best=score; stale=0; best_epoch=epoch; best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        else: stale+=1
        if stale>=5: break
    torch.save({"state_dict":best_state,"architecture":"Linear4096->1024+bias,L2norm","seed":SEED,"selected_epoch":best_epoch,
                "validation_metric":"structure-average MRR@25; worst ties; fixed decoys","prepared_sha256":sha(OUT / "prepared.json"),
                "representations_sha256":sha(OUT / "representations.json"),"checkpoint_sha256":sha(CHECKPOINT),
                "encoded_sha256":sha(OUT / "encoded.npz"),"encoding_sha256":sha(OUT / "encoding.json"),"training_source_sha256":sha(__file__),"audit_pretrain_sha256":sha(OUT / "audit_pretrain.json")},OUT / "head.pt")
    save_json(OUT / "training.json",{"seed":SEED,"parameter_count":4096*1024+1024,"optimizer":"AdamW","lr":1e-3,"weight_decay":.01,
              "temperature":.07,"batch_size":64,"max_epochs":20,"patience":5,"epochs":history,"best_epoch":best_epoch,"best_structure_MRR@25":best,
              "train_rows":len(train_ids),"val_rows":len(val_ids),"head_sha256":sha(OUT / "head.pt"),"seconds":time.monotonic()-start,
              "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),"selection_used_NP":False,"source_sha256":sha(__file__)})


def export():
    # Uses the official adapter's feature path via a forward hook; source remains unchanged.
    import argparse as ap
    torch = torch_setup()
    prepared = read_json(OUT / "prepared.json")
    training_representations = read_json(OUT / "representations.json")
    import importlib.util
    spec=importlib.util.spec_from_file_location("fixed_modern_adapter",ROOT/"scripts/experiment_mist2026.py")
    adapter=importlib.util.module_from_spec(spec); spec.loader.exec_module(adapter)
    # A read-only global hook captures the official encoder's output without importing
    # or modifying its class before the adapter's strict standalone import guard.
    captured=[]
    def capture(module, inputs, output):
        if module.__class__.__name__ == "FormulaTransformer":
            captured.append(output.detach().float().cpu().numpy())
    hook = torch.nn.modules.module.register_module_forward_hook(capture)
    inference=OUT/"np_inference"; inference.mkdir()
    args=ap.Namespace(repo=REPO,labels=NP_ROOT/"inference/multi_labels.tsv",subforms=NP_ROOT/"inference/subforms",candidate_plan=PLAN,
                      formula_source="candidate_pool",limit=None,checkpoint=CHECKPOINT,device="cuda",threads=2,max_peaks=10,batch_size=8)
    try:
        names,pred,report=adapter.predict(args,inference)
    finally:
        hook.remove()
    h=np.concatenate(captured)
    if h.shape!=(6282,1024) or len(names)!=6282 or not np.isfinite(h).all():
        raise RuntimeError(f"NP h0 coverage mismatch {h.shape}")
    ck=torch.load(OUT/"head.pt",map_location="cpu",weights_only=False)
    training = read_json(OUT/"training.json")
    if training["head_sha256"] != sha(OUT/"head.pt") or ck["prepared_sha256"] != sha(OUT/"prepared.json") or ck["representations_sha256"] != sha(OUT/"representations.json") or ck["checkpoint_sha256"] != sha(CHECKPOINT):
        raise RuntimeError("selected head/input bindings changed")
    if sha(PLAN) != "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08":
        raise RuntimeError("frozen NP candidate plan changed")
    head=torch.nn.Linear(4096,1024).cuda(); head.load_state_dict(ck["state_dict"],strict=True); head.eval()
    plan=read_json(PLAN); h_by_name={n:v for n,v in zip(names,h)}
    # NP inference uses EXACT literal plan SMILES, as prior official adapters did.
    # Identity determines splits; Morgan fingerprints are not tautomer-invariant.
    allsmiles=sorted({s for row in plan for s in row["smiles_by_key"].values()})
    vectors={}
    with torch.inference_mode():
        for offset in range(0,len(allsmiles),256):
            smis=allsmiles[offset:offset+256]; x=torch.from_numpy(np.stack([np.asarray(fp(s),dtype=np.float32) for s in smis])).cuda()
            z=normalized(head(x), torch).cpu().numpy(); vectors.update(zip(smis,z))
    np.savez_compressed(OUT/"np_candidate_embeddings.npz",smiles=np.asarray(allsmiles),embeddings=np.stack([vectors[s] for s in allsmiles]))
    scores={}; variant_records=0
    for row in plan:
        result={}
        for f, keys in row["by_formula"].items():
            query=h_by_name[row["prediction_name"][f]]; norm=np.linalg.norm(query)
            if not np.isfinite(norm) or norm <= 1e-12:
                raise RuntimeError("zero/nonfinite NP spectrum embedding")
            query=query/norm
            for key in keys:
                smi=row["smiles_by_key"][key]
                if key in training_representations and training_representations[key]["smiles"] != smi:
                    variant_records += 1
                value=float(vectors[smi]@query); result[key]=max(result.get(key,-2),value)
        scores[row["mid"]]=result
    if len(scores)!=1619 or sum(map(len,scores.values()))!=98624:
        raise RuntimeError("NP scores do not preserve frozen plan")
    save_json(OUT/"scores.json",scores)
    save_json(OUT/"np_literal_representations.json",{row["mid"]:row["smiles_by_key"] for row in plan})
    np.savez_compressed(OUT/"np_h0.npz",names=np.asarray(names),h0=h)
    save_json(OUT/"inference.json",{**report,"projection_head_sha256":sha(OUT/"head.pt"),"h0_shape":list(h.shape),"scores_sha256":sha(OUT/"scores.json"),
              "requested_records":len(scores),"candidate_scores":sum(map(len,scores.values())),"np_training_exclusion":"all613raw/612official; noNPheadselection",
              "np_representation_contract":"Exact literal frozen candidate-plan SMILES; same radius2/4096/achiral Morgan algorithm. Training per-key representation is not imposed on NP.",
              "np_records_with_training_representation_variant":variant_records,"np_representations_sha256":sha(OUT/"np_literal_representations.json"),
              "pretraining_limitation":prepared["pretraining_limitation"],"export_source_sha256":sha(__file__)})


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("prepare","encode","train","export"));p.add_argument("--workers",type=int,default=6);a=p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    stage_source = OUT / f"executed_{a.stage}.py"
    if not stage_source.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        stage_source.write_bytes(Path(__file__).read_bytes())
    if a.stage=="prepare": prepare(a.workers)
    elif a.stage=="encode": encode()
    elif a.stage=="train": train()
    else: export()

if __name__=="__main__": main()
