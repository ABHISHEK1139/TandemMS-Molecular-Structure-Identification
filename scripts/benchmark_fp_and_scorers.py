"""Head-to-head leak-free benchmark of FPNet, DreamsFP D2, and SpectrumCandidateModel scorers.

Evaluates on two complementary timsTOF benchmarks:
1. timstoof_disjoint_v1 (400 molecules, 348 retrieved in-pool; also reports fold_identity==0 unseen 85 molecules,
   Class-1 vs Class-2 Disjoint, and Positive vs Negative).
2. enveda-np-examples (250 timsTOF natural products, 1,184 spectra; 100% unseen by FPNet A/B/fold0 and DreamsFP D2).

Measures:
- Top-1, Top-5, Top-25, Top-40 Recall, MRR@25 (in-pool & factorized overall)
- Pairwise complementarity and z-score / logit ensemble sweeps
- VT-style 2-stage simulation (Top-40 shortlist from FP channel reranked by SpectrumCandidateModel channel)
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "training_code"))
from engine_v6_casmi import chem, fpnet, spectra as spmod  # noqa: E402

# Scorer kit model/features
sys.path.insert(0, str(ROOT / "artifacts" / "v117_out" / "ours_bundle"))
import features as kit_feat  # noqa: E402
from model import SpectrumCandidateModel  # noqa: E402

sys.path.insert(0, str(ROOT / "src" / "models"))
from spec2mol_np import Spec2MolNP  # noqa: E402

CACHE_DIR = ROOT / "artifacts" / "cache" / "fp_scorer_bench"
OUT_JSON = ROOT / "artifacts" / "validation" / "fp_scorer_benchmark_v1.json"


def zs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros_like(x)
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def eval_ranked(scores_by_mol: dict[str, np.ndarray], windows: dict[str, dict], cohort_map: dict[str, str] | None = None,
                subset_ids: set[str] | None = None, name: str = "") -> dict:
    rr, r1, r5, r25, r40 = [], [], [], [], []
    c1_rr, c2_rr = [], []
    pos_rr, neg_rr = [], []
    for mid, w in windows.items():
        if subset_ids is not None and mid not in subset_ids:
            continue
        sc = scores_by_mol.get(mid)
        if sc is None or len(sc) == 0:
            val = 0.0
            rk = 9999
        else:
            # Dedup by scorer_key keeping highest-scoring row
            order = np.argsort(-sc, kind="stable")
            seen = set()
            rk = 9999
            pos = 0
            truth_key = w["truth_key"]
            c_keys = w["cand_keys"]
            for idx in order:
                k = c_keys[idx]
                if k in seen:
                    continue
                seen.add(k)
                pos += 1
                if k == truth_key:
                    rk = pos
                    break
            val = 1.0 / rk if rk <= 25 else 0.0
        rr.append(val)
        r1.append(1.0 if rk == 1 else 0.0)
        r5.append(1.0 if rk <= 5 else 0.0)
        r25.append(1.0 if rk <= 25 else 0.0)
        r40.append(1.0 if rk <= 40 else 0.0)
        if cohort_map is not None:
            if cohort_map.get(mid) == "Class1_Control":
                c1_rr.append(val)
            else:
                c2_rr.append(val)
        if w["polarity"] == "positive":
            pos_rr.append(val)
        else:
            neg_rr.append(val)

    res = {
        "name": name,
        "n": len(rr),
        "mrr25": round(float(np.mean(rr)) if rr else 0.0, 4),
        "top1": round(float(np.mean(r1)) if r1 else 0.0, 4),
        "top5": round(float(np.mean(r5)) if r5 else 0.0, 4),
        "top25": round(float(np.mean(r25)) if r25 else 0.0, 4),
        "top40": round(float(np.mean(r40)) if r40 else 0.0, 4),
        "pos_mrr25": round(float(np.mean(pos_rr)) if pos_rr else 0.0, 4),
        "neg_mrr25": round(float(np.mean(neg_rr)) if neg_rr else 0.0, 4),
    }
    if c1_rr:
        res["c1_mrr25"] = round(float(np.mean(c1_rr)), 4)
    if c2_rr:
        res["c2_mrr25"] = round(float(np.mean(c2_rr)), 4)
    return res


def _process_smiles_chunk(args):
    smiles_chunk, bits = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)
    morg_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    n_c = len(smiles_chunk)
    c_fp10k = np.zeros((n_c, (len(bits) + 7) // 8), dtype=np.uint8)
    c_fp2k = np.zeros((n_c, 2048 // 8), dtype=np.uint8)
    c_keys = []
    for i, s in enumerate(smiles_chunk):
        raw = chem.raw_fingerprint(s)
        if raw is not None:
            c_fp10k[i] = np.packbits(raw[bits])
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            Chem.RemoveStereochemistry(mol)
            try:
                cm = taut.Canonicalize(mol)
            except Exception:
                cm = mol
            ik = Chem.MolToInchiKey(cm)
            c_keys.append(ik[:14] if ik and len(ik) >= 14 else "")
            c_fp2k[i] = np.packbits(morg_gen.GetFingerprintAsNumPy(cm).astype(np.uint8))
        else:
            c_keys.append("")
    return c_fp10k, c_fp2k, c_keys


def build_or_load_cache(rebuild: bool = False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"
    fp10k_path = CACHE_DIR / "cand_fp10k.npy"
    fp2k_path = CACHE_DIR / "cand_fp2k.npy"
    if not rebuild and meta_path.exists() and fp10k_path.exists() and fp2k_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fp10k = np.load(fp10k_path, mmap_mode="r")
        fp2k = np.load(fp2k_path, mmap_mode="r")
        print(f"Loaded FP cache: {len(meta['smiles']):,} unique candidate SMILES", flush=True)
        return meta, fp10k, fp2k

    t0 = time.time()
    print("Building benchmark candidate windows and fingerprint cache...", flush=True)
    bits = np.load(ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy")
    pool = pd.read_parquet(
        ROOT / "artifacts" / "benchmarks" / "timstoof_disjoint_v1" / "candidate_pool_universe.parquet",
        columns=["canonical_smiles", "inchikey14", "exact_mass"],
    )
    mass = pool["exact_mass"].values.astype(np.float64)
    o = np.argsort(mass, kind="mergesort")
    pool = pool.iloc[o].reset_index(drop=True)
    pmass = pool["exact_mass"].values.astype(np.float64)
    psmi = pool["canonical_smiles"].astype(str).tolist()
    pkey = pool["inchikey14"].astype(str).tolist()

    # 1. timstoof_disjoint_v1
    gt_td = pd.read_parquet(ROOT / "artifacts" / "benchmarks" / "timstoof_disjoint_v1" / "ground_truth.parquet")
    q_td = pd.read_parquet(ROOT / "artifacts" / "benchmarks" / "timstoof_disjoint_v1" / "queries.parquet")
    q_td["nm"] = chem.neutral_mass(q_td["precursor_mz"].values.astype(np.float64), q_td["adduct"].values)
    folds = pd.read_parquet(
        ROOT / "artifacts" / "ref_datasets" / "dmitriigluzdov_benchmark" / "casmi26-identity-disjoint-validation-folds" / "structures.parquet",
        columns=["inchikey14", "fold_identity", "fold_scaffold"],
    ).drop_duplicates("inchikey14")
    gt_td = gt_td.merge(folds, on="inchikey14", how="left")

    # 2. enveda-np-examples
    q_np = pq.read_table(
        ROOT / "dataset" / "train.parquet",
        filters=[("ingest_lib", "=", "enveda-np-examples")],
    ).to_pandas()
    q_np["nm"] = chem.neutral_mass(q_np["precursor_mz"].values.astype(np.float64), q_np["adduct"].values)

    def _window_indices(nm: float) -> np.ndarray:
        target = nm * (1.0 - 1.4e-6)
        tol = target * 4.25e-6
        lo = np.searchsorted(pmass, target - tol, "left")
        hi = np.searchsorted(pmass, target + tol, "right")
        if hi <= lo:
            tol = target * 30e-6
            lo = np.searchsorted(pmass, target - tol, "left")
            hi = np.searchsorted(pmass, target + tol, "right")
        return np.arange(lo, hi, dtype=np.int32)

    td_windows = {}
    nm_med_td = q_td.groupby("molecule_id")["nm"].median().to_dict()
    pol_td = q_td.groupby("molecule_id")["ionization_mode"].first().to_dict()
    needed_pool_idx = set()
    for r in gt_td.itertuples():
        if not (r.in_catalog and r.retrieved_in_window):
            continue
        idxs = _window_indices(float(nm_med_td[r.molecule_id]))
        needed_pool_idx.update(idxs.tolist())
        td_windows[r.molecule_id] = {
            "truth_key": str(r.inchikey14),
            "cohort": str(r.cohort),
            "fold_identity": int(r.fold_identity),
            "polarity": "positive" if "pos" in str(pol_td[r.molecule_id]).lower() else "negative",
            "pool_indices": idxs.tolist(),
        }

    np_windows = {}
    for ik14, grp in q_np.groupby("inchikey14", sort=False):
        nms = grp["nm"].values[np.isfinite(grp["nm"].values)]
        target_nm = float(np.median(nms))
        idxs = _window_indices(target_nm)
        needed_pool_idx.update(idxs.tolist())
        pols = grp["ionization_mode"].astype(str).str.lower().tolist()
        np_windows[str(ik14)] = {
            "truth_key": str(ik14),
            "polarity": "positive" if any("pos" in p for p in pols) else "negative",
            "pool_indices": idxs.tolist(),
        }

    # Map unique candidate SMILES in needed_pool_idx
    needed_list = sorted(needed_pool_idx)
    uniq_smiles = sorted({psmi[i] for i in needed_list})
    smi_to_uid = {s: i for i, s in enumerate(uniq_smiles)}
    print(f"Computing 10,226-bit + 2,048-bit Morgan + scorer_key for {len(uniq_smiles):,} unique SMILES...", flush=True)

    n_u = len(uniq_smiles)
    fp10k = np.zeros((n_u, (len(bits) + 7) // 8), dtype=np.uint8)
    fp2k = np.zeros((n_u, 2048 // 8), dtype=np.uint8)
    import concurrent.futures, os
    n_workers = min(8, os.cpu_count() or 4)
    chunk_sz = (n_u + n_workers - 1) // n_workers
    chunks = [(uniq_smiles[s:s + chunk_sz], bits) for s in range(0, n_u, chunk_sz)]
    scorer_keys = [""] * n_u
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        offset = 0
        for c_fp10k, c_fp2k, c_keys in ex.map(_process_smiles_chunk, chunks):
            m_len = len(c_keys)
            fp10k[offset:offset + m_len] = c_fp10k
            fp2k[offset:offset + m_len] = c_fp2k
            scorer_keys[offset:offset + m_len] = c_keys
            offset += m_len
            print(f"  processed {offset:,}/{n_u:,} SMILES ({time.time()-t0:.1f}s)", flush=True)

    # Convert pool_indices in windows -> cand_uids + cand_keys, and truth_key -> tautomer-canonical truth_key
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(50)

    def _canon_key(k_or_smi: str, fallback_k: str) -> str:
        m = Chem.MolFromSmiles(k_or_smi)
        if m is None:
            return fallback_k
        Chem.RemoveStereochemistry(m)
        try:
            m = taut.Canonicalize(m)
        except Exception:
            pass
        ik = Chem.MolToInchiKey(m)
        return ik[:14] if ik and len(ik) >= 14 else fallback_k

    td_smi_by_mid = dict(zip(gt_td["molecule_id"], gt_td["canonical_smiles"]))
    for mid, w in td_windows.items():
        idxs = w.pop("pool_indices")
        uids = [smi_to_uid[psmi[j]] for j in idxs]
        w["cand_uids"] = uids
        w["cand_keys"] = [scorer_keys[u] or pkey[j] for u, j in zip(uids, idxs)]
        w["truth_key"] = _canon_key(td_smi_by_mid[mid], w["truth_key"])

    np_smi_by_k = q_np.groupby("inchikey14")["normalized_smiles"].first().to_dict()
    for ik14, w in np_windows.items():
        idxs = w.pop("pool_indices")
        uids = [smi_to_uid[psmi[j]] for j in idxs]
        w["cand_uids"] = uids
        w["cand_keys"] = [scorer_keys[u] or pkey[j] for u, j in zip(uids, idxs)]
        w["truth_key"] = _canon_key(np_smi_by_k[ik14], ik14)

    np.save(fp10k_path, fp10k)
    np.save(fp2k_path, fp2k)
    meta = {
        "smiles": uniq_smiles,
        "scorer_keys": scorer_keys,
        "td_windows": td_windows,
        "np_windows": np_windows,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"Saved FP cache in {time.time()-t0:.1f}s.", flush=True)
    return meta, np.load(fp10k_path, mmap_mode="r"), np.load(fp2k_path, mmap_mode="r")


def load_query_spectra():
    q_td = pd.read_parquet(ROOT / "artifacts" / "benchmarks" / "timstoof_disjoint_v1" / "queries.parquet")
    q_np = pq.read_table(
        ROOT / "dataset" / "train.parquet",
        filters=[("ingest_lib", "=", "enveda-np-examples")],
    ).to_pandas()

    def _to_specs(df, id_col: str) -> dict[str, list[dict]]:
        out = collections.defaultdict(list)
        for r in df.itertuples():
            ce = getattr(r, "collision_energy_ev", None)
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            ce_val = float(ce_arr.mean()) if len(ce_arr) else np.nan
            out[str(getattr(r, id_col))].append({
                "mz": np.asarray(r.ms2_mzs, np.float64),
                "it": np.asarray(r.ms2_normalized_intensities, np.float64),
                "mode": 1 if "pos" in str(r.ionization_mode).lower() else -1,
                "adduct": str(r.adduct),
                "prec": float(r.precursor_mz),
                "ce": ce_val,
                "ce_n": max(1, int(len(ce_arr))) if len(ce_arr) else 1,
                "ce_raw": ce,
                "ion_mode_str": str(r.ionization_mode),
            })
        return out

    return _to_specs(q_td, "molecule_id"), _to_specs(q_np, "inchikey14")


def compute_fpnet_logits(ckpt_path: Path, specs_by_mid: dict[str, list[dict]], device: str = "cuda",
                         mode_merge: str = "both") -> dict[str, np.ndarray]:
    """mode_merge: 'both' (0.5*(single+merged), exact vt_core.molecule_logits), 'single', or 'merged'."""
    bank = fpnet.ModelBank([str(ckpt_path)], device=device)
    out = {}
    mids = list(specs_by_mid.keys())
    # Batch across molecules for speed
    items_s, map_s = [], []
    items_m, map_m = [], []
    for mid in mids:
        spectra = specs_by_mid[mid][:16]
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
            map_s.append(mid)
        for md in (1, -1):
            grp = [s for s in spectra if s["mode"] == md]
            if not grp:
                continue
            mm, ii = spmod.merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in grp]
            ad = max(adducts, key=adducts.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
            ))
            map_m.append(mid)

    zs, _ = bank.logits_el(items_s, bs=64)
    zm, _ = bank.logits_el(items_m, bs=64)

    by_s = collections.defaultdict(list)
    for mid, v in zip(map_s, zs):
        by_s[mid].append(v)
    by_m = collections.defaultdict(list)
    for mid, v in zip(map_m, zm):
        by_m[mid].append(v)

    for mid in mids:
        vs = np.mean(by_s[mid], axis=0) if by_s[mid] else None
        vm = np.mean(by_m[mid], axis=0) if by_m[mid] else None
        if mode_merge == "both" and vs is not None and vm is not None:
            out[mid] = (0.5 * (vs + vm)).astype(np.float32)
        elif mode_merge == "single" and vs is not None:
            out[mid] = vs.astype(np.float32)
        elif mode_merge == "merged" and vm is not None:
            out[mid] = vm.astype(np.float32)
        elif vs is not None:
            out[mid] = vs.astype(np.float32)
    del bank
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def compute_spec2mol_outputs(ckpt_path: Path, specs_by_mid: dict[str, list[dict]], device: str = "cuda"):
    """Returns (fp_logits_by_mid, z_spec_by_mid, model) for Spec2MolNP."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {"nbits": 10226, "d": 320, "layers": 6, "heads": 8, "embed_dim": 256})
    model = Spec2MolNP(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])

    mids = list(specs_by_mid.keys())
    items_s, map_s = [], []
    items_m, map_m = [], []
    for mid in mids:
        spectra = specs_by_mid[mid][:16]
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
            map_s.append(mid)
        for md in (1, -1):
            grp = [s for s in spectra if s["mode"] == md]
            if not grp:
                continue
            mm, ii = spmod.merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in grp]
            ad = max(adducts, key=adducts.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
            ))
            map_m.append(mid)

    def _run(items):
        if not items:
            return np.zeros((0, 10226), np.float32), np.zeros((0, 256), np.float32)
        fps, zs = [], []
        for s in range(0, len(items), 64):
            inp = fpnet.collate(items[s:s + 64], device)
            with torch.autocast("cuda", dtype=torch.bfloat16 if device == "cuda" else torch.float32, enabled=(device == "cuda")):
                fl, zsp, _ = model.encode_spectra(*inp)
            fps.append(fl.float().cpu().numpy())
            zs.append(zsp.float().cpu().numpy())
        return np.concatenate(fps, 0), np.concatenate(zs, 0)

    fl_s, zs_s = _run(items_s)
    fl_m, zs_m = _run(items_m)

    by_fl_s, by_zs_s = collections.defaultdict(list), collections.defaultdict(list)
    for mid, f, z in zip(map_s, fl_s, zs_s):
        by_fl_s[mid].append(f)
        by_zs_s[mid].append(z)
    by_fl_m, by_zs_m = collections.defaultdict(list), collections.defaultdict(list)
    for mid, f, z in zip(map_m, fl_m, zs_m):
        by_fl_m[mid].append(f)
        by_zs_m[mid].append(z)

    fp_out, z_out = {}, {}
    for mid in mids:
        fl = 0.5 * (np.mean(by_fl_s[mid], axis=0) + np.mean(by_fl_m[mid], axis=0))
        z = 0.5 * (np.mean(by_zs_s[mid], axis=0) + np.mean(by_zs_m[mid], axis=0))
        z = z / max(1e-8, float(np.linalg.norm(z)))
        fp_out[mid] = fl.astype(np.float32)
        z_out[mid] = z.astype(np.float32)
    return fp_out, z_out, model


@torch.inference_mode()
def score_spec2mol_contrast(model, z_by_mid: dict[str, np.ndarray], windows: dict[str, dict], fp10k: np.ndarray,
                            device: str = "cuda") -> dict[str, np.ndarray]:
    needed = sorted({u for w in windows.values() for u in w["cand_uids"]})
    uid_to_pos = {u: i for i, u in enumerate(needed)}
    m_embs = []
    for s in range(0, len(needed), 2048):
        chunk = needed[s:s + 2048]
        F = torch.as_tensor(np.unpackbits(fp10k[chunk], axis=1)[:, :10226].astype(np.float32), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16 if device == "cuda" else torch.float32, enabled=(device == "cuda")):
            m_embs.append(model.encode_molecules(F).float())
    M_EMB = torch.cat(m_embs, dim=0)

    res = {}
    for mid, w in windows.items():
        zq = z_by_mid.get(mid)
        if zq is None:
            continue
        zt = torch.as_tensor(zq, device=device, dtype=torch.float32)
        uids = w["cand_uids"]
        pos = torch.as_tensor([uid_to_pos[u] for u in uids], device=device, dtype=torch.long)
        res[mid] = (M_EMB[pos] @ zt).cpu().numpy().astype(np.float64)
    return res


@torch.inference_mode()
def compute_kit_scorer_vecs(bundle_dir: Path, specs_by_mid: dict[str, list[dict]], device: str = "cuda"):
    """Returns dict[mid -> (zq (192,), pq (2048,), temperature, fp_score_weight, fp_bits)]."""
    cfg_path = bundle_dir / "config_used.json"
    if not cfg_path.exists():
        cfg_path = bundle_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = SpectrumCandidateModel(cfg).to(device)
    ck = torch.load(bundle_dir / "final_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    vecs = {}
    for mid, spectra in specs_by_mid.items():
        recs = []
        for s in spectra:
            try:
                pk, n = kit_feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
                if n < cfg["min_peaks"]:
                    continue
                m, a = kit_feat.metadata(s["prec"], s["adduct"], s["ion_mode_str"], s["ce_raw"])
                recs.append((pk, n, m, a))
            except Exception:
                continue
        if not recs:
            continue
        T = [torch.as_tensor(np.array([r[j] for r in recs]), device=device) for j in range(4)]
        zq, pq = model.encode_spectra(T[0].float(), T[1].long(), T[2].float(), T[3].long())
        vecs[mid] = (zq.mean(0), pq.mean(0))
    return model, cfg, vecs


def score_fp10k_windows(logits_by_mid: dict[str, np.ndarray], windows: dict[str, dict], fp10k: np.ndarray) -> dict[str, np.ndarray]:
    res = {}
    for mid, w in windows.items():
        z = logits_by_mid.get(mid)
        if z is None:
            continue
        uids = np.asarray(w["cand_uids"], dtype=np.int64)
        F = np.unpackbits(fp10k[uids], axis=1)[:, :10226].astype(np.float32)
        res[mid] = (F @ z).astype(np.float64)
    return res


@torch.inference_mode()
def score_kit_windows(model, cfg, vecs, windows: dict[str, dict], fp2k: np.ndarray, device: str = "cuda") -> dict[str, np.ndarray]:
    # Precompute molecule embeddings for all needed unique uids
    needed = sorted({u for w in windows.values() for u in w["cand_uids"]})
    uid_to_pos = {u: i for i, u in enumerate(needed)}
    m_embs = []
    for s in range(0, len(needed), 2048):
        chunk = needed[s:s + 2048]
        F = torch.as_tensor(np.unpackbits(fp2k[chunk], axis=1)[:, :2048].astype(np.float32), device=device)
        m_embs.append(model.encode_molecules(F))
    M_EMB = torch.cat(m_embs, dim=0)

    res = {}
    temp = float(cfg["temperature"])
    fp_w = float(cfg["fp_score_weight"])
    nb = float(cfg["fp_bits"])
    for mid, w in windows.items():
        vp = vecs.get(mid)
        if vp is None:
            continue
        zq, pq = vp
        uids = w["cand_uids"]
        pos = torch.as_tensor([uid_to_pos[u] for u in uids], device=device, dtype=torch.long)
        F = torch.as_tensor(np.unpackbits(fp2k[uids], axis=1)[:, :2048].astype(np.float32), device=device)
        sc = (M_EMB[pos] @ zq) / temp + fp_w * (F @ pq) / nb
        res[mid] = sc.cpu().numpy().astype(np.float64)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "validation" / "fp_scorer_benchmark_v2.json"))
    args = ap.parse_args()

    meta, fp10k, fp2k = build_or_load_cache(rebuild=args.rebuild_cache)
    td_windows = meta["td_windows"]
    np_windows = meta["np_windows"]
    cohort_map = {m: w["cohort"] for m, w in td_windows.items()}
    fold0_ids = {m for m, w in td_windows.items() if w["fold_identity"] == 0}

    td_specs, np_specs = load_query_spectra()
    # Restrict td_specs to retrieved in-pool molecules
    td_specs = {m: td_specs[m] for m in td_windows}

    print(f"\nBenchmark sizes: timstoof_disjoint_v1={len(td_windows)} (fold0={len(fold0_ids)}), enveda-np-examples={len(np_windows)}")

    # 1. FPNet / DreamsFP checkpoints
    fp_models = {
        "fpnet_A": ROOT / "artifacts" / "ref_datasets" / "v3_models" / "fpnet_0.pt",
        "fpnet_B": ROOT / "artifacts" / "ref_datasets" / "v3_models" / "fpnet_1.pt",
        "fpnet_fold0": ROOT / "artifacts" / "external_models" / "fold_safe_fpnet" / "fpnet_fold0.pt",
        "dreams_d2": ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2" / "dreamsfp_d2.pt",
    }
    td_logits, np_logits = {}, {}
    td_scores, np_scores = {}, {}
    for name, path in fp_models.items():
        partial = path.parent / (path.name + ".kaggle-partial")
        if not path.exists() or partial.exists() or path.stat().st_size < 100_000_000:
            print(f"Skipping missing/incomplete {name}: {path}")
            continue
        t0 = time.time()
        print(f"Scoring {name} ({path.name})...", flush=True)
        try:
            td_logits[name] = compute_fpnet_logits(path, td_specs, "cuda", "both")
            np_logits[name] = compute_fpnet_logits(path, np_specs, "cuda", "both")
        except Exception as exc:
            print(f"Skipping unreadable {name}: {exc!r}")
            continue
        td_scores[name] = score_fp10k_windows(td_logits[name], td_windows, fp10k)
        np_scores[name] = score_fp10k_windows(np_logits[name], np_windows, fp10k)
        print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # Ensemble combinations (logits + z-scores)
    def _mean_logits(names):
        avail = [n for n in names if n in td_logits]
        if len(avail) < 2:
            return None, None
        tl = {m: np.mean([td_logits[n][m] for n in avail], axis=0) for m in td_windows}
        nl = {m: np.mean([np_logits[n][m] for n in avail], axis=0) for m in np_windows}
        return score_fp10k_windows(tl, td_windows, fp10k), score_fp10k_windows(nl, np_windows, fp10k)

    def _z_blend(score_dicts, weights):
        out = {}
        first = score_dicts[0]
        for m in first:
            acc = np.zeros_like(first[m], dtype=np.float64)
            for sd, w in zip(score_dicts, weights):
                acc += w * zs(sd[m])
            out[m] = acc
        return out

    fp_base_names = [k for k in ("fpnet_A", "fpnet_B", "fpnet_fold0") if k in td_scores]
    fp_base_tag = "FP_" + "+".join(n.replace("fpnet_", "") for n in fp_base_names)
    if len(fp_base_names) >= 2:
        td_scores[fp_base_tag], np_scores[fp_base_tag] = _mean_logits(fp_base_names)
    if all(k in td_scores for k in ("fpnet_A", "fpnet_B")):
        td_scores["FP_AB"], np_scores["FP_AB"] = _mean_logits(["fpnet_A", "fpnet_B"])
    if fp_base_tag in td_scores and "dreams_d2" in td_scores:
        for w_d2 in (0.25, 0.5, 1.0, 1.5, 2.0):
            tag = f"z({fp_base_tag})+{w_d2}*z(D2)"
            td_scores[tag] = _z_blend([td_scores[fp_base_tag], td_scores["dreams_d2"]], [1.0, w_d2])
            np_scores[tag] = _z_blend([np_scores[fp_base_tag], np_scores["dreams_d2"]], [1.0, w_d2])
        td_scores[f"logit_{fp_base_tag}+D2"], np_scores[f"logit_{fp_base_tag}+D2"] = _mean_logits(fp_base_names + ["dreams_d2"])
    if all(k in td_scores for k in ("fpnet_fold0", "dreams_d2")):
        td_scores["z(fold0)+z(D2)"] = _z_blend([td_scores["fpnet_fold0"], td_scores["dreams_d2"]], [1.0, 1.0])
        np_scores["z(fold0)+z(D2)"] = _z_blend([np_scores["fpnet_fold0"], np_scores["dreams_d2"]], [1.0, 1.0])

    # 2. SpectrumCandidateModel scorers
    kit_bundles = {
        "scorer_v2": ROOT / "artifacts" / "ref_datasets" / "scorer_v2",
        "scorer_v80": ROOT / "artifacts" / "v117_out" / "ours_bundle",
        "scorer_x1full": ROOT / "artifacts" / "ref_datasets" / "scorer_x1full",
    }
    for name, bdir in kit_bundles.items():
        t0 = time.time()
        print(f"Scoring {name} ({bdir})...", flush=True)
        model, cfg, td_vecs = compute_kit_scorer_vecs(bdir, td_specs, "cuda")
        _, _, np_vecs = compute_kit_scorer_vecs(bdir, np_specs, "cuda")
        td_scores[name] = score_kit_windows(model, cfg, td_vecs, td_windows, fp2k, "cuda")
        np_scores[name] = score_kit_windows(model, cfg, np_vecs, np_windows, fp2k, "cuda")
        del model
        torch.cuda.empty_cache()
        print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # 2b. Spec2Mol-NP (dual-head FP + 256-d contrastive, trained strictly scaffold-disjoint)
    s2m_ckpt = ROOT / "artifacts" / "spec2mol_np" / "best.pt"
    if s2m_ckpt.exists():
        t0 = time.time()
        print(f"Scoring Spec2Mol-NP ({s2m_ckpt})...", flush=True)
        td_s2m_fp, td_s2m_z, s2m_model = compute_spec2mol_outputs(s2m_ckpt, td_specs, "cuda")
        np_s2m_fp, np_s2m_z, _ = compute_spec2mol_outputs(s2m_ckpt, np_specs, "cuda")
        td_logits["spec2mol_fp"] = td_s2m_fp
        np_logits["spec2mol_fp"] = np_s2m_fp
        td_scores["spec2mol_fp"] = score_fp10k_windows(td_s2m_fp, td_windows, fp10k)
        np_scores["spec2mol_fp"] = score_fp10k_windows(np_s2m_fp, np_windows, fp10k)
        td_scores["spec2mol_ct"] = score_spec2mol_contrast(s2m_model, td_s2m_z, td_windows, fp10k, "cuda")
        np_scores["spec2mol_ct"] = score_spec2mol_contrast(s2m_model, np_s2m_z, np_windows, fp10k, "cuda")
        td_scores["spec2mol_comb"] = _z_blend([td_scores["spec2mol_fp"], td_scores["spec2mol_ct"]], [1.0, 0.7])
        np_scores["spec2mol_comb"] = _z_blend([np_scores["spec2mol_fp"], np_scores["spec2mol_ct"]], [1.0, 0.7])
        del s2m_model
        torch.cuda.empty_cache()
        print(f"  done in {time.time()-t0:.1f}s", flush=True)

    # 3. Full-window + VT-style top-40 rerank ensembles
    def _vt_rerank_sim(base_scores, rerank_list, weights, k_top=40):
        out = {}
        for m, base in base_scores.items():
            o = np.argsort(-base, kind="stable")
            top = o[:k_top]
            rest = o[k_top:]
            comb = zs(base[top])
            for rs, w in zip(rerank_list, weights):
                if m in rs:
                    comb = comb + w * zs(rs[m][top])
            top_ordered = top[np.argsort(-comb, kind="stable")]
            full_order = np.concatenate([top_ordered, rest])
            sc_out = np.empty_like(base, dtype=np.float64)
            sc_out[full_order] = np.arange(len(full_order), 0, -1, dtype=np.float64)
            out[m] = sc_out
        return out

    if fp_base_tag in td_scores:
        td_scores[f"VT_cur({fp_base_tag}->v2+x1)"] = _vt_rerank_sim(
            td_scores[fp_base_tag], [td_scores["scorer_v2"], td_scores["scorer_x1full"]], [0.125, 0.375], 40
        )
        np_scores[f"VT_cur({fp_base_tag}->v2+x1)"] = _vt_rerank_sim(
            np_scores[fp_base_tag], [np_scores["scorer_v2"], np_scores["scorer_x1full"]], [0.125, 0.375], 40
        )
    d2_tag = f"z({fp_base_tag})+1.0*z(D2)"
    if d2_tag in td_scores:
        td_scores[f"VT_new({fp_base_tag}+D2->v2+x1+v80)"] = _vt_rerank_sim(
            td_scores[d2_tag],
            [td_scores["scorer_v2"], td_scores["scorer_x1full"], td_scores["scorer_v80"]],
            [0.2, 0.4, 0.2],
            40,
        )
        np_scores[f"VT_new({fp_base_tag}+D2->v2+x1+v80)"] = _vt_rerank_sim(
            np_scores[d2_tag],
            [np_scores["scorer_v2"], np_scores["scorer_x1full"], np_scores["scorer_v80"]],
            [0.2, 0.4, 0.2],
            40,
        )
        td_scores["Full(base+D2+x1+v80)"] = _z_blend(
            [td_scores[fp_base_tag], td_scores["dreams_d2"], td_scores["scorer_x1full"], td_scores["scorer_v80"]],
            [1.0, 1.0, 0.5, 0.3],
        )
        np_scores["Full(base+D2+x1+v80)"] = _z_blend(
            [np_scores[fp_base_tag], np_scores["dreams_d2"], np_scores["scorer_x1full"], np_scores["scorer_v80"]],
            [1.0, 1.0, 0.5, 0.3],
        )
    if all(k in td_scores for k in ("fpnet_A", "dreams_d2", "scorer_x1full")):
        td_scores["D2+0.5A+0.3x1"] = _z_blend([td_scores["dreams_d2"], td_scores["fpnet_A"], td_scores["scorer_x1full"]], [1.0, 0.5, 0.3])
        np_scores["D2+0.5A+0.3x1"] = _z_blend([np_scores["dreams_d2"], np_scores["fpnet_A"], np_scores["scorer_x1full"]], [1.0, 0.5, 0.3])
    if "spec2mol_comb" in td_scores and "dreams_d2" in td_scores and "fpnet_A" in td_scores and "scorer_x1full" in td_scores:
        for w_s2m in (0.15, 0.25, 0.4, 0.6):
            tag = f"D2+0.5A+0.3x1+{w_s2m}s2m"
            td_scores[tag] = _z_blend(
                [td_scores["dreams_d2"], td_scores["fpnet_A"], td_scores["scorer_x1full"], td_scores["spec2mol_comb"]],
                [1.0, 0.5, 0.3, w_s2m],
            )
            np_scores[tag] = _z_blend(
                [np_scores["dreams_d2"], np_scores["fpnet_A"], np_scores["scorer_x1full"], np_scores["spec2mol_comb"]],
                [1.0, 0.5, 0.3, w_s2m],
            )
        td_scores["VT_s2m(D2+A+s2m->x1+s2m_ct)"] = _vt_rerank_sim(
            _z_blend([td_scores["dreams_d2"], td_scores["fpnet_A"], td_scores["spec2mol_fp"]], [1.0, 0.6, 0.3]),
            [td_scores["scorer_x1full"], td_scores["spec2mol_ct"]],
            [0.45, 0.25],
            40,
        )
        np_scores["VT_s2m(D2+A+s2m->x1+s2m_ct)"] = _vt_rerank_sim(
            _z_blend([np_scores["dreams_d2"], np_scores["fpnet_A"], np_scores["spec2mol_fp"]], [1.0, 0.6, 0.3]),
            [np_scores["scorer_x1full"], np_scores["spec2mol_ct"]],
            [0.45, 0.25],
            40,
        )

    # Print results
    results = {"timstoof_disjoint_all348": [], "timstoof_fold0_unseen": [], "enveda_np_examples_250": []}
    print("\n" + "=" * 95)
    print("BENCHMARK 1: enveda-np-examples (250 unseen natural products, 100% blind to A/B/fold0/D2)")
    print("=" * 95)
    for name in td_scores:
        r = eval_ranked(np_scores[name], np_windows, name=name)
        results["enveda_np_examples_250"].append(r)
        print(f"{name:30s} | MRR@25 {r['mrr25']:.4f} | R@1 {r['top1']:.3f} R@5 {r['top5']:.3f} R@25 {r['top25']:.3f} R@40 {r['top40']:.3f} | Pos {r['pos_mrr25']:.4f} Neg {r['neg_mrr25']:.4f}")

    print("\n" + "=" * 95)
    print("BENCHMARK 2: timstoof_disjoint_v1 (fold_identity==0 ONLY, unseen by fold0)")
    print("=" * 95)
    for name in td_scores:
        r = eval_ranked(td_scores[name], td_windows, cohort_map=cohort_map, subset_ids=fold0_ids, name=name)
        results["timstoof_fold0_unseen"].append(r)
        print(f"{name:30s} | MRR@25 {r['mrr25']:.4f} | R@1 {r['top1']:.3f} R@5 {r['top5']:.3f} R@25 {r['top25']:.3f} R@40 {r['top40']:.3f} | C2 {r.get('c2_mrr25',0):.4f}")

    print("\n" + "=" * 95)
    print("BENCHMARK 3: timstoof_disjoint_v1 (ALL 348 retrieved in-pool)")
    print("=" * 95)
    for name in td_scores:
        r = eval_ranked(td_scores[name], td_windows, cohort_map=cohort_map, name=name)
        results["timstoof_disjoint_all348"].append(r)
        print(f"{name:30s} | MRR@25 {r['mrr25']:.4f} | R@1 {r['top1']:.3f} R@5 {r['top5']:.3f} R@25 {r['top25']:.3f} R@40 {r['top40']:.3f} | C1 {r.get('c1_mrr25',0):.4f} C2 {r.get('c2_mrr25',0):.4f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {out_path}")


if __name__ == "__main__":
    main()
