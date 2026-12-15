"""Build and cache aligned per-candidate features for Rank-1 Unlock & Meta-Ranker CV.

Reads read-only from the main repository's artifacts/ and computes:
  1. 8 cosmorin neural channels (from iter17_tail_20261214/full/result.json)
  2. 4 jnliang neural channels (from iter17_local_20261214/scores.json + tail_extension.json)
  3. SSL DreamsFP D2 (tan, cos, fused) on GPU across ALL slates with len >= 2
  4. Aligned base-ranker evidence (p_max, p_mean, direct_max, analog_max, fpnet_max, support, direct_any)
  5. RDKit molecular features (same_formula_r1, tanimoto_to_r1, mw_diff, heavy_atoms) + spectrum metadata

Outputs:
  artifacts/scratch/swarm_meta_ranker_cache.pkl
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry")

sys.path.insert(0, str(MAIN_ROOT))
sys.path.insert(0, str(MAIN_ROOT / "src" / "models"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts" / "ref_datasets" / "v4b" / "code"))
sys.path.insert(0, str(MAIN_ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2"))

from casmi import chem, fpnet, spectra as spmod  # noqa: E402
import spec2mol_runtime as rt  # noqa: E402

ASSETS = MAIN_ROOT / "artifacts" / "iter17_local_20261214"
COHORT = MAIN_ROOT / "artifacts" / "mist_np_gate_20261212"
TAIL_PATH = MAIN_ROOT / "artifacts" / "iter17_tail_20261214" / "full" / "result.json"
BITS_PATH = MAIN_ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy"
D2_CKPT = MAIN_ROOT / "artifacts" / "ref_datasets" / "dreamsfp_d2" / "dreamsfp_d2.pt"
OVERLAP_PATH = MAIN_ROOT / "artifacts" / "validation" / "mist2026_20261212_canopus_np_training_overlap.json"

EIGHT_NAMES = [
    "em_fpformer", "specconv", "cross_attn", "isoset_crossattn",
    "molgraph_2d", "atompeak_bridge", "fragdiff_emformer", "fragdiff_bridge",
]
EIGHT_WEIGHTS = np.array([0.19, 0.15, 0.10, 0.07, 0.07, 0.11, 0.21, 0.10], dtype=np.float64)
FOUR_NAMES = ["v10", "v9", "cp", "v11"]
FOUR_WEIGHTS = np.array([0.48, 0.22, 0.16, 0.14], dtype=np.float64)
COVERED_ADDUCTS = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+"}

SHIELD_HI = 0.85
SHIELD_SOFT = 0.70
MS2DEEP_SHIELD_MIN = 0.75

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(None)
def _mol_info(smiles: str):
    if not smiles or smiles in ("", "C", "CC", "CCC"):
        return "", None, 0.0, 0
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "", None, 0.0, 0
    f = rdMolDescriptors.CalcMolFormula(m)
    fp = _MORGAN_GEN.GetFingerprint(m)
    mw = rdMolDescriptors.CalcExactMolWt(m)
    ha = m.GetNumHeavyAtoms()
    return f, fp, float(mw), int(ha)


def z_vec(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if fin.sum() >= 2 and a[fin].std() >= eps:
        out[fin] = (a[fin] - a[fin].mean()) / a[fin].std()
    return out


def compute_d2_for_all_slates(rows, spectra, device: str):
    """Compute DreamsFP D2 tan, cos, and fused z-scores for ALL unique (key, top25) with len >= 2."""
    unique_slates = {}
    key_by_tok = {}
    mid_to_tok = {}
    for r in rows:
        top = r["ordered_smiles"][:25]
        if len(top) < 2:
            continue
        qk = r["mid"].rsplit("_", 1)[0]
        tok = (qk, tuple(top))
        if tok not in unique_slates:
            unique_slates[tok] = top
            key_by_tok[tok] = qk
        mid_to_tok[r["mid"]] = tok

    uniq_smis = sorted({s for ss in unique_slates.values() for s in ss})
    smi2i = {s: i for i, s in enumerate(uniq_smis)}
    bits = np.load(BITS_PATH)
    fp_mat = np.zeros((len(uniq_smis), len(bits)), dtype=np.float32)
    fp_ok = np.zeros(len(uniq_smis), dtype=bool)
    for i, s in enumerate(uniq_smis):
        rf = chem.raw_fingerprint(s)
        if rf is not None:
            fp_mat[i] = rf[bits].astype(np.float32)
            fp_ok[i] = True
    fsum = fp_mat.sum(axis=1).astype(np.float64)
    fnorm = np.sqrt(np.maximum(1.0, fsum))

    d2_m = rt.load_dreams_fp_safe(D2_CKPT, device=device)
    uniq_qkeys = sorted(set(key_by_tok.values()))
    items_s, map_s, items_m, map_m = [], [], [], []
    for qk in uniq_qkeys:
        sps = spectra[qk][:16]
        for sp in sps:
            pm, pi = fpnet.prep_peaks(sp["mz"], sp["intensity"], sp["precursor_mz"])
            ad = sp["adduct"]
            md = 1.0 if ad.endswith("+") else -1.0
            items_s.append(dict(mz=pm, it=pi, prec=float(sp["precursor_mz"]), adduct_ix=chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=1, mode=md))
            map_s.append(qk)
        for md in (1.0, -1.0):
            grp = [x for x in sps if (1.0 if x["adduct"].endswith("+") else -1.0) == md]
            if not grp:
                continue
            mm, ii = spmod.merge_spectra([(x["mz"], x["intensity"]) for x in grp])
            prec = float(np.median([x["precursor_mz"] for x in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ads = [x["adduct"] for x in grp]
            ad = max(ads, key=ads.count)
            items_m.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                                ce=0.0, ce_known=0.0, n_merged=min(len(grp), 8), mode=md))
            map_m.append(qk)

    with torch.inference_mode():
        sz = np.concatenate([d2_m(*fpnet.collate(items_s[st:st + 64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_s), 64)], 0)
        mz = np.concatenate([d2_m(*fpnet.collate(items_m[st:st + 64], device))[0].float().cpu().numpy()
                             for st in range(0, len(items_m), 64)], 0)
    by_s, by_m = {}, {}
    for k, v in zip(map_s, sz):
        by_s.setdefault(k, []).append(v)
    for k, v in zip(map_m, mz):
        by_m.setdefault(k, []).append(v)
    d2_z = {k: 0.5 * (np.mean(by_s[k], axis=0) + np.mean(by_m[k], axis=0)) for k in by_s}
    del d2_m
    torch.cuda.empty_cache()

    d2_by_tok = {}
    for tok, ss in unique_slates.items():
        z64 = d2_z[key_by_tok[tok]].astype(np.float64)
        idxs = np.asarray([smi2i[s] for s in ss], np.int64)
        F = fp_mat[idxs].astype(np.float64)
        ok = fp_ok[idxs]
        p = 1.0 / (1.0 + np.exp(-np.clip(z64, -20.0, 20.0)))
        p2 = float((p * p).sum())
        fp_dot = F @ p
        dot = F @ z64
        tan = fp_dot / np.maximum(1e-9, fsum[idxs] + p2 - fp_dot)
        cos = dot / fnorm[idxs]
        tan[~ok] = np.nan
        cos[~ok] = np.nan
        fused = z_vec(0.5 * z_vec(tan) + 0.5 * z_vec(cos))
        d2_by_tok[tok] = (tan.astype(np.float32), cos.astype(np.float32), fused.astype(np.float32))
    return {mid: d2_by_tok[tok] for mid, tok in mid_to_tok.items()}


def main():
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Building cache on device={dev}...")
    rows = json.loads((COHORT / "baseline_rows.json").read_bytes())["rows"]
    specs_raw = json.loads((COHORT / "primary_queries.json").read_bytes())["rows"]
    spectra = {r["raw_key14"]: r["spectra"] for r in specs_raw if r["included_in_primary_metrics"]}
    absent_212 = set(json.loads(OVERLAP_PATH.read_bytes())["canopus_all_source_no_overlap_official_keys"])

    tail_res = json.loads(TAIL_PATH.read_bytes())
    four_orig = json.loads((ASSETS / "scores.json").read_bytes())
    four_ext = json.loads((ASSETS / "tail_extension.json").read_bytes())

    boc = json.loads((COHORT / "baseline_ordered_candidates.json").read_bytes())["rows"]
    boc_by_mid = {r["mid"]: r for r in boc}
    ev = np.load(COHORT / "baseline_fast" / "np_holdout_evidence.npz", allow_pickle=True)
    with open(COHORT / "baseline_fast" / "np_holdout_records.jsonl", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    rec_by_mid = {f"{r['key14']}_{r['tier']}": (int(ev["offsets"][i]), int(ev["offsets"][i + 1]))
                  for i, r in enumerate(recs)}

    print("Computing DreamsFP D2 across all slates (len >= 2)...")
    d2_by_mid = compute_d2_for_all_slates(rows, spectra, dev)
    print(f"DreamsFP D2 scored {len(d2_by_mid)} rows in {time.time() - t0:.1f}s")

    cached_rows = []
    ev_fields = ["p_max", "p_mean", "direct_max", "analog_max", "fpnet_max", "support", "direct_any"]

    for r in rows:
        mid = r["mid"]
        qk = mid.rsplit("_", 1)[0]
        sps = spectra[qk]
        top25 = r["ordered_smiles"][:25]
        keys25 = r["ordered_official_keys"][:25]
        K = len(top25)

        # 1. Align base-ranker evidence to top25
        ev_dict = {f: np.full(K, np.nan, dtype=np.float32) for f in ev_fields}
        if mid in rec_by_mid and K > 0:
            a, b = rec_by_mid[mid]
            sc = 0.5 * ev["p_max"][a:b].astype(np.float64) + 0.5 * ev["p_mean"][a:b].astype(np.float64)
            d = ev["direct_max"][a:b].astype(np.float64)
            if len(d):
                st = int(np.argmax(d))
                if d[st] >= SHIELD_HI and d[st] >= MS2DEEP_SHIELD_MIN:
                    sc[st] += 10.0
                elif d[st] >= SHIELD_SOFT:
                    sc[st] += 1.5
            order = np.argsort(-sc, kind="mergesort")
            raw_smi = boc_by_mid[mid]["raw_ordered_smiles"]
            smi_to_ev_idx = {}
            for pos, sm in enumerate(raw_smi):
                if sm not in smi_to_ev_idx:
                    smi_to_ev_idx[sm] = order[pos]
            idx_off = np.array([smi_to_ev_idx[s] for s in top25], dtype=np.int64)
            for f in ev_fields:
                ev_dict[f] = ev[f][a:b][idx_off].astype(np.float32)

        # 2. 8 cosmorin channels
        cos8 = np.full((K, 8), np.nan, dtype=np.float32)
        if mid in tail_res["mapping"]:
            uid = tail_res["mapping"][mid]
            ch = tail_res["recorded"][uid]["channels"]
            for j, nm in enumerate(EIGHT_NAMES):
                cos8[:, j] = np.asarray(ch[nm], dtype=np.float32)

        # 3. 4 jnliang channels
        jn4 = np.full((K, 4), np.nan, dtype=np.float32)
        src = four_orig if mid in four_orig["mapping"] else (four_ext if mid in four_ext["mapping"] else None)
        if src is not None:
            raw4 = np.asarray(src["scores"][src["mapping"][mid]], dtype=np.float32)
            jn4 = raw4

        # 4. DreamsFP D2
        if mid in d2_by_mid:
            d2_tan, d2_cos, d2_fused = d2_by_mid[mid]
        else:
            d2_tan = np.full(K, np.nan, dtype=np.float32)
            d2_cos = np.full(K, np.nan, dtype=np.float32)
            d2_fused = np.full(K, np.nan, dtype=np.float32)

        # 5. RDKit molecular features (same_formula_r1, tanimoto_to_r1, mw, heavy_atoms)
        same_f = np.zeros(K, dtype=np.float32)
        tan_r1 = np.zeros(K, dtype=np.float32)
        tan_top3 = np.zeros(K, dtype=np.float32)
        mws = np.zeros(K, dtype=np.float32)
        has = np.zeros(K, dtype=np.float32)
        if K > 0:
            infos = [_mol_info(s) for s in top25]
            f0, fp0, mw0, _ = infos[0]
            for i, (fi, fpi, mwi, hai) in enumerate(infos):
                same_f[i] = float(fi != "" and fi == f0)
                mws[i] = mwi
                has[i] = float(hai)
                if fp0 is not None and fpi is not None:
                    tan_r1[i] = float(DataStructs.TanimotoSimilarity(fp0, fpi))
            fps_top3 = [infos[j][1] for j in range(min(3, K)) if infos[j][1] is not None]
            for i, (_, fpi, _, _) in enumerate(infos):
                if fpi is not None and fps_top3:
                    tan_top3[i] = float(np.mean([DataStructs.TanimotoSimilarity(fpi, fpj) for fpj in fps_top3]))

        cached_rows.append(dict(
            mid=mid,
            tier=r["tier"],
            truth_key=r["truth_official_key14"],
            raw_key=r["raw_truth_key14"],
            stable=not r["raw_identity_changed"],
            absent=r["truth_official_key14"] in absent_212,
            baseline_rank=r["baseline_rank"],
            d_max=float(r["d_max"]),
            n_cands_raw=int(r["n_candidates_raw"]),
            n_cands_off=int(r["n_candidates_official"]),
            all_positive=bool(r["all_positive"]),
            has_covered_adduct=any(sp["adduct"] in COVERED_ADDUCTS for sp in sps),
            n_spectra=len(sps),
            med_prec_mz=float(np.median([sp["precursor_mz"] for sp in sps])),
            keys25=keys25,
            ev=ev_dict,
            cos8=cos8,
            jn4=jn4,
            d2_tan=d2_tan,
            d2_cos=d2_cos,
            d2_fused=d2_fused,
            same_f=same_f,
            tan_r1=tan_r1,
            tan_top3=tan_top3,
            mws=mws,
            has=has,
            has_tail=(mid in tail_res["mapping"]),
            has_jn4=(src is not None),
            jn4_in_orig=(mid in four_orig["mapping"]),
        ))

    out_dir = MAIN_ROOT / "artifacts" / "scratch"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "swarm_meta_ranker_cache.pkl"
    import pickle
    with out_path.open("wb") as f:
        pickle.dump(cached_rows, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {len(cached_rows)} rows to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
