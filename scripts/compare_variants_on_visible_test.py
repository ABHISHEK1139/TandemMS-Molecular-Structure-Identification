"""Forensic Head-to-Head Comparison of Model Variants on CASMI Visible Test Spectra.

Variants Analyzed:
- Variant A: V20 (Mass + Direct Gated + 1.5 Analog + 1.2 FPNet + V20 Shield)
- Variant B: V20 + MetFrag (+ 0.50 z_frag)
- Variant C: V20 + GBDT (25 features, Raw Posterior P_GBDT without Shield)
- Variant D: V20 + GBDT + Dual Shield (without MetFrag)
- Variant E: V24 Frozen Frontier (Full 25-feat GBDT + MetFrag + Dual Shield) [Kaggle 0.269 Submission]
- Variant F: Physics Anchor + Residual (V20 + 0.30 * z(P_GBDT) + 0.50 * z_frag)

Metrics Computed:
1. Top-1 Agreement Rate between Variants
2. Rank shifts between V20 (Variant A) and V24 (Variant E)
3. Frequency of Dual Shield Overrides on CASMI Test
4. Feature distributions on CASMI test (Direct, Analog, FPNet, Frag)
5. Analysis of Disagreements: When V24 changes V20's #1 pick, why?
"""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, extract_rank_features, get_candidate_6930_fp,
    fragment_masses_single
)


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def _rank_norm(x):
    nc = len(x)
    if nc <= 1: return np.zeros_like(x)
    order = np.argsort(np.argsort(x))
    return (order / (nc - 1.0)).astype(np.float32)


def main():
    print("=" * 110)
    print("  CASMI 2026 FORENSIC VARIANT COMPARISON ON VISIBLE TEST SPECTRA")
    print("  Comparing Variants A (V20), B (+MetFrag), C (+GBDT), D (+Shield), E (V24 SOTA), F (Physics+Residual)")
    print("=" * 110, flush=True)

    t0 = time.time()
    # 1. Load Candidate Catalog & Library
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    mzc = tbl_ref.column("peaks_mz").combine_chunks()
    itc = tbl_ref.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_ces = df_ref["collision_energy"].to_numpy(dtype=np.float32)
    ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
    ref_order = np.argsort(ref_nms)
    sorted_ref_nms = ref_nms[ref_order]

    n_peaks_arr = np.diff(ref_off)
    rep_dict = {}
    for i in range(len(ref_iks)):
        ik = ref_iks[i]
        if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
            rep_dict[ik] = i
    rep_indices = np.array(sorted(rep_dict.values()), dtype=np.int64)
    rep_nms = ref_nms[rep_indices]
    rep_ces = ref_ces[rep_indices]
    rep_fp_indices = np.array([cand_k2i.get(ref_iks[i], -1) for i in rep_indices], dtype=np.int32)

    # Load FPNet & GBDT ensemble
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=device,
    )
    with open(ROOT / "artifacts/gbdt_ensemble_8.pkl", "rb") as f:
        rankers = pickle.load(f)
    print(f"Loaded {len(cands_df):,} candidates, {len(df_ref):,} library, FPNet ({device}), and {len(rankers)} GBDT models in {time.time()-t0:.1f}s.")

    # 2. Load CASMI Test Spectra
    test_df = pd.read_parquet(ROOT / "dataset/test.parquet")
    test_df['nm'] = [neutral_mass(float(mz), str(ad)) for mz, ad in zip(test_df.precursor_mz, test_df.adduct)]
    mols = list(test_df.groupby('molecule_id'))
    print(f"Loaded {len(test_df):,} test spectra across {len(mols):,} unique molecules.")

    # Select representative sample of 80 molecules for fast deep audit
    N_EVAL = min(80, len(mols))
    eval_mols = mols[:N_EVAL]
    print(f"Evaluating {N_EVAL} test molecules across all 6 variants...", flush=True)

    records = []
    t_start_eval = time.time()

    for gi, (mid, sub) in enumerate(eval_mols):
        nms = sub['nm'].dropna().values
        if len(nms) == 0: continue
        target = float(np.median(nms))
        target_cal = target * (1.0 - 1.4 / 1e6)  # timsTOF calibration

        diffs = np.abs(cand_mass - target_cal) / target_cal * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue

        n_cands = len(cands_idx)
        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
        pool_fps = cand_fps[cands_idx]

        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]

        # Mass physics
        ppm_errs = np.abs(cand_mass[cands_idx] - target_cal) / target_cal * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

        # Direct Spectral Retrieval
        tol_dir = target_cal * 20.0 / 1e6
        lo_dir = int(np.searchsorted(sorted_ref_nms, target_cal - tol_dir, side="left"))
        hi_dir = int(np.searchsorted(sorted_ref_nms, target_cal + tol_dir, side="right"))
        dir_cands = ref_order[lo_dir:hi_dir]
        direct_hits = {}
        if len(dir_cands):
            for q_mzs, q_ints in specs:
                qm, qp = _clean_numba(np.asarray(q_mzs, dtype=np.float32), np.asarray(q_ints, dtype=np.float32), 0.002, 128)
                if len(qm) == 0: continue
                for r_idx in dir_cands:
                    a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                    if b <= a: continue
                    rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                    if len(rm) == 0: continue
                    sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                    r_ik = ref_iks[r_idx]
                    if sim > direct_hits.get(r_ik, 0.0): direct_hits[r_ik] = sim
        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # Shifted Analog Retrieval
        lo_rep = int(np.searchsorted(rep_nms, target_cal - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, target_cal + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]

        analog_sim = np.zeros(n_cands, dtype=np.float32)
        best_analog_val = 0.0
        if len(analog_cands):
            shifts = (target_cal - rep_nms[lo_rep:hi_rep]).astype(np.float32)
            for q_mzs, q_ints in specs:
                qm, qp = _clean_numba(np.asarray(q_mzs, dtype=np.float32), np.asarray(q_ints, dtype=np.float32), 0.002, 128)
                if len(qm) == 0: continue
                shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
                qual = np.where(shift_sims >= 0.15)[0]
                if len(qual):
                    top_k = qual[np.argsort(-shift_sims[qual])[:60]]
                    top_w = shift_sims[top_k]
                    top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                    valid_mask = top_fp_idx >= 0
                    if np.any(valid_mask):
                        ret_fps = cand_fps[top_fp_idx[valid_mask]]
                        ret_w = top_w[valid_mask]
                        # Compute Tanimoto to candidate pool
                        for r_fp, w in zip(ret_fps, ret_w):
                            intersection = popcount_lut[pool_fps & r_fp].sum(axis=1)
                            union = popcount_lut[pool_fps | r_fp].sum(axis=1)
                            tan = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
                            score_contrib = (tan ** 2) * (w ** 2)
                            analog_sim = np.maximum(analog_sim, score_contrib)
                            best_analog_val = max(best_analog_val, float(w))

        # FPNet Logits
        r0 = sub.iloc[0]
        try:
            ce_val = float(np.ravel(r0['collision_energy_ev'])[0])
            if not np.isfinite(ce_val): ce_val = 25.0
        except Exception:
            ce_val = 25.0
        z_logits = fpnet.predict_logits([r0.ms2_mzs], [r0.ms2_normalized_intensities], float(r0.precursor_mz), str(r0.adduct), None, ce_val, str(r0.ionization_mode))
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        z_fpnet = _z(score_fpnet_raw)

        # Fragmentation
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, s in enumerate(pool_smis):
            fm = fragment_masses_single(s)
            for q_mzs, q_ints in specs:
                frag_scores[i_loc] = max(frag_scores[i_loc], explain_score_adduct(fm, np.asarray(q_mzs, dtype=np.float32), np.asarray(q_ints, dtype=np.float32), str(r0.adduct), tol=0.015))
        z_frag = _z(frag_scores)

        # Feature vector for GBDT (25 features)
        d_max = float(direct_sim.max())
        a_max = float(analog_sim.max())
        f_max = float(frag_scores.max())
        fp_max = float(raw_fpnet.max())

        X_feats = np.column_stack([
            direct_sim, _rank_norm(direct_sim), np.full(n_cands, d_max), direct_sim - d_max, (direct_sim > 0).astype(np.float32),
            analog_sim, _rank_norm(analog_sim), np.full(n_cands, a_max), analog_sim - a_max,
            analog_sim, analog_sim, analog_sim, analog_sim, np.full(n_cands, best_analog_val),
            np.full(n_cands, np.log(max(n_cands, 1))),
            _z(raw_fpnet), _rank_norm(raw_fpnet), raw_fpnet - fp_max, z_fpnet, _rank_norm(score_fpnet_raw), (raw_fpnet == fp_max).astype(np.float32),
            frag_scores, _rank_norm(frag_scores), frag_scores - f_max, z_frag
        ]).astype(np.float32)

        # Predict GBDT ensemble
        p_gbdt = np.mean([clf.predict_proba(X_feats)[:, 1] for clf in rankers], axis=0)

        # --- Compute Variant Scores ---
        # Variant A: V20 Baseline
        s_A = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet
        if d_max >= 0.85: s_A[int(np.argmax(direct_sim))] += 10.0

        # Variant B: V20 + MetFrag
        s_B = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet + 0.50 * z_frag
        if d_max >= 0.85: s_B[int(np.argmax(direct_sim))] += 10.0

        # Variant C: V20 + GBDT Unshielded
        s_C = p_gbdt.copy()

        # Variant D: V20 + GBDT + Shield (without MetFrag)
        s_D = p_gbdt.copy()
        if d_max >= 0.88:
            s_D[int(np.argmax(direct_sim))] += 10.0
        elif d_max >= 0.70:
            s_D[int(np.argmax(direct_sim))] += 1.5

        # Variant E: V24 Frozen Frontier (GBDT + MetFrag + Dual Shield)
        s_E = p_gbdt.copy()
        if d_max >= 0.88:
            s_E[int(np.argmax(direct_sim))] += 10.0
        elif d_max >= 0.70:
            s_E[int(np.argmax(direct_sim))] += 1.5

        # Variant F: Physics Anchor + Residual
        s_F = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet + 0.50 * z_frag + 0.30 * _z(p_gbdt)
        if d_max >= 0.88:
            s_F[int(np.argmax(direct_sim))] += 5.0

        # Extract top-1 candidate for each variant
        top_A = pool_iks[np.argmax(s_A)]
        top_B = pool_iks[np.argmax(s_B)]
        top_C = pool_iks[np.argmax(s_C)]
        top_D = pool_iks[np.argmax(s_D)]
        top_E = pool_iks[np.argmax(s_E)]
        top_F = pool_iks[np.argmax(s_F)]

        records.append({
            "mid": mid, "n_cands": n_cands, "d_max": d_max, "a_max": a_max, "best_analog_val": best_analog_val,
            "top_A": top_A, "top_B": top_B, "top_C": top_C, "top_D": top_D, "top_E": top_E, "top_F": top_F,
            "shield_85": d_max >= 0.85, "shield_88": d_max >= 0.88, "shield_70": d_max >= 0.70
        })

        if (gi + 1) % 10 == 0 or gi == N_EVAL - 1:
            print(f"  Processed {gi+1}/{N_EVAL} test molecules ({time.time()-t_start_eval:.1f}s)...", flush=True)

    df_res = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print(f"  FORENSIC VARIANT AGREEMENT ON CASMI VISIBLE TEST (N={len(df_res)})")
    print("=" * 80)

    agree_AB = np.mean(df_res["top_A"] == df_res["top_B"]) * 100
    agree_AC = np.mean(df_res["top_A"] == df_res["top_C"]) * 100
    agree_AE = np.mean(df_res["top_A"] == df_res["top_E"]) * 100
    agree_CE = np.mean(df_res["top_C"] == df_res["top_E"]) * 100
    agree_AF = np.mean(df_res["top_A"] == df_res["top_F"]) * 100
    agree_EF = np.mean(df_res["top_E"] == df_res["top_F"]) * 100

    print(f"  Agreement V20 (A) vs V20+MetFrag (B):       {agree_AB:.1f}%")
    print(f"  Agreement V20 (A) vs GBDT unshielded (C):  {agree_AC:.1f}%")
    print(f"  Agreement V20 (A) vs V24 SOTA (E):         {agree_AE:.1f}%")
    print(f"  Agreement GBDT (C) vs V24 SOTA (E):        {agree_CE:.1f}%")
    print(f"  Agreement V20 (A) vs Physics+Residual (F): {agree_AF:.1f}%")
    print(f"  Agreement V24 (E) vs Physics+Residual (F): {agree_EF:.1f}%")

    # Shift distribution
    n_changed = np.sum(df_res["top_A"] != df_res["top_E"])
    print(f"\n  Molecules where V24 altered V20's #1 pick: {n_changed}/{len(df_res)} ({n_changed/len(df_res)*100:.1f}%)")

    # Dual Shield Impact
    shield_triggered = df_res[df_res["shield_88"] | df_res["shield_70"]]
    shield_overrode_v20 = np.sum((df_res["top_A"] != df_res["top_E"]) & df_res["shield_88"])
    print(f"  Dual Shield Fired (>=0.70 or >=0.88):      {len(shield_triggered)}/{len(df_res)} ({len(shield_triggered)/len(df_res)*100:.1f}%)")
    print(f"  Dual Shield Overrode V20 to Force #1:      {shield_overrode_v20}/{len(df_res)} ({shield_overrode_v20/len(df_res)*100:.1f}%)")

    # Save to json
    out_path = ROOT / "artifacts/validation/casmi_variant_comparison.json"
    with open(out_path, "w") as f:
        json.dump({
            "n_eval": len(df_res),
            "agree_AB": agree_AB, "agree_AC": agree_AC, "agree_AE": agree_AE,
            "agree_CE": agree_CE, "agree_AF": agree_AF, "agree_EF": agree_EF,
            "n_changed": int(n_changed),
            "shield_triggered_count": len(shield_triggered),
            "shield_overrode_v20": int(shield_overrode_v20),
        }, f, indent=2)
    print(f"\nSaved variant comparison results to {out_path}!")


if __name__ == "__main__":
    main()
