"""Evaluate Conditional MS2DeepScore Across Three Validation Layers.

Tests whether conditional/gated MS2DeepScore improves Layer A and Layer B
without regressing the permanently frozen Layer C holdout.

Layers evaluated:
- Layer A: Clean-v4 Benchmark (N=450 queries, with C1/C2/C3 splits)
- Layer B: Fresh GNPS (N=70 queries)
- Layer C: Permanently Frozen Holdout (N=36 queries)

Configurations:
M0: V20 Baseline (+10 Hard Shield)
M1: V20 Continuous (No Shield)
M2: V24 Frozen Frontier (Kaggle SOTA 0.269)
M3: R5 Physics Anchor + Residual (No Shield: a=0.30, b=0.50)
M4: R7 Physics Anchor + Residual + SoftDirect (No Shield)
M5: Proposed Rule: S_R5 + 1.20 * max(0, S_MS2D - 0.50) * I(S_direct >= 0.50)
M6: Continuous Direct-Gated: S_R5 + 2.0 * max(0, S_direct - 0.70) * S_MS2D
M7: Concordance Gated: S_R5 + 2.5 * max(0, S_direct - 0.70) * (S_MS2D ** 2)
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
from src.models.ms2deepscore_engine import MS2DeepScoreEncoder
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, extract_rank_features, get_candidate_6930_fp,
    fragment_masses_single
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def _rank_norm(x):
    nc = len(x)
    if nc <= 1: return np.zeros_like(x)
    order = np.argsort(np.argsort(x))
    return (order / (nc - 1.0)).astype(np.float32)


def calc_metrics(preds_list, data_list, cohort_filter=None):
    rr, h1, h5, h25 = [], [], [], []
    for d in data_list:
        if cohort_filter and d["cohort"] != cohort_filter:
            continue
        tp = d["true_pos"]
        if tp < 0:
            rr.append(0.0); h1.append(0.0); h5.append(0.0); h25.append(0.0)
        else:
            sc = preds_list[d["query_idx"]]
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            h1.append(1.0 if rank == 1 else 0.0)
            h5.append(1.0 if rank <= 5 else 0.0)
            h25.append(1.0 if rank <= 25 else 0.0)
    return {
        "MRR": float(np.mean(rr)) if len(rr) else 0.0,
        "Hit@1": float(np.mean(h1)) if len(h1) else 0.0,
        "Hit@5": float(np.mean(h5)) if len(h5) else 0.0,
        "Hit@25": float(np.mean(h25)) if len(h25) else 0.0,
        "Count": len(rr)
    }


def main():
    print("=" * 115)
    print("  THREE-LAYER VALIDATION: CONDITIONAL MS2DEEPSCORE & FROZEN HOLDOUT (LAYER C)")
    print("  Testing Gated Structural Concordance vs V20 & V24 Baselines")
    print(f"  Device: {DEVICE}")
    print("=" * 115, flush=True)

    t0 = time.time()
    # 1. Load Candidate Union & Library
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

    # Analog Index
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

    # Load Models
    ms2d = MS2DeepScoreEncoder(ROOT / "artifacts/ms2deepscore/ms2deepscore_clean_library.pt", device=DEVICE)
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )
    with open(ROOT / "artifacts/gbdt_ensemble_8.pkl", "rb") as f:
        rankers = pickle.load(f)

    # 2. Load Queries Across All 3 Layers
    # Layer A
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))
    c3_ids = set(split_data.get("c3_inchikey14", []))

    layer_a_queries = []
    for _, row in b_df.iterrows():
        ik = str(row["true_inchikey14"])
        coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue
        layer_a_queries.append({
            "query_id": row["query_id"], "layer": "Layer A", "dataset": "Clean-v4", "cohort": coh,
            "ik": ik, "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
            "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    # Layer B
    layer_b_df = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    layer_b_queries = []
    for idx, row in layer_b_df.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_b_queries.append({
            "query_id": row["spectrum_id"], "layer": "Layer B", "dataset": "Fresh-GNPS", "cohort": "Layer B (GNPS)",
            "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
            "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)),
            "mode_str": str(row.get("ion_mode", "positive")),
            "cands_idx": cands_idx
        })

    # Layer C (Permanently Frozen Holdout)
    layer_c_df = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
    layer_c_queries = []
    for idx, row in layer_c_df.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_c_queries.append({
            "query_id": row["spectrum_id"], "layer": "Layer C", "dataset": "Frozen-Holdout", "cohort": "Layer C (Holdout)",
            "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
            "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)),
            "mode_str": str(row.get("ion_mode", "positive")),
            "cands_idx": cands_idx
        })

    all_queries = layer_a_queries + layer_b_queries + layer_c_queries
    print(f"Loaded {len(layer_a_queries)} Layer A, {len(layer_b_queries)} Layer B, and {len(layer_c_queries)} Layer C queries.\n")

    # Load / Build Frag Cache
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    frag_cache = {}
    if frag_cache_path.exists():
        with open(frag_cache_path, "rb") as f:
            frag_cache = pickle.load(f)
    for c_idx in all_needed_cand_idx:
        if c_idx not in frag_cache:
            frag_cache[c_idx] = fragment_masses_single(cand_smiles[c_idx])
    print(f"Total ready frag caches: {len(frag_cache):,}.")

    ms2d_ref_cache = {}
    query_eval_data = []
    t_start_eval = time.time()

    for q_idx, q in enumerate(all_queries):
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
        pool_fps = cand_fps[cands_idx]
        m0 = q["m0"]
        target_idx = cand_k2i.get(q["ik"], -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

        # Mass physics
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

        # Direct Spectral Retrieval
        qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)
        tol_dir = m0 * 20.0 / 1e6
        lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
        hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
        dir_cands = ref_order[lo_dir:hi_dir]
        direct_hits = {}
        ms2d_direct_hits = {}

        q_ms2d_emb = ms2d.embed_spectrum(q["q_mzs"], q["q_ints"])

        if len(dir_cands) and len(qm):
            for r_idx in dir_cands:
                a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                if b <= a: continue
                rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                if len(rm) == 0: continue
                sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                r_ik = ref_iks[r_idx]
                if sim > direct_hits.get(r_ik, 0.0): direct_hits[r_ik] = sim

                # MS2DeepScore
                if r_idx not in ms2d_ref_cache:
                    ms2d_ref_cache[r_idx] = ms2d.embed_spectrum(ref_allmz[a:b], ref_allin[a:b])
                sim_ms2d = ms2d.similarity(q_ms2d_emb, ms2d_ref_cache[r_idx])
                if sim_ms2d > ms2d_direct_hits.get(r_ik, 0.0): ms2d_direct_hits[r_ik] = sim_ms2d

        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        ms2d_direct_sim = np.array([ms2d_direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # Shifted Analog Retrieval
        lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]

        analog_sim = np.zeros(n_cands, dtype=np.float32)
        if len(analog_cands) > 0 and len(qm) > 0:
            shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
            shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
            qual = np.where(shift_sims >= 0.15)[0]
            if len(qual) > 0:
                top_k = qual[np.argsort(-shift_sims[qual])[:60]]
                top_w = shift_sims[top_k]
                top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                valid_mask = top_fp_idx >= 0
                if np.any(valid_mask):
                    ret_fps = cand_fps[top_fp_idx[valid_mask]]
                    ret_w = top_w[valid_mask]
                    for r_fp, w in zip(ret_fps, ret_w):
                        intersection = popcount_lut[pool_fps & r_fp].sum(axis=1)
                        union = popcount_lut[pool_fps | r_fp].sum(axis=1)
                        tan = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
                        score_contrib = (tan ** 2) * (w ** 2)
                        analog_sim = np.maximum(analog_sim, score_contrib)

        # FPNet
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        z_fpnet = _z(score_fpnet_raw)

        # MetFrag
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
        z_frag = _z(frag_scores)

        # GBDT Features & Prediction
        d_max = float(direct_sim.max()) if n_cands else 0.0
        a_max = float(analog_sim.max()) if n_cands else 0.0
        f_max = float(frag_scores.max()) if n_cands else 0.0
        fp_max = float(raw_fpnet.max()) if n_cands else 0.0

        X_feats = np.column_stack([
            direct_sim, _rank_norm(direct_sim), np.full(n_cands, d_max), direct_sim - d_max, (direct_sim > 0).astype(np.float32),
            analog_sim, _rank_norm(analog_sim), np.full(n_cands, a_max), analog_sim - a_max,
            analog_sim, analog_sim, analog_sim, analog_sim, np.full(n_cands, a_max),
            np.full(n_cands, np.log(max(n_cands, 1))),
            _z(raw_fpnet), _rank_norm(raw_fpnet), raw_fpnet - fp_max, z_fpnet, _rank_norm(score_fpnet_raw), (raw_fpnet == fp_max).astype(np.float32),
            frag_scores, _rank_norm(frag_scores), frag_scores - f_max, z_frag
        ]).astype(np.float32)

        p_gbdt = np.mean([clf.predict_proba(X_feats)[:, 1] for clf in rankers], axis=0)
        z_gbdt = _z(p_gbdt)

        # ── VARIANT SCORES ──
        # M0: V20 (+10 Hard Shield)
        s_m0 = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet
        if d_max >= 0.85: s_m0[int(np.argmax(direct_sim))] += 10.0

        # M1: V20 Continuous (No Shield)
        s_m1 = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

        # M2: V24 Frozen Frontier (Kaggle SOTA 0.269)
        s_m2 = p_gbdt + 0.05 * score_mass + 0.50 * z_frag
        if d_max >= 0.85: s_m2[int(np.argmax(direct_sim))] += 10.0
        elif d_max >= 0.70: s_m2[int(np.argmax(direct_sim))] += 2.0

        # M3: R5 Physics Anchor + Residual (No Shield: a=0.30, b=0.50)
        s_m3 = s_m1 + 0.30 * z_gbdt + 0.50 * z_frag

        # M4: R7 Physics Anchor + Residual + SoftDirect
        s_m4 = s_m1 + 0.30 * z_gbdt + 0.50 * z_frag + 2.0 * np.maximum(0.0, direct_sim - 0.70)

        # M5: Proposed Rule: S_R5 + 1.20 * max(0, S_MS2D - 0.50) * I(S_direct >= 0.50)
        cond_mask = (direct_sim >= 0.50).astype(np.float32)
        s_m5 = s_m3 + 1.20 * np.maximum(0.0, ms2d_direct_sim - 0.50) * cond_mask

        # M6: Continuous Direct-Gated: S_R5 + 2.0 * max(0, S_direct - 0.70) * S_MS2D
        s_m6 = s_m3 + 2.0 * np.maximum(0.0, direct_sim - 0.70) * ms2d_direct_sim

        # M7: Concordance Gated: S_R5 + 2.5 * max(0, S_direct - 0.70) * (S_MS2D ** 2)
        s_m7 = s_m3 + 2.5 * np.maximum(0.0, direct_sim - 0.70) * (ms2d_direct_sim ** 2)

        query_eval_data.append({
            "query_idx": q_idx, "query_id": q["query_id"], "layer": q["layer"],
            "dataset": q["dataset"], "cohort": q["cohort"], "true_pos": true_pos,
            "s_m0": s_m0, "s_m1": s_m1, "s_m2": s_m2, "s_m3": s_m3,
            "s_m4": s_m4, "s_m5": s_m5, "s_m6": s_m6, "s_m7": s_m7,
        })

    print(f"\nAll {len(all_queries)} queries processed in {time.time()-t_start_eval:.1f}s!\n")

    # 4. Results Aggregation Across All 3 Layers
    models = {
        "M0: V20 Baseline (+10 Shield)": lambda d: d["s_m0"],
        "M1: V20 Continuous (No Shield)": lambda d: d["s_m1"],
        "M2: V24 Frozen Frontier (Kaggle 0.269)": lambda d: d["s_m2"],
        "M3: R5 Physics Anchor + Residual": lambda d: d["s_m3"],
        "M4: R7 Physics + Residual + SoftDirect": lambda d: d["s_m4"],
        "M5: Proposed Rule: +1.20*MS2D*I(dir>=0.50)": lambda d: d["s_m5"],
        "M6: Gated MS2Deep: +2.0*max(0,dir-0.7)*MS2D": lambda d: d["s_m6"],
        "M7: Concordance: +2.5*max(0,dir-0.7)*MS2D^2": lambda d: d["s_m7"],
    }

    data_A = [d for d in query_eval_data if d["layer"] == "Layer A"]
    data_B = [d for d in query_eval_data if d["layer"] == "Layer B"]
    data_C = [d for d in query_eval_data if d["layer"] == "Layer C"]

    print("=" * 120)
    print(f"{'Model Configuration':<42} | {'Layer A MRR':<11} | {'C1':<7} | {'C2':<7} | {'C3':<7} | {'Layer B (GNPS)':<14} | {'Layer C (Frozen)':<16} | {'Hit@1':<7}")
    print("-" * 120)

    summary = {}
    for name, fn in models.items():
        preds_all = [fn(d) for d in query_eval_data]
        mA = calc_metrics(preds_all, data_A, None)
        mC1 = calc_metrics(preds_all, data_A, "C1")
        mC2 = calc_metrics(preds_all, data_A, "C2")
        mC3 = calc_metrics(preds_all, data_A, "C3")
        mB = calc_metrics(preds_all, data_B, None)
        mC = calc_metrics(preds_all, data_C, None)
        mTotal = calc_metrics(preds_all, query_eval_data, None)

        summary[name] = {
            "LayerA": mA["MRR"], "C1": mC1["MRR"], "C2": mC2["MRR"], "C3": mC3["MRR"],
            "LayerB": mB["MRR"], "LayerC": mC["MRR"], "Hit1": mTotal["Hit@1"]
        }
        print(f"{name:<42} | {mA['MRR']:<11.4f} | {mC1['MRR']:<7.4f} | {mC2['MRR']:<7.4f} | {mC3['MRR']:<7.4f} | {mB['MRR']:<14.4f} | {mC['MRR']:<16.4f} | {mTotal['Hit@1']:<7.4f}")

    print("=" * 120 + "\n")

    out_file = ROOT / "artifacts/validation/conditional_ms2deepscore_three_layers_results.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved three-layer conditional MS2DeepScore results to {out_file}!")


if __name__ == "__main__":
    main()
