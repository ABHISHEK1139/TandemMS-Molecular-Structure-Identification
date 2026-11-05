"""Step B: Fragment + Neutral-Loss Coherence Experiment.

Evaluates the new fragment and neutral-loss coherence channel across:
- Layer A (Clean-v4, N=450, C1/C2/C3)
- Layer B (Fresh GNPS, N=70)
- Layer C (Frozen Holdout, N=36)

Configurations:
A: V20 Baseline
B: V20 + old MetFrag
C: V20 + new Fragment/Neutral-Loss Coherence
D: V20 + old MetFrag + new Coherence

Also tracks exact rank trajectories for the 64 target queries where MetFrag favors the truth.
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
from src.models.fragment_coherence import compute_fragment_coherence, detect_spectral_halogens
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, get_candidate_6930_fp, fragment_masses_single
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def calc_metrics(preds_list, data_list, filter_key=None, filter_val=None):
    rr, h1, h5, h25 = [], [], [], []
    for d in data_list:
        if filter_key and d[filter_key] != filter_val:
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
    print("  STEP B EXPERIMENT: FRAGMENT + NEUTRAL-LOSS COHERENCE")
    print("  Evaluating Single Isolated Channel Across Layers A, B, and C")
    print(f"  Device: {DEVICE}")
    print("=" * 115, flush=True)

    t0 = time.time()
    # 1. Load Candidate Union & Reference Library
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_forms = cands_df["molecular_formula"].values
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

    # Models
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )

    # 2. Load Queries for Layers A, B, and C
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
    print(f"Total Queries: {len(layer_a_queries)} Layer A, {len(layer_b_queries)} Layer B, {len(layer_c_queries)} Layer C ({len(all_queries)} total).")

    # Load Frag Cache
    frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    with open(frag_cache_path, "rb") as f:
        frag_cache = pickle.load(f)

    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    missing = [c for c in all_needed_cand_idx if c not in frag_cache]
    if len(missing):
        print(f"Fragmenting {len(missing)} missing candidates...")
        for c in missing:
            frag_cache[c] = fragment_masses_single(cand_smiles[c])

    # Load 64 target queries from error diagnosis
    diag_df = pd.read_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")
    target_64_qids = set(diag_df[diag_df["delta_frag"] < -0.20]["query_id"].values)
    print(f"Loaded {len(target_64_qids)} target queries where MetFrag favored truth in forensic report.\n")

    print("Extracting query vectors and evaluating candidate pools across all 3 layers...", flush=True)
    query_eval_data = []
    t_start = time.time()

    for q_idx, q in enumerate(all_queries):
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        m0 = q["m0"]
        target_idx = cand_k2i.get(q["ik"], -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
        pool_fps = cand_fps[cands_idx]
        pool_forms = cand_forms[cands_idx]
        pool_mass = cand_mass[cands_idx]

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

        if len(dir_cands) and len(qm):
            for r_idx in dir_cands:
                a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                if b <= a: continue
                rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                if len(rm) == 0: continue
                sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                r_ik = ref_iks[r_idx]
                if sim > direct_hits.get(r_ik, 0.0): direct_hits[r_ik] = sim

        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_max = float(direct_sim.max()) if n_cands > 0 else 0.0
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

        # FPNet Structural Likelihoods
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        z_fpnet = _z(score_fpnet_raw)

        # In-Silico Fragmentation & Coherence
        br_sc, cl_sc = detect_spectral_halogens(qm, qp)
        old_frag_scores = np.zeros(n_cands, dtype=np.float32)
        new_coherence_scores = np.zeros(n_cands, dtype=np.float32)

        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            old_frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
            new_coherence_scores[i_loc] = compute_fragment_coherence(
                fm, pool_mass[i_loc], str(pool_forms[i_loc]),
                qm, qp, q["p_mz"], q["adduct"], br_sc, cl_sc
            )

        z_old_frag = _z(old_frag_scores)
        z_coherence = _z(new_coherence_scores)

        # V20 Continuous Base
        s_v20_continuous = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

        query_eval_data.append({
            "query_idx": q_idx, "query_id": q["query_id"], "layer": q["layer"], "dataset": q["dataset"],
            "cohort": q["cohort"], "true_pos": true_pos, "n_cands": n_cands, "direct_sim": direct_sim,
            "d_max": d_max, "s_v20_continuous": s_v20_continuous,
            "z_old_frag": z_old_frag, "z_coherence": z_coherence,
            "is_target_64": (q["query_id"] in target_64_qids) and (q["layer"] == "Layer A")
        })

        if (q_idx + 1) % 50 == 0:
            print(f"Processed {q_idx+1}/{len(all_queries)} queries ({time.time()-t_start:.1f}s)...", flush=True)

    print(f"All features extracted in {time.time()-t_start:.1f}s!\n")

    # 4. Construct Models for Evaluation
    # Shielded Models (Anchor = V20 Baseline with Hard Shield):
    p_A0 = []
    p_B0 = []
    p_C0 = []
    p_D0 = []

    for d in query_eval_data:
        # Base with shield
        sc_base = d["s_v20_continuous"].copy()
        if d["d_max"] >= 0.85:
            sc_base[int(np.argmax(d["direct_sim"]))] += 10.0
        
        p_A0.append(sc_base)
        p_B0.append(sc_base + 0.50 * d["z_old_frag"])
        p_C0.append(sc_base + 0.50 * d["z_coherence"])
        p_D0.append(sc_base + 0.25 * d["z_old_frag"] + 0.35 * d["z_coherence"])

    # Continuous Models (No Hard Shield):
    p_A1 = [d["s_v20_continuous"] for d in query_eval_data]
    p_B1 = [d["s_v20_continuous"] + 0.50 * d["z_old_frag"] for d in query_eval_data]
    p_C1 = [d["s_v20_continuous"] + 0.50 * d["z_coherence"] for d in query_eval_data]
    p_D1 = [d["s_v20_continuous"] + 0.25 * d["z_old_frag"] + 0.35 * d["z_coherence"] for d in query_eval_data]

    models = {
        "A0: V20 Baseline (+10 Shield)": p_A0,
        "B0: V20 + old MetFrag (+10 Shield)": p_B0,
        "C0: V20 + new Coherence (+10 Shield)": p_C0,
        "D0: V20 + old MetFrag + Coherence (+10)": p_D0,
        "A1: V20 Continuous (No Shield)": p_A1,
        "B1: V20 + old MetFrag (No Shield)": p_B1,
        "C1: V20 + new Coherence (No Shield)": p_C1,
        "D1: V20 + old MetFrag + Coherence (No Shield)": p_D1,
    }

    # 5. Print Results Table
    print("=" * 140)
    print(f"{'Variant / Configuration':<42} | {'Layer A MRR':<11} | {'C1 MRR':<8} | {'C2 MRR':<8} | {'C3 MRR':<8} | {'Layer B MRR':<11} | {'Layer C MRR':<11} | {'Hit@1':<8}")
    print("-" * 140)

    summary = {}
    for name, preds in models.items():
        mA = calc_metrics(preds, query_eval_data, "layer", "Layer A")
        mC1 = calc_metrics(preds, query_eval_data, "cohort", "C1")
        mC2 = calc_metrics(preds, query_eval_data, "cohort", "C2")
        mC3 = calc_metrics(preds, query_eval_data, "cohort", "C3")
        mB = calc_metrics(preds, query_eval_data, "layer", "Layer B")
        mC = calc_metrics(preds, query_eval_data, "layer", "Layer C")
        mAll = calc_metrics(preds, query_eval_data, None)

        summary[name] = {
            "LayerA": mA["MRR"], "C1": mC1["MRR"], "C2": mC2["MRR"], "C3": mC3["MRR"],
            "LayerB": mB["MRR"], "LayerC": mC["MRR"], "Hit1": mAll["Hit@1"]
        }
        print(f"{name:<42} | {mA['MRR']:<11.4f} | {mC1['MRR']:<8.4f} | {mC2['MRR']:<8.4f} | {mC3['MRR']:<8.4f} | {mB['MRR']:<11.4f} | {mC['MRR']:<11.4f} | {mAll['Hit@1']:<8.4f}")

    print("=" * 140 + "\n")

    # 6. Detailed Rank Trajectory Diagnostic on the 64 Target Queries
    print("=" * 100)
    print(f"  DIAGNOSTIC: RANK TRAJECTORIES ACROSS THE TARGET 64 QUERIES (WHERE METFRAG FAVORS TRUTH)")
    print("=" * 100)

    target_entries = [d for d in query_eval_data if d["is_target_64"]]
    print(f"Total target queries found in Layer A: {len(target_entries)}")

    rank_trajectories = []
    improved_cnt = 0
    degraded_cnt = 0
    unchanged_cnt = 0
    promoted_to_1 = 0
    promoted_to_top5 = 0

    for d in target_entries:
        tp = d["true_pos"]
        if tp < 0: continue
        sc_v20 = p_A0[d["query_idx"]]
        sc_coh = p_D0[d["query_idx"]]

        r_v20 = int(np.sum(sc_v20 > sc_v20[tp])) + 1
        r_coh = int(np.sum(sc_coh > sc_coh[tp])) + 1

        delta_r = r_v20 - r_coh  # positive = improved rank
        if delta_r > 0:
            improved_cnt += 1
            if r_coh == 1: promoted_to_1 += 1
            if r_coh <= 5 and r_v20 > 5: promoted_to_top5 += 1
        elif delta_r < 0:
            degraded_cnt += 1
        else:
            unchanged_cnt += 1

        rank_trajectories.append({
            "query_id": d["query_id"],
            "cohort": d["cohort"],
            "r_v20": r_v20,
            "r_coh": r_coh,
            "delta_rank": delta_r
        })

    print(f"Rank Movements:")
    print(f"  - Improved Rank:   {improved_cnt}/{len(target_entries)} ({improved_cnt/len(target_entries)*100:.1f}%)")
    print(f"  - Degraded Rank:   {degraded_cnt}/{len(target_entries)} ({degraded_cnt/len(target_entries)*100:.1f}%)")
    print(f"  - Unchanged Rank:  {unchanged_cnt}/{len(target_entries)} ({unchanged_cnt/len(target_entries)*100:.1f}%)")
    print(f"  - Promoted to #1:  {promoted_to_1} queries ({promoted_to_1/len(target_entries)*100:.1f}%)")
    print(f"  - Promoted into Top 5: {promoted_to_top5} queries\n")

    # Sample top improvements
    df_ranks = pd.DataFrame(rank_trajectories)
    df_ranks = df_ranks.sort_values(by="delta_rank", ascending=False)
    print("Sample Notable Rank Promotions:")
    print(f"{'Query ID':<10} | {'Cohort':<8} | {'V20 Rank':<10} | {'Coherence Rank':<15} | {'Rank Change'}")
    print("-" * 65)
    for _, row in df_ranks.head(15).iterrows():
        chg = f"+{row['delta_rank']} spots" if row['delta_rank'] > 0 else f"{row['delta_rank']} spots"
        print(f"Query {row['query_id']:<4d} | {row['cohort']:<8} | Rank {row['r_v20']:<5d} | Rank {row['r_coh']:<10d} | {chg}")
    print("=" * 100 + "\n")

    # 7. Save results JSON
    out_file = ROOT / "artifacts/validation/step_b_fragment_coherence_results.json"
    with open(out_file, "w") as f:
        json.dump({
            "metrics": summary,
            "target_64_diagnostic": {
                "total_target": len(target_entries),
                "improved": improved_cnt,
                "degraded": degraded_cnt,
                "unchanged": unchanged_cnt,
                "promoted_to_1": promoted_to_1,
                "promoted_to_top5": promoted_to_top5,
                "top_improvements": df_ranks.head(20).to_dict(orient="records")
            }
        }, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
