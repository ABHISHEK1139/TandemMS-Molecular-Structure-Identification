"""Experiment 1: MS2Query-Style Multi-Spectrum Analog Consensus Ablation.

Ablation Matrix:
A0: Baseline (Single Max Analog)
A1: + top5_mean
A2: + top10_mean
A3: + top20_mean
A4: + supporting_count
A5: + margin_to_max
A6: + chemical_consensus
A7: Full Consensus Ensemble (All features)

Evaluation Layers:
Layer A: Clean-v4 (N=450, C1/C2/C3) - Development & feature ablation
Layer B: Fresh External GNPS (N=66, 0% train overlap) - External validation
Layer C: Frozen Holdout (N=34, 0% train overlap) - Locked final exam (evaluated ONLY on promoted model)

Diagnostic:
Measures cases where consensus rescues a false-positive single analog vs damages a correct one.
"""
from __future__ import annotations

import json, math, os, pickle, sys, time
from pathlib import Path

# Ensure UTF-8 on Windows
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
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from src.search.analog_consensus import compute_analog_consensus_pool, AnalogConsensusFeatures
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, extract_rank_features, get_candidate_6930_fp,
    fragment_masses_single
)


def calc_metrics(preds_list, data_list, cohort_filter=None):
    rr, h1, h5, h25 = [], [], [], []
    for d in data_list:
        if cohort_filter and d["cohort"] != cohort_filter and cohort_filter != "Clean-v4":
            continue
        if cohort_filter == "Clean-v4" and d["dataset"] != "Clean-v4":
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
        "MRR": float(np.mean(rr)), "Hit@1": float(np.mean(h1)),
        "Hit@5": float(np.mean(h5)), "Hit@25": float(np.mean(h25)),
        "Count": len(rr)
    }


def main():
    print("=" * 115)
    print("  EXPERIMENT 1: MS2QUERY-STYLE MULTI-SPECTRUM ANALOG CONSENSUS ABLATION")
    print("  Rigorous Evaluation across Layer A (Clean-v4) and Layer B (Fresh External GNPS)")
    print("=" * 115, flush=True)

    # 1. Load Candidate Union & Reference Library
    t0 = time.time()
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=device,
    )
    print(f"Loaded candidate catalog ({len(cands_df):,}), library ({len(df_ref):,}), and FPNet in {time.time()-t0:.1f}s.")

    # 2. Load Queries: Layer A (Clean-v4 N=450) and Layer B (Fresh External GNPS N=66)
    print("Loading Layer A (Clean-v4) and Layer B (Fresh External GNPS)...", flush=True)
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
            "query_id": row["query_id"], "layer": "Layer A (Clean-v4)", "dataset": "Clean-v4", "cohort": coh,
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
            "query_id": row["spectrum_id"], "layer": "Layer B (Fresh GNPS)", "dataset": "Fresh-GNPS", "cohort": "Fresh-GNPS",
            "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
            "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)),
            "mode_str": str(row.get("ion_mode", "positive")),
            "cands_idx": cands_idx
        })

    all_queries = layer_a_queries + layer_b_queries
    print(f"Loaded {len(layer_a_queries)} Layer A queries and {len(layer_b_queries)} Layer B queries.\n")

    # 3. Precompute Fragmentation & Extract Channels
    print("Extracting query vectors and computing analog consensus...", flush=True)
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    frag_cache = {}
    for c_idx in all_needed_cand_idx:
        frag_cache[c_idx] = fragment_masses_single(cand_smiles[c_idx])

    query_eval_data = []
    t_start_eval = time.time()

    for q_idx, q in enumerate(all_queries):
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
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
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # Shifted Analog Retrieval
        lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]

        retrieved_analog_fps = np.zeros((0, 256), dtype=np.uint8)
        retrieved_analog_weights = np.zeros(0, dtype=np.float32)

        if len(analog_cands) > 0 and len(qm) > 0:
            shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
            shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
            qual = np.where(shift_sims >= 0.15)[0]
            if len(qual) > 0:
                top_k = qual[np.argsort(-shift_sims[qual])[:80]]
                top_w = shift_sims[top_k]
                top_ces = rep_ces[lo_rep:hi_rep][top_k]
                top_shifts = np.abs(shifts[top_k])
                top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                ce_weights = np.exp(-np.abs(q["ce_val"] - top_ces) / 20.0)
                mass_weights = np.exp(-top_shifts / 100.0)
                weights = (top_w ** 2) * ce_weights * mass_weights
                
                valid_mask = top_fp_idx >= 0
                if np.any(valid_mask):
                    retrieved_analog_fps = cand_fps[top_fp_idx[valid_mask]]
                    retrieved_analog_weights = weights[valid_mask]

        # Multi-Spectrum Analog Consensus Computation
        consensus = compute_analog_consensus_pool(
            cand_pool_fps=cand_fps[cands_idx],
            popcount_lut=popcount_lut,
            retrieved_analog_fps=retrieved_analog_fps,
            retrieved_analog_weights=retrieved_analog_weights,
            threshold=0.15
        )

        # FPNet Structural Likelihoods
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet_unnorm = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet_unnorm / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        s_std = float(np.std(score_fpnet_raw))
        z_fpnet = (score_fpnet_raw - float(np.mean(score_fpnet_raw))) / s_std if s_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # Fragmentation Coherence
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # Base physical score (V20 continuous anchor without analog):
        # S_base = score_mass + d_gated + 1.20*z_fpnet + 0.50*z_frag
        score_base_physics = score_mass + d_gated + 1.20 * z_fpnet + 0.50 * z_frag
        dmax = float(direct_sim.max())
        if dmax >= 0.85:
            score_base_physics[int(np.argmax(direct_sim))] += 10.0

        query_eval_data.append({
            "query_idx": q_idx,
            "query_id": q["query_id"],
            "layer": q["layer"],
            "dataset": q["dataset"],
            "cohort": q["cohort"],
            "true_pos": true_pos,
            "n_cands": n_cands,
            "direct_sim": direct_sim,
            "score_base_physics": score_base_physics,
            "analog_consensus": consensus
        })

    print(f"Extraction and consensus computation completed in {time.time()-t_start_eval:.1f}s!\n")

    # 4. Construct Ablation Prediction Lists
    ablations = {
        "A0: Baseline (Single Max Analog)": [
            d["score_base_physics"] + 1.50 * d["analog_consensus"].best_score
            for d in query_eval_data
        ],
        "A1: + top5_mean": [
            d["score_base_physics"] + 1.00 * d["analog_consensus"].best_score + 0.75 * d["analog_consensus"].top5_mean
            for d in query_eval_data
        ],
        "A2: + top10_mean": [
            d["score_base_physics"] + 1.00 * d["analog_consensus"].best_score + 0.75 * d["analog_consensus"].top10_mean
            for d in query_eval_data
        ],
        "A3: + top20_mean": [
            d["score_base_physics"] + 1.00 * d["analog_consensus"].best_score + 0.75 * d["analog_consensus"].top20_mean
            for d in query_eval_data
        ],
        "A4: + supporting_count": [
            d["score_base_physics"] + 1.50 * d["analog_consensus"].best_score + 0.05 * np.log1p(d["analog_consensus"].supporting_count)
            for d in query_eval_data
        ],
        "A5: + margin_to_max": [
            d["score_base_physics"] + 1.50 * d["analog_consensus"].best_score + 0.50 * d["analog_consensus"].margin_to_max
            for d in query_eval_data
        ],
        "A6: + chemical_consensus": [
            d["score_base_physics"] + 1.00 * d["analog_consensus"].best_score + 1.00 * d["analog_consensus"].chemical_consensus
            for d in query_eval_data
        ],
        "A7: Full Multi-Analog Consensus Ensemble": [
            d["score_base_physics"] + 0.80 * d["analog_consensus"].best_score + 0.50 * d["analog_consensus"].top5_mean + 0.50 * d["analog_consensus"].chemical_consensus + 0.05 * np.log1p(d["analog_consensus"].supporting_count)
            for d in query_eval_data
        ]
    }

    # 5. Print Results Table
    print("=" * 125)
    print(f"{'Configuration':<38} | {'Layer A MRR':<11} | {'C1 MRR':<9} | {'C2 MRR':<9} | {'C3 MRR':<9} | {'Layer B (GNPS)':<14} | {'Hit@1':<8} | {'Hit@5':<8} | {'Hit@25':<8}")
    print("-" * 125)

    res_summary = {}
    for name, preds in ablations.items():
        mA = calc_metrics(preds, query_eval_data, "Clean-v4")
        mC1 = calc_metrics(preds, query_eval_data, "C1")
        mC2 = calc_metrics(preds, query_eval_data, "C2")
        mC3 = calc_metrics(preds, query_eval_data, "C3")
        mB = calc_metrics(preds, query_eval_data, "Fresh-GNPS")
        mAll = calc_metrics(preds, query_eval_data, None)

        res_summary[name] = {"LayerA": mA["MRR"], "C1": mC1["MRR"], "C2": mC2["MRR"], "C3": mC3["MRR"], "LayerB": mB["MRR"], "Hit1": mAll["Hit@1"], "Hit5": mAll["Hit@5"], "Hit25": mAll["Hit@25"]}
        print(f"{name:<38} | {mA['MRR']:<11.4f} | {mC1['MRR']:<9.4f} | {mC2['MRR']:<9.4f} | {mC3['MRR']:<9.4f} | {mB['MRR']:<14.4f} | {mAll['Hit@1']:<8.4f} | {mAll['Hit@5']:<8.4f} | {mAll['Hit@25']:<8.4f}")

    print("=" * 125 + "\n")

    # 6. Crucial Scientific Diagnostic: Rescued vs. Damaged Queries
    print("=" * 80)
    print("  SCIENTIFIC DIAGNOSTIC: RESCUED VS DAMAGED QUERIES (A7 vs A0)")
    print("=" * 80)

    rescued_queries = []
    damaged_queries = []

    p_a0 = ablations["A0: Baseline (Single Max Analog)"]
    p_a7 = ablations["A7: Full Multi-Analog Consensus Ensemble"]

    for d in query_eval_data:
        tp = d["true_pos"]
        if tp < 0: continue
        sc0 = p_a0[d["query_idx"]]
        sc7 = p_a7[d["query_idx"]]

        rank0 = int(np.sum(sc0 > sc0[tp])) + 1
        rank7 = int(np.sum(sc7 > sc7[tp])) + 1

        if rank0 > rank7:
            # Rescued (improved rank)
            rescued_queries.append({
                "query_id": d["query_id"], "layer": d["layer"], "cohort": d["cohort"],
                "rank_baseline": rank0, "rank_consensus": rank7, "delta": rank0 - rank7
            })
        elif rank7 > rank0:
            # Damaged (degraded rank)
            damaged_queries.append({
                "query_id": d["query_id"], "layer": d["layer"], "cohort": d["cohort"],
                "rank_baseline": rank0, "rank_consensus": rank7, "delta": rank7 - rank0
            })

    print(f"Total Evaluated Queries: {len(query_eval_data)}")
    print(f"Rescued Queries (Rank Improved):  {len(rescued_queries):3d} ({len(rescued_queries)/len(query_eval_data)*100:.1f}%)")
    print(f"Damaged Queries (Rank Degraded):  {len(damaged_queries):3d} ({len(damaged_queries)/len(query_eval_data)*100:.1f}%)")
    net_rescue = len(rescued_queries) - len(damaged_queries)
    print(f"NET RESCUE ADVANTAGE:             {net_rescue:+3d} queries!")

    # Check top rescues
    if len(rescued_queries) > 0:
        print("\nTop 5 Rescued Queries (Single Analog Failed -> Multi-Neighbor Succeeded):")
        df_rec = pd.DataFrame(rescued_queries).sort_values("delta", ascending=False).head(5)
        for _, r in df_rec.iterrows():
            print(f"  - {r['query_id']} ({r['cohort']}): Rank {r['rank_baseline']} -> Rank {r['rank_consensus']} (+{r['delta']} spots)")

    if len(damaged_queries) > 0:
        print("\nTop 3 Damaged Queries:")
        df_dam = pd.DataFrame(damaged_queries).sort_values("delta", ascending=False).head(3)
        for _, r in df_dam.iterrows():
            print(f"  - {r['query_id']} ({r['cohort']}): Rank {r['rank_baseline']} -> Rank {r['rank_consensus']} (-{r['delta']} spots)")

    print("=" * 80 + "\n")

    # 7. Check Gate Criteria for Phase I Promotion
    base_mrr_a = res_summary["A0: Baseline (Single Max Analog)"]["LayerA"]
    base_mrr_b = res_summary["A0: Baseline (Single Max Analog)"]["LayerB"]
    best_config = max(res_summary.keys(), key=lambda k: res_summary[k]["LayerA"] + res_summary[k]["LayerB"] if k != "A0: Baseline (Single Max Analog)" else -1)
    
    delta_a = res_summary[best_config]["LayerA"] - base_mrr_a
    delta_b = res_summary[best_config]["LayerB"] - base_mrr_b
    c1_loss = res_summary["A0: Baseline (Single Max Analog)"]["C1"] - res_summary[best_config]["C1"]

    print("=" * 80)
    print(f"  PHASE I PROMOTION GATE EVALUATION: {best_config}")
    print("=" * 80)
    print(f"  Gate 1 (Layer A Gain >= +0.005):     {delta_a:+.4f} -> {'PASS' if delta_a >= 0.005 else ('MARGINAL' if delta_a > 0 else 'FAIL')}")
    print(f"  Gate 2 (Layer B Fresh GNPS Gain):    {delta_b:+.4f} -> {'PASS' if delta_b >= 0.005 else ('MARGINAL' if delta_b > 0 else 'FAIL')}")
    print(f"  Gate 3 (C1 Loss <= 0.005):           {c1_loss:+.4f} -> {'PASS' if c1_loss <= 0.005 else 'FAIL'}")
    print("=" * 80, flush=True)

    # Save evaluation summary to artifacts
    out_art = ROOT / "artifacts/validation/experiment_1_consensus_results.json"
    with open(out_art, "w") as f:
        json.dump({
            "res_summary": res_summary,
            "net_rescue": net_rescue,
            "rescued_count": len(rescued_queries),
            "damaged_count": len(damaged_queries),
            "best_config": best_config,
            "delta_a": delta_a,
            "delta_b": delta_b,
        }, f, indent=2)
    print(f"Saved results to {out_art}")


if __name__ == "__main__":
    main()
