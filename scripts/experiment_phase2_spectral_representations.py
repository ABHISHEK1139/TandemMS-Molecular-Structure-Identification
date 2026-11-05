"""Phase II: Comprehensive Spectral Representation & Orthogonality Experiment.

Evaluates whether Spec2Vec structural-fragment embeddings and MS2DeepScore
learned representations provide orthogonal information to resolve V20 isomer errors.

Architecture:
Channel 1: V20 Physics Anchor (Mass + Direct Spectrum Entropy + Analog Cosine + FPNet Structure)
Channel 2: Spec2Vec (Direct peak/loss Word2Vec Cosine + Shifted Analog)
Channel 3: MS2DeepScore (Siamese Neural Spectral Embedding Cosine)
Channel 4: MetFrag / FragTree (Combinatorial Fragment Adduct Coherence)

Experimental Configurations:
E2-A: V20 (Physics Anchor, No Shield)
E2-B: V20 + Spec2Vec
E2-C: V20 + MS2DeepScore
E2-D: V20 + Spec2Vec + MS2DeepScore
E2-E: Full Representation Ensemble (V20 + Spec2Vec + MS2DeepScore + FPNet + MetFrag)

Orthogonality Diagnostics:
When V20 Top-1 is WRONG:
1. V20 wrong, Spec2Vec correct, MS2DeepScore wrong
2. V20 wrong, Spec2Vec wrong, MS2DeepScore correct
3. V20 wrong, both correct (Mutual reinforcement)
4. V20 wrong, both wrong (Remaining hard cases)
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
from src.models.spec2vec_engine import Spec2VecEncoder
from src.models.ms2deepscore_engine import MS2DeepScoreEncoder
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, get_candidate_6930_fp, fragment_masses_single
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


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
    print("  PHASE II: ORTHOGONAL SPECTRAL REPRESENTATIONS (SPEC2VEC & MS2DEEPSCORE)")
    print("  Evaluating Complementary Channels for Isomer Ambiguity Resolution")
    print(f"  Execution Device: {DEVICE}")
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

    # Load Spec2Vec Model
    spec2vec_model_path = ROOT / "artifacts/spec2vec/spec2vec_clean_library.model"
    print(f"Loading Spec2Vec model from {spec2vec_model_path}...")
    s2v = Spec2VecEncoder(spec2vec_model_path)
    print(f"Spec2Vec loaded (vocab={len(s2v.wv):,}, dim={s2v.dim}).")

    # Load MS2DeepScore Model
    ms2deep_path = ROOT / "artifacts/ms2deepscore/ms2deepscore_clean_library.pt"
    print(f"Loading MS2DeepScore model from {ms2deep_path}...")
    ms2d = MS2DeepScoreEncoder(ms2deep_path, device=DEVICE)
    print(f"MS2DeepScore loaded on {DEVICE} (input_dim=1480, dim=256).")

    # Load FPNet
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )
    print(f"Loaded candidate catalog ({len(cands_df):,}), library ({len(df_ref):,}), and models in {time.time()-t0:.1f}s.")

    # 2. Load Queries: Layer A (Clean-v4, N=450)
    print("Loading Clean-v4 benchmark queries...", flush=True)
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))
    c3_ids = set(split_data.get("c3_inchikey14", []))

    queries = []
    for _, row in b_df.iterrows():
        ik = str(row["true_inchikey14"])
        coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue
        queries.append({
            "query_id": row["query_id"], "cohort": coh, "ik": ik,
            "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
            "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    print(f"Loaded {len(queries)} Clean-v4 queries.\n")

    # 3. Candidate Fragmentation Cache
    frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    if frag_cache_path.exists():
        print(f"Loading candidate fragmentation cache from {frag_cache_path}...")
        with open(frag_cache_path, "rb") as f:
            frag_cache = pickle.load(f)
        print(f"Loaded {len(frag_cache):,} cached fragmentations.")
    else:
        print("Building candidate fragmentation cache...", flush=True)
        all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in queries]))
        frag_cache = {}
        for c_idx in all_needed_cand_idx:
            frag_cache[c_idx] = fragment_masses_single(cand_smiles[c_idx])
        with open(frag_cache_path, "wb") as f:
            pickle.dump(frag_cache, f)
        print(f"Cached {len(frag_cache):,} unique candidate fragmentations and saved to disk.")

    # In-memory caches for reference embeddings
    s2v_ref_cache = {}
    ms2d_ref_cache = {}

    # 4. Evaluation Loop
    query_eval_data = []
    t_start_eval = time.time()

    for q_idx, q in enumerate(queries):
        if (q_idx + 1) % 50 == 0:
            print(f"  Processed {q_idx + 1}/{len(queries)} queries ({time.time()-t_start_eval:.1f}s)...", flush=True)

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

        analog_sim = np.zeros(n_cands, dtype=np.float32)
        top_analog_rep_indices = []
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
                    top_analog_rep_indices = analog_cands[top_k[valid_mask]]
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

        # Fragmentation Coherence
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
        z_frag = _z(frag_scores)

        # ── SPEC2VEC COMPUTATION ───────────────────────────────────────────────
        q_s2v_emb = s2v.embed_spectrum(q["q_mzs"], q["q_ints"], q["p_mz"])
        s2v_direct_hits = {}
        if len(dir_cands):
            for r_idx in dir_cands:
                if r_idx not in s2v_ref_cache:
                    a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                    s2v_ref_cache[r_idx] = s2v.embed_spectrum(ref_allmz[a:b], ref_allin[a:b], ref_nms[r_idx])
                sim_s2v = s2v.similarity(q_s2v_emb, s2v_ref_cache[r_idx])
                r_ik = ref_iks[r_idx]
                if sim_s2v > s2v_direct_hits.get(r_ik, 0.0):
                    s2v_direct_hits[r_ik] = sim_s2v
        s2v_direct_sim = np.array([s2v_direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)

        # ── MS2DEEPSCORE COMPUTATION ──────────────────────────────────────────
        q_ms2d_emb = ms2d.embed_spectrum(q["q_mzs"], q["q_ints"])
        ms2d_direct_hits = {}
        if len(dir_cands):
            for r_idx in dir_cands:
                if r_idx not in ms2d_ref_cache:
                    a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                    ms2d_ref_cache[r_idx] = ms2d.embed_spectrum(ref_allmz[a:b], ref_allin[a:b])
                sim_ms2d = ms2d.similarity(q_ms2d_emb, ms2d_ref_cache[r_idx])
                r_ik = ref_iks[r_idx]
                if sim_ms2d > ms2d_direct_hits.get(r_ik, 0.0):
                    ms2d_direct_hits[r_ik] = sim_ms2d
        ms2d_direct_sim = np.array([ms2d_direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)

        # Base Physical V20 Score (No Shield)
        s_v20 = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

        query_eval_data.append({
            "query_idx": q_idx, "query_id": q["query_id"], "cohort": q["cohort"],
            "true_pos": true_pos, "n_cands": n_cands, "s_v20": s_v20,
            "direct_sim": direct_sim, "s2v_direct_sim": s2v_direct_sim,
            "ms2d_direct_sim": ms2d_direct_sim, "z_frag": z_frag, "z_fpnet": z_fpnet
        })

    print(f"\nAll 450 queries processed in {time.time()-t_start_eval:.1f}s!\n", flush=True)

    # 5. Experimental Configurations
    models = {
        "E2-A: V20 (Physics Anchor, No Shield)": [
            d["s_v20"] for d in query_eval_data
        ],
        "E2-B: V20 + Spec2Vec": [
            d["s_v20"] + 1.50 * d["s2v_direct_sim"] for d in query_eval_data
        ],
        "E2-C: V20 + MS2DeepScore": [
            d["s_v20"] + 1.50 * d["ms2d_direct_sim"] for d in query_eval_data
        ],
        "E2-D: V20 + Spec2Vec + MS2DeepScore": [
            d["s_v20"] + 1.20 * d["s2v_direct_sim"] + 1.20 * d["ms2d_direct_sim"] for d in query_eval_data
        ],
        "E2-E: Full Representation + Frag Ensemble": [
            d["s_v20"] + 1.00 * d["s2v_direct_sim"] + 1.00 * d["ms2d_direct_sim"] + 0.50 * d["z_frag"] for d in query_eval_data
        ]
    }

    # 6. Results Table
    print("=" * 115)
    print(f"{'Configuration':<45} | {'Overall MRR':<11} | {'C1 MRR':<8} | {'C2 MRR':<8} | {'C3 MRR':<8} | {'Hit@1':<8} | {'Hit@5':<8}")
    print("-" * 115)

    summary = {}
    for name, preds in models.items():
        mAll = calc_metrics(preds, query_eval_data, None)
        mC1 = calc_metrics(preds, query_eval_data, "C1")
        mC2 = calc_metrics(preds, query_eval_data, "C2")
        mC3 = calc_metrics(preds, query_eval_data, "C3")

        summary[name] = {"MRR": mAll["MRR"], "C1": mC1["MRR"], "C2": mC2["MRR"], "C3": mC3["MRR"], "Hit1": mAll["Hit@1"], "Hit5": mAll["Hit@5"]}
        print(f"{name:<45} | {mAll['MRR']:<11.4f} | {mC1['MRR']:<8.4f} | {mC2['MRR']:<8.4f} | {mC3['MRR']:<8.4f} | {mAll['Hit@1']:<8.4f} | {mAll['Hit@5']:<8.4f}")

    print("=" * 115 + "\n")

    # 7. Crucial Scientific Diagnostic: Orthogonal Contingency Matrix
    print("=" * 90)
    print("  CRUCIAL SCIENTIFIC DIAGNOSTIC: ORTHOGONALITY CONTINGENCY WHEN V20 IS WRONG")
    print("=" * 90)

    p_v20 = models["E2-A: V20 (Physics Anchor, No Shield)"]
    p_s2v = models["E2-B: V20 + Spec2Vec"]
    p_ms2d = models["E2-C: V20 + MS2DeepScore"]

    v20_wrong_total = 0
    s2v_correct_ms2d_wrong = 0
    s2v_wrong_ms2d_correct = 0
    both_correct = 0
    both_wrong = 0

    s2v_rank_improvements = 0
    ms2d_rank_improvements = 0
    s2v_rank_degradations = 0
    ms2d_rank_degradations = 0

    for d in query_eval_data:
        tp = d["true_pos"]
        if tp < 0: continue
        sc_v20 = p_v20[d["query_idx"]]
        sc_s2v = p_s2v[d["query_idx"]]
        sc_ms2d = p_ms2d[d["query_idx"]]

        r_v20 = int(np.sum(sc_v20 > sc_v20[tp])) + 1
        r_s2v = int(np.sum(sc_s2v > sc_s2v[tp])) + 1
        r_ms2d = int(np.sum(sc_ms2d > sc_ms2d[tp])) + 1

        if r_s2v < r_v20: s2v_rank_improvements += 1
        elif r_s2v > r_v20: s2v_rank_degradations += 1

        if r_ms2d < r_v20: ms2d_rank_improvements += 1
        elif r_ms2d > r_v20: ms2d_rank_degradations += 1

        if r_v20 > 1:  # V20 Top-1 is WRONG
            v20_wrong_total += 1
            s2v_win = (r_s2v == 1)
            ms2d_win = (r_ms2d == 1)

            if s2v_win and not ms2d_win:
                s2v_correct_ms2d_wrong += 1
            elif not s2v_win and ms2d_win:
                s2v_wrong_ms2d_correct += 1
            elif s2v_win and ms2d_win:
                both_correct += 1
            else:
                both_wrong += 1

    print(f"Total Evaluated Queries: {len(query_eval_data)}")
    print(f"Total Queries where V20 Top-1 is WRONG: {v20_wrong_total}")
    print("-" * 90)
    print(f"1. V20 wrong | Spec2Vec correct | MS2DeepScore wrong: {s2v_correct_ms2d_wrong:3d} queries (Unique Spec2Vec rescues)")
    print(f"2. V20 wrong | Spec2Vec wrong   | MS2DeepScore correct: {s2v_wrong_ms2d_correct:3d} queries (Unique MS2DeepScore rescues)")
    print(f"3. V20 wrong | Both correct (Mutual reinforcement):   {both_correct:3d} queries")
    print(f"4. V20 wrong | Both wrong (Remaining hard cases):     {both_wrong:3d} queries")
    print("-" * 90)
    print(f"Overall Spec2Vec Rescues / Degradations:    {s2v_rank_improvements:3d} / {s2v_rank_degradations:3d} (Net: {s2v_rank_improvements - s2v_rank_degradations:+3d})")
    print(f"Overall MS2DeepScore Rescues / Degradations: {ms2d_rank_improvements:3d} / {ms2d_rank_degradations:3d} (Net: {ms2d_rank_improvements - ms2d_rank_degradations:+3d})")
    print("=" * 90 + "\n")

    # Save results
    out_file = ROOT / "artifacts/validation/phase2_spectral_representations_results.json"
    with open(out_file, "w") as f:
        json.dump({
            "summary": summary,
            "v20_wrong_total": v20_wrong_total,
            "contingency": {
                "s2v_correct_ms2d_wrong": s2v_correct_ms2d_wrong,
                "s2v_wrong_ms2d_correct": s2v_wrong_ms2d_correct,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
            },
            "spec2vec_net_rank": s2v_rank_improvements - s2v_rank_degradations,
            "ms2deepscore_net_rank": ms2d_rank_improvements - ms2d_rank_degradations,
        }, f, indent=2)
    print(f"Saved Phase II results to {out_file}!")


if __name__ == "__main__":
    main()
