"""Evaluate Conditional MS2DeepScore Formula Across Layers A, B, and C.

Evaluates the user's specific test request:
Formula: S = S_V20 + 0.30 * z(P_GBDT) + 0.50 * z_frag + 1.20 * max(0, S_MS2Deep - 0.50) * I(S_direct >= 0.50)

Evaluates across:
- Layer A: Clean-v4 (N=450, C1/C2/C3)
- Layer B: Fresh GNPS (N=70)
- Layer C: Frozen Holdout (N=36)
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
    explain_score_adduct, get_candidate_6930_fp, fragment_masses_single
)
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))
from submission_script import assemble_features  # noqa: E402

N_DEP_FEAT = 31

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def _rank_norm(x):
    nc = len(x)
    if nc <= 1: return np.zeros_like(x)
    order = np.argsort(np.argsort(x))
    return (order / (nc - 1.0)).astype(np.float32)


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
    print("  EVALUATING CONDITIONAL MS2DEEPSCORE ACROSS LAYERS A, B, AND C")
    print("  Testing Formula Against Frozen Holdout & Clean Benchmarks")
    print(f"  Device: {DEVICE}")
    print("=" * 115, flush=True)

    t0 = time.time()
    # 1. Load Candidate Union & Reference Library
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

    # Models
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )
    with open(ROOT / "artifacts/gbdt_ensemble_8.pkl", "rb") as f:
        rankers = pickle.load(f)

    ms2d = MS2DeepScoreEncoder(ROOT / "artifacts/ms2deepscore/ms2deepscore_clean_library.pt", device=DEVICE)
    print(f"Loaded assets in {time.time()-t0:.1f}s.")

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

    # Reference MS2DeepScore cache
    ms2d_ref_cache = {}

    print("Extracting features across all 556 queries...", flush=True)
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
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])

        # Mass physics
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

        # Direct Spectral Retrieval + MS2DeepScore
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

                if r_idx not in ms2d_ref_cache:
                    ms2d_ref_cache[r_idx] = ms2d.embed_spectrum(ref_allmz[a:b], ref_allin[a:b])
                sim_ms2d = ms2d.similarity(q_ms2d_emb, ms2d_ref_cache[r_idx])
                if sim_ms2d > ms2d_direct_hits.get(r_ik, 0.0): ms2d_direct_hits[r_ik] = sim_ms2d

        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        ms2d_direct_sim = np.array([ms2d_direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_max = float(direct_sim.max()) if n_cands > 0 else 0.0
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # Shifted Analog Retrieval
        lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]

        analog_sim = np.zeros(n_cands, dtype=np.float32)
        best_analog_val = 0.0
        ret_fps = None
        ret_6930 = None
        analog_w = None
        if len(analog_cands) > 0 and len(qm) > 0:
            shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
            shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
            qual = np.where(shift_sims >= 0.15)[0]
            if len(qual) > 0:
                top_k = qual[np.argsort(-shift_sims[qual])[:60]]
                top_w = shift_sims[top_k]
                best_analog_val = float(np.max(top_w))
                top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                valid_mask = top_fp_idx >= 0
                if np.any(valid_mask):
                    ret_fps = cand_fps[top_fp_idx[valid_mask]]
                    ret_w = top_w[valid_mask]
                    # The deployed assemble_features expects unpacked 6930-bit floats,
                    # while the tanimoto loop above uses the packed 256-byte form.
                    # top_fp_idx holds global candidate indices, so map them into
                    # pool-local positions before indexing the unpacked matrix.
                    gidx = top_fp_idx[valid_mask]
                    pos = np.searchsorted(cands_idx, gidx)
                    pos = np.clip(pos, 0, len(cands_idx) - 1)
                    in_pool = cands_idx[pos] == gidx
                    ret_6930 = pool_6930_fps[pos[in_pool]] if np.any(in_pool) else None
                    # assemble_features wants one weight per retained analog
                    # reference, aligned with the analog fingerprint columns.
                    analog_w = ret_w[in_pool] if ret_6930 is not None else None
                    for r_fp, w in zip(ret_fps, ret_w):
                        intersection = popcount_lut[pool_fps & r_fp].sum(axis=1)
                        union = popcount_lut[pool_fps | r_fp].sum(axis=1)
                        tan = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
                        score_contrib = (tan ** 2) * (w ** 2)
                        analog_sim = np.maximum(analog_sim, score_contrib)

        a_max = float(analog_sim.max()) if n_cands > 0 else 0.0

        # FPNet Structural Likelihoods
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        raw_fpnet = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        z_fpnet = _z(score_fpnet_raw)
        fp_max = float(raw_fpnet.max())

        # Fragmentation Coherence
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
        z_frag = _z(frag_scores)
        f_max = float(frag_scores.max()) if n_cands > 0 else 0.0

        # GBDT Features
        X_feats = np.column_stack([
            direct_sim, _rank_norm(direct_sim), np.full(n_cands, d_max), direct_sim - d_max, (direct_sim > 0).astype(np.float32),
            analog_sim, _rank_norm(analog_sim), np.full(n_cands, a_max), analog_sim - a_max,
            analog_sim, analog_sim, analog_sim, analog_sim, np.full(n_cands, best_analog_val),
            np.full(n_cands, np.log(max(n_cands, 1))),
            _z(raw_fpnet), _rank_norm(raw_fpnet), raw_fpnet - fp_max, z_fpnet, _rank_norm(score_fpnet_raw), (raw_fpnet == fp_max).astype(np.float32),
            frag_scores, _rank_norm(frag_scores), frag_scores - f_max, z_frag
        ]).astype(np.float32)

        p_gbdt = np.mean([clf.predict_proba(X_feats)[:, 1] for clf in rankers], axis=0)
        z_gbdt = _z(p_gbdt)

        # Deployed layout: the exact 31-feature assembly and the exact 12-model
        # bagged ranker used by the competition kernel. The 25-feature proxy above
        # has a different posterior scale, which is why residuals tuned on it did
        # not transfer (see artifacts/validation/negative_result_v31_*.json).
        X_dep = assemble_features(pool_6930_fps, direct_sim, ret_6930, analog_w, z_logits, frag_scores)

        s_v20_continuous = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

        query_eval_data.append({
            "query_idx": q_idx, "query_id": q["query_id"], "layer": q["layer"], "dataset": q["dataset"],
            "cohort": q["cohort"], "true_pos": true_pos, "n_cands": n_cands, "direct_sim": direct_sim,
            "d_max": d_max, "ms2d_direct_sim": ms2d_direct_sim, "s_v20_continuous": s_v20_continuous,
            "p_gbdt": p_gbdt, "z_gbdt": z_gbdt, "z_frag": z_frag,
            "analog_sim": analog_sim, "raw_fpnet": raw_fpnet, "frag_scores": frag_scores,
            "X_dep": X_dep.astype(np.float32)
        })

        if (q_idx + 1) % 50 == 0:
            print(f"Processed {q_idx+1}/{len(all_queries)} queries ({time.time()-t_start:.1f}s)...", flush=True)

    print(f"All features extracted in {time.time()-t_start:.1f}s!\n")

    # Deployed-posterior cache: 31-feature assembly + the competition ranker.
    t_rank = time.time()
    dep_rankers = []
    rz = np.load(ROOT / "artifacts/ranker_public/rank_train.npz")
    Xtr = rz["X"][:, :N_DEP_FEAT]
    ytr, mtr = rz["Y"], rz["M"]
    for w1 in (0.35, 0.45, 0.55):
        W = np.where(mtr == 0, w1, 1.0 - w1)
        for seed in (0, 1, 2, 3):
            params = dict(max_depth=6, max_iter=500, learning_rate=0.03,
                          min_samples_leaf=80, l2_regularization=1.0, random_state=seed)
            clf = HistGradientBoostingClassifier(**params)
            clf.fit(Xtr, ytr, sample_weight=W)
            dep_rankers.append(clf)
    print(f"Deployed ranker: {len(dep_rankers)} models on {Xtr.shape} in {time.time()-t_rank:.1f}s")

    dep_p = np.concatenate([
        np.mean([clf.predict_proba(d["X_dep"][:, :N_DEP_FEAT])[:, 1] for clf in dep_rankers], axis=0)
        for d in query_eval_data
    ]).astype(np.float32)

    cache_payload = {
        "direct_sim": np.concatenate([d["direct_sim"] for d in query_eval_data]),
        "ms2d_direct_sim": np.concatenate([d["ms2d_direct_sim"] for d in query_eval_data]),
        "analog_sim": np.concatenate([d["analog_sim"] for d in query_eval_data]) if "analog_sim" in query_eval_data[0] else np.zeros(0, dtype=np.float32),
        "raw_fpnet": np.concatenate([d["raw_fpnet"] for d in query_eval_data]) if "raw_fpnet" in query_eval_data[0] else np.zeros(0, dtype=np.float32),
        "frag_scores": np.concatenate([d["frag_scores"] for d in query_eval_data]) if "frag_scores" in query_eval_data[0] else np.zeros(0, dtype=np.float32),
        "p_gbdt": np.concatenate([d["p_gbdt"] for d in query_eval_data]),
        "p_dep": dep_p,
        "X_dep": np.concatenate([d["X_dep"] for d in query_eval_data]).astype(np.float32),
        "n_cands": np.array([d["n_cands"] for d in query_eval_data], dtype=np.int32),
        "true_pos": np.array([d["true_pos"] for d in query_eval_data], dtype=np.int32),
        "offsets": np.concatenate([[0], np.cumsum([d["n_cands"] for d in query_eval_data])]).astype(np.int64),
    }
    meta = [
        {"query_idx": d["query_idx"], "query_id": d["query_id"], "layer": d["layer"],
         "cohort": d["cohort"], "dataset": d["dataset"]}
        for d in query_eval_data
    ]
    cache_file = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache.npz"
    np.savez_compressed(cache_file, **cache_payload)
    meta_file = ROOT / "artifacts/validation/ms2deep_rule_sweep_cache_meta.json"
    with open(meta_file, "w") as f:
        json.dump(meta, f)
    print(f"Rule-sweep cache written to {cache_file}\n")

    # 4. Construct Models for Evaluation
    # Baseline V20 (+10 Shield)
    p_V20_shield = []
    for d in query_eval_data:
        sc = d["s_v20_continuous"].copy()
        if d["d_max"] >= 0.85: sc[int(np.argmax(d["direct_sim"]))] += 10.0
        p_V20_shield.append(sc)

    # V24 SOTA (Dual Shield) [Kaggle 0.269]
    p_V24_sota = []
    for d in query_eval_data:
        sc = d["p_gbdt"].copy()
        if d["d_max"] >= 0.88:
            sc[int(np.argmax(d["direct_sim"]))] += 10.0
        elif d["d_max"] >= 0.70:
            sc[int(np.argmax(d["direct_sim"]))] += 1.5
        p_V24_sota.append(sc)

    # R5: Physics Anchor + Residual (No Shield)
    p_R5 = [d["s_v20_continuous"] + 0.30 * d["z_gbdt"] + 0.50 * d["z_frag"] for d in query_eval_data]

    # R7: Physics Anchor + Residual + SoftDirect
    p_R7 = [
        d["s_v20_continuous"] + 0.30 * d["z_gbdt"] + 0.50 * d["z_frag"] + 2.0 * np.maximum(0.0, d["direct_sim"] - 0.70)
        for d in query_eval_data
    ]

    # Proposed Production Rule 1: Continuous Anchor + GBDT + Frag + Conditional MS2Deep
    # S = S_V20_cont + 0.30*z_GBDT + 0.50*z_frag + 1.20*max(0, MS2Deep-0.50)*I(direct>=0.50)
    p_prop_cont = [
        d["s_v20_continuous"] + 0.30 * d["z_gbdt"] + 0.50 * d["z_frag"] +
        1.20 * np.maximum(0.0, d["ms2d_direct_sim"] - 0.50) * (d["direct_sim"] >= 0.50).astype(np.float32)
        for d in query_eval_data
    ]

    # Proposed Production Rule 2: SoftDirect + Conditional MS2Deep
    p_prop_softdir = [
        d["s_v20_continuous"] + 0.30 * d["z_gbdt"] + 0.50 * d["z_frag"] +
        2.0 * np.maximum(0.0, d["direct_sim"] - 0.70) +
        1.20 * np.maximum(0.0, d["ms2d_direct_sim"] - 0.50) * (d["direct_sim"] >= 0.50).astype(np.float32)
        for d in query_eval_data
    ]

    # Proposed Production Rule 3: Physics Anchor + Calibrated Shield (Fires only if Direct >= 0.85 AND MS2Deep >= 0.75)
    p_prop_calibrated_shield = []
    for d in query_eval_data:
        sc = d["s_v20_continuous"] + 0.30 * d["z_gbdt"] + 0.50 * d["z_frag"]
        # Calibrated Shield: require spectral consensus
        top_d_idx = int(np.argmax(d["direct_sim"]))
        if d["d_max"] >= 0.85 and d["ms2d_direct_sim"][top_d_idx] >= 0.75:
            sc[top_d_idx] += 10.0
        elif d["d_max"] >= 0.70:
            sc[top_d_idx] += 1.50
        p_prop_calibrated_shield.append(sc)

    # Proposed Production Rule 4: V20 + Conditional MS2Deep (No GBDT, calibrated shield)
    p_v20_ms2d_calibrated = []
    for d in query_eval_data:
        sc = d["s_v20_continuous"] + 0.50 * d["z_frag"]
        top_d_idx = int(np.argmax(d["direct_sim"]))
        if d["d_max"] >= 0.85 and d["ms2d_direct_sim"][top_d_idx] >= 0.75:
            sc[top_d_idx] += 10.0
        elif d["d_max"] >= 0.70:
            sc[top_d_idx] += 1.50
        p_v20_ms2d_calibrated.append(sc)

    models = {
        "V20 Baseline (+10 Shield)": p_V20_shield,
        "V24 SOTA (Dual Shield) [0.269]": p_V24_sota,
        "Physics+Residual (R5, No Shield)": p_R5,
        "Physics+Residual+SoftDirect (R7)": p_R7,
        "Proposed Continuous + MS2DeepCond": p_prop_cont,
        "Proposed SoftDirect + MS2DeepCond": p_prop_softdir,
        "Calibrated Shield (Direct+MS2Deep)": p_prop_calibrated_shield,
        "V20+Frag+CalibratedShield+MS2Deep": p_v20_ms2d_calibrated,
    }

    # 5. Print Results Table
    print("=" * 140)
    print(f"{'Variant / Configuration':<38} | {'Layer A MRR':<11} | {'C1 MRR':<8} | {'C2 MRR':<8} | {'C3 MRR':<8} | {'Layer B MRR':<11} | {'Layer C MRR':<11} | {'Hit@1':<8}")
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
        print(f"{name:<38} | {mA['MRR']:<11.4f} | {mC1['MRR']:<8.4f} | {mC2['MRR']:<8.4f} | {mC3['MRR']:<8.4f} | {mB['MRR']:<11.4f} | {mC['MRR']:<11.4f} | {mAll['Hit@1']:<8.4f}")

    print("=" * 140 + "\n")

    # 6. Save results to JSON
    out_file = ROOT / "artifacts/validation/conditional_ms2deepscore_evaluation_results.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved to {out_file}!")


if __name__ == "__main__":
    main()
