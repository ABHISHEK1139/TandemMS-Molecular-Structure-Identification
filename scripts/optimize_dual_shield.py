"""Sweep Dual Shield Thresholds to Maximize C1 while Preserving C2/C3 GBDT Gains."""
import sys, time, pickle, json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, extract_rank_features, get_candidate_6930_fp,
    fragment_masses_single
)

def main():
    print("=" * 85)
    print("  DUAL SHIELD OPTIMIZATION SWEEP")
    print("=" * 85, flush=True)

    # 1. Load cached GBDT Ensemble
    with open(ROOT / "artifacts/gbdt_ensemble_8.pkl", "rb") as f:
        rankers = pickle.load(f)
    print("Loaded 8-model GBDT Ensemble.")

    # 2. Load Candidate Union & Reference Library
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

    # 3. Load queries
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))
    c3_ids = set(split_data.get("c3_inchikey14", []))

    eval_queries = []
    for _, row in b_df.iterrows():
        ik = str(row["true_inchikey14"])
        coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue
        eval_queries.append({
            "query_id": row["query_id"], "dataset": "Clean-v4", "cohort": coh,
            "ik": ik, "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
            "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    gnps_df = pd.read_parquet(ROOT / "artifacts/external/gnps_spectra.parquet")
    gnps_eval = []
    for _, row in gnps_df.iterrows():
        m = Chem.MolFromSmiles(row["canonical_smiles"])
        ik = Chem.MolToInchiKey(m)[:14] if m else None
        if not ik: continue
        adduct = str(row["precursor_type"])
        p_mz = float(row["precursor_mz"])
        m0 = neutral_mass(p_mz, adduct)
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue
        gnps_eval.append({
            "query_id": row.get("spectrum_id", f"GNPS_{len(gnps_eval)}"), "dataset": "GNPS", "cohort": "GNPS",
            "ik": ik, "p_mz": p_mz, "adduct": adduct, "m0": m0,
            "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)) if row.get("collision_energy") is not None else 25.0,
            "mode_str": "positive" if "+" in adduct else "negative",
            "cands_idx": cands_idx
        })
        if len(gnps_eval) >= 50: break

    all_queries = eval_queries + gnps_eval

    # 4. Extract raw features for each query and store raw arrays
    print("Extracting query vectors...", flush=True)
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    frag_cache = {}
    for c_idx in all_needed_cand_idx:
        frag_cache[c_idx] = fragment_masses_single(cand_smiles[c_idx])

    query_data = []
    for q in all_queries:
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
        m0 = q["m0"]
        target_idx = cand_k2i.get(q["ik"], -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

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
                if sim > direct_hits.get(r_ik, 0.0):
                    direct_hits[r_ik] = sim
        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # Analog
        lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]
        s_analog = np.zeros(n_cands, dtype=np.float32)
        top_analog_fps = None
        top_analog_sims = []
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
                analog_weights = (top_w ** 2) * ce_weights * mass_weights

                cand_pool_fps = cand_fps[cands_idx]
                cs_counts = popcount_lut[cand_pool_fps].sum(axis=-1)
                valid_afp_indices = [idx for idx in top_fp_idx if idx >= 0]
                if len(valid_afp_indices):
                    top_analog_fps = np.stack([get_candidate_6930_fp(cand_smiles[idx]) for idx in valid_afp_indices])
                    top_analog_sims = top_w[:len(valid_afp_indices)]

                for afp_idx, aw in zip(top_fp_idx, analog_weights):
                    if afp_idx >= 0 and aw > 0:
                        a_fp = cand_fps[afp_idx]
                        inter = np.bitwise_and(cand_pool_fps, a_fp)
                        inter_c = popcount_lut[inter].sum(axis=-1)
                        a_count = popcount_lut[a_fp].sum()
                        union_c = cs_counts + a_count - inter_c
                        tan = np.where(union_c > 0, inter_c / union_c, 0.0)
                        s_analog = np.maximum(s_analog, (tan * aw).astype(np.float32))

        # FPNet
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet_unnorm = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet_unnorm / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        s_std = float(np.std(score_fpnet_raw))
        z_fpnet = (score_fpnet_raw - float(np.mean(score_fpnet_raw))) / s_std if s_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # Fragmentation
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_cache[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], q["adduct"], tol=0.015)
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        score_linear = score_mass + d_gated + 1.5 * s_analog + 1.20 * z_fpnet + 0.50 * z_frag
        if float(direct_sim.max()) >= 0.85:
            score_linear[int(np.argmax(direct_sim))] += 10.0

        X_cand = extract_rank_features(
            cand_fp_bits=pool_6930_fps, cand_lib=direct_sim,
            analog_fp_bits=top_analog_fps, analog_sim=top_analog_sims,
            raw_fpnet=raw_fpnet_unnorm, frag_scores=frag_scores
        )
        pred_gbdt = np.mean([clf.predict_proba(X_cand)[:, 1] for clf in rankers], axis=0)
        score_gbdt_raw = pred_gbdt + 0.05 * score_mass

        query_data.append({
            "cohort": q["cohort"], "dataset": q["dataset"], "true_pos": true_pos,
            "direct_sim": direct_sim, "score_linear": score_linear, "score_gbdt_raw": score_gbdt_raw
        })

    # Save to disk for instant sweeps
    with open(ROOT / "artifacts/query_eval_vectors.pkl", "wb") as f:
        pickle.dump(query_data, f)
    print("Saved query eval vectors to disk.\n")

    # Evaluate multiple shielding strategies
    print("=" * 105)
    print(f"{'Strategy':<35} | {'C1 MRR':<10} | {'C2 MRR':<10} | {'C3 MRR':<10} | {'GNPS MRR':<10} | {'Clean-v4':<10} | {'ALL MRR':<10}")
    print("-" * 105)

    def calc_mrr(preds, cohort_filter=None):
        rr = []
        for d in query_data:
            if cohort_filter and d["cohort"] != cohort_filter and cohort_filter != "Clean-v4": continue
            if cohort_filter == "Clean-v4" and d["dataset"] != "Clean-v4": continue
            tp = d["true_pos"]
            if tp < 0:
                rr.append(0.0)
            else:
                sc = preds[d["query_idx"]]
                rank = int(np.sum(sc > sc[tp])) + 1
                rr.append(1.0 / rank if rank <= 25 else 0.0)
        return float(np.mean(rr))

    # Index queries
    for idx, d in enumerate(query_data): d["query_idx"] = idx

    strategies = {}

    # 1. Baseline Fixed Linear
    strategies["1. Fixed Linear (V20/V22 Baseline)"] = [d["score_linear"] for d in query_data]

    # 2. Pure GBDT
    strategies["2. Pure GBDT Meta-Ranker"] = [d["score_gbdt_raw"] for d in query_data]

    # 3. Dual Shield at various direct thresholds:
    for th in [0.85, 0.70, 0.50, 0.40, 0.30]:
        preds = []
        for d in query_data:
            sc = d["score_gbdt_raw"].copy()
            dmax = float(d["direct_sim"].max())
            if dmax >= th:
                sc[int(np.argmax(d["direct_sim"]))] += 10.0
            preds.append(sc)
        strategies[f"3. Shield (th>={th:.2f}, +10)"] = preds

    # 4. Proportional Direct Boost: GBDT + alpha * direct_sim
    for alpha in [0.2, 0.5, 1.0, 1.5, 2.0]:
        preds = []
        for d in query_data:
            sc = d["score_gbdt_raw"] + alpha * d["direct_sim"]
            dmax = float(d["direct_sim"].max())
            if dmax >= 0.85: sc[int(np.argmax(d["direct_sim"]))] += 10.0
            preds.append(sc)
        strategies[f"4. GBDT + {alpha:.1f}*direct_sim (+10@0.85)"] = preds

    for name, pr in strategies.items():
        c1 = calc_mrr(pr, "C1")
        c2 = calc_mrr(pr, "C2")
        c3 = calc_mrr(pr, "C3")
        gnps = calc_mrr(pr, "GNPS")
        cv4 = calc_mrr(pr, "Clean-v4")
        all_mrr = calc_mrr(pr, None)
        print(f"{name:<35} | {c1:<10.4f} | {c2:<10.4f} | {c3:<10.4f} | {gnps:<10.4f} | {cv4:<10.4f} | {all_mrr:<10.4f}")

    print("=" * 105)

if __name__ == "__main__":
    main()
