"""Forensic Taxonomy of the 198 Unresolved Hard Errors.

Diagnoses the exact failure modes of the 198 benchmark queries where:
1. V20 Top-1 is WRONG (rank > 1)
2. Spec2Vec fails to fix it (rank > 1)
3. MS2DeepScore fails to fix it (rank > 1)

Categorizes each failure into a rigorous scientific taxonomy:
- Category 1: Candidate Absent (0% Recall in Candidate Pool)
- Category 2: Dense Isomer Crowding - Direct Match Collision (Decoy has higher/equal library cosine)
- Category 3: Dense Isomer Crowding - FPNet Misdirection (Same formula, FPNet preferred decoy)
- Category 4: Dense Isomer Crowding - MetFrag Blind Spot (Same formula, MetFrag could not distinguish)
- Category 5: Isobaric Formula Ambiguity (Different formula within mass tolerance)
- Category 6: Shifted Analog Misdirection (Analog channel strongly favored decoy)
- Category 7: Low Information Spectrum (< 4 peaks or low entropy)
- Category 8: Multichannel Noise / Ambiguity (True and decoy within noise margin across all channels)
"""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from collections import Counter, defaultdict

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
from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from src.models.spec2vec_engine import Spec2VecEncoder
from src.models.ms2deepscore_engine import MS2DeepScoreEncoder
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba,
    explain_score_adduct, get_candidate_6930_fp
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def compute_tanimoto(smi1: str, smi2: str) -> float:
    m1 = Chem.MolFromSmiles(smi1)
    m2 = Chem.MolFromSmiles(smi2)
    if m1 is None or m2 is None:
        return 0.0
    fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def get_formula(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    return rdMolDescriptors.CalcMolFormula(m) if m else ""


def main():
    print("=" * 110)
    print("  DEEP FORENSIC TAXONOMY OF THE 198 UNRESOLVED V20 ERRORS")
    print("  Dissecting Channel Failures, Structural Ambiguities & Root Causes")
    print(f"  Device: {DEVICE}")
    print("=" * 110, flush=True)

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
    s2v = Spec2VecEncoder(ROOT / "artifacts/spec2vec/spec2vec_clean_library.model")
    ms2d = MS2DeepScoreEncoder(ROOT / "artifacts/ms2deepscore/ms2deepscore_clean_library.pt", device=DEVICE)
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )

    # Load Frag Cache
    frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    with open(frag_cache_path, "rb") as f:
        frag_cache = pickle.load(f)
    print(f"Loaded {len(cands_df):,} candidates, {len(df_ref):,} library, and {len(frag_cache):,} frag caches in {time.time()-t0:.1f}s.")

    # 2. Load Clean-v4 Queries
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
        queries.append({
            "query_id": row["query_id"], "cohort": coh, "ik": ik,
            "true_smiles": str(row.get("true_canonical_smiles", "")),
            "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
            "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    print(f"Loaded {len(queries)} Clean-v4 queries.\n")

    # In-memory caches for reference embeddings
    s2v_ref_cache = {}
    ms2d_ref_cache = {}

    # 3. Identify and Dissect the 198 Unresolved Queries
    print("Evaluating queries and isolating the 198 unresolved hard errors...", flush=True)
    unresolved_diagnostics = []

    for q_idx, q in enumerate(queries):
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        m0 = q["m0"]
        target_idx = cand_k2i.get(q["ik"], -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

        # Check Candidate Recall
        if true_pos < 0 or n_cands == 0:
            # Candidate is absent from pool!
            unresolved_diagnostics.append({
                "query_id": q["query_id"],
                "cohort": q["cohort"],
                "ik": q["ik"],
                "true_smiles": q["true_smiles"],
                "m0": m0,
                "n_cands": n_cands,
                "category": "Category 1: Candidate Absent",
                "sub_reason": "Ground truth missing from candidate union within mass window",
                "v20_rank": -1,
                "top1_ik": None,
                "top1_smiles": None,
                "tanimoto_to_top1": 0.0,
                "is_same_formula": False,
                "is_isomer": False,
                "n_peaks": len(q["q_mzs"]),
            })
            continue

        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]
        pool_fps = cand_fps[cands_idx]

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
        s2v_direct_hits = {}
        ms2d_direct_hits = {}

        q_s2v_emb = s2v.embed_spectrum(q["q_mzs"], q["q_ints"], q["p_mz"])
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

                # Spec2Vec
                if r_idx not in s2v_ref_cache:
                    s2v_ref_cache[r_idx] = s2v.embed_spectrum(ref_allmz[a:b], ref_allin[a:b], ref_nms[r_idx])
                sim_s2v = s2v.similarity(q_s2v_emb, s2v_ref_cache[r_idx])
                if sim_s2v > s2v_direct_hits.get(r_ik, 0.0): s2v_direct_hits[r_ik] = sim_s2v

                # MS2DeepScore
                if r_idx not in ms2d_ref_cache:
                    ms2d_ref_cache[r_idx] = ms2d.embed_spectrum(ref_allmz[a:b], ref_allin[a:b])
                sim_ms2d = ms2d.similarity(q_ms2d_emb, ms2d_ref_cache[r_idx])
                if sim_ms2d > ms2d_direct_hits.get(r_ik, 0.0): ms2d_direct_hits[r_ik] = sim_ms2d

        direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
        s2v_direct_sim = np.array([s2v_direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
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

        # Base Physical V20 Score (No Shield)
        s_v20 = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet
        s_s2v = s_v20 + 1.50 * s2v_direct_sim
        s_ms2d = s_v20 + 1.50 * ms2d_direct_sim

        rank_v20 = int(np.sum(s_v20 > s_v20[true_pos])) + 1
        rank_s2v = int(np.sum(s_s2v > s_s2v[true_pos])) + 1
        rank_ms2d = int(np.sum(s_ms2d > s_ms2d[true_pos])) + 1

        # Check if this is an unresolved query:
        # V20 wrong (rank > 1) AND neither Spec2Vec nor MS2DeepScore solved it (both rank > 1)
        if rank_v20 > 1 and rank_s2v > 1 and rank_ms2d > 1:
            # Top-1 Decoy chosen by V20
            top1_pos = int(np.argmax(s_v20))
            top1_ik = pool_iks[top1_pos]
            top1_smi = pool_smis[top1_pos]
            true_smi = pool_smis[true_pos]

            # Structural relationship
            true_formula = get_formula(true_smi)
            top1_formula = get_formula(top1_smi)
            is_same_formula = (true_formula == top1_formula) and len(true_formula) > 0
            tanimoto = compute_tanimoto(true_smi, top1_smi)
            is_isomer = is_same_formula

            # Channel comparisons: Decoy vs True
            delta_direct = float(direct_sim[top1_pos] - direct_sim[true_pos])
            delta_analog = float(analog_sim[top1_pos] - analog_sim[true_pos])
            delta_fpnet = float(z_fpnet[top1_pos] - z_fpnet[true_pos])
            delta_frag = float(z_frag[top1_pos] - z_frag[true_pos])
            delta_mass = float(score_mass[top1_pos] - score_mass[true_pos])

            # Classify into Error Taxonomy
            cat = "Category 8: Multichannel Noise"
            sub = "All channels close; subtle score accumulation favored decoy"

            if len(q["q_mzs"]) < 4:
                cat = "Category 7: Low Information Spectrum"
                sub = f"Spectrum has only {len(q['q_mzs'])} peaks, insufficient fragmentation signal"
            elif not is_same_formula and abs(delta_mass) < 0.05:
                cat = "Category 5: Isobaric Formula Ambiguity"
                sub = f"Different formula ({top1_formula} vs {true_formula}) overlapping within mass tolerance"
            elif is_isomer and delta_direct >= 0.20:
                cat = "Category 2: Dense Isomer Direct Collision"
                sub = f"Isomer decoy had higher library entropy match (dir={direct_sim[top1_pos]:.3f} vs true={direct_sim[true_pos]:.3f})"
            elif is_isomer and delta_fpnet >= 0.80:
                cat = "Category 3: Isomer Crowding - FPNet Misdirection"
                sub = f"Isomer decoy favored by FPNet (z_fp={z_fpnet[top1_pos]:.2f} vs true={z_fpnet[true_pos]:.2f}, tan={tanimoto:.2f})"
            elif is_isomer and delta_frag <= -0.50 and delta_fpnet >= 0.50:
                cat = "Category 4: Isomer MetFrag Conflict"
                sub = f"MetFrag favored true molecule, but FPNet/Analog overruled it"
            elif delta_analog >= 0.25:
                cat = "Category 6: Shifted Analog Misdirection"
                sub = f"Analog search heavily weighted decoy (an={analog_sim[top1_pos]:.3f} vs true={analog_sim[true_pos]:.3f})"
            elif is_isomer and tanimoto >= 0.70:
                cat = "Category 2: Dense Structural Isomer Ambiguity"
                sub = f"Close structural isomer (tan={tanimoto:.2f}) with ambiguous spectral response"

            unresolved_diagnostics.append({
                "query_id": q["query_id"],
                "cohort": q["cohort"],
                "ik": q["ik"],
                "true_smiles": true_smi,
                "top1_ik": top1_ik,
                "top1_smiles": top1_smi,
                "m0": m0,
                "n_cands": n_cands,
                "v20_rank": rank_v20,
                "s2v_rank": rank_s2v,
                "ms2d_rank": rank_ms2d,
                "category": cat,
                "sub_reason": sub,
                "tanimoto_to_top1": tanimoto,
                "is_same_formula": is_same_formula,
                "is_isomer": is_isomer,
                "n_peaks": len(q["q_mzs"]),
                "true_direct": float(direct_sim[true_pos]),
                "top1_direct": float(direct_sim[top1_pos]),
                "delta_direct": delta_direct,
                "true_fpnet_z": float(z_fpnet[true_pos]),
                "top1_fpnet_z": float(z_fpnet[top1_pos]),
                "delta_fpnet": delta_fpnet,
                "true_frag_z": float(z_frag[true_pos]),
                "top1_frag_z": float(z_frag[top1_pos]),
                "delta_frag": delta_frag,
                "true_analog": float(analog_sim[true_pos]),
                "top1_analog": float(analog_sim[top1_pos]),
                "delta_analog": delta_analog,
            })

    print(f"\nExtracted diagnostics for {len(unresolved_diagnostics)} unresolved hard error queries!\n")

    # 4. Aggregate Forensic Taxonomy
    df_diag = pd.DataFrame(unresolved_diagnostics)
    cat_counts = df_diag["category"].value_counts()

    print("=" * 100)
    print("  FORENSIC ERROR TAXONOMY OF THE 198 UNRESOLVED HARD CASES")
    print("=" * 100)
    print(f"{'Error Category':<45} | {'Count':<6} | {'Pct':<7} | {'Mean Cands':<10} | {'Mean Tan to Top-1'}")
    print("-" * 100)

    for cat_name, cnt in cat_counts.items():
        sub_df = df_diag[df_diag["category"] == cat_name]
        pct = cnt / len(df_diag) * 100.0
        avg_cands = sub_df["n_cands"].mean()
        avg_tan = sub_df["tanimoto_to_top1"].mean()
        print(f"{cat_name:<45} | {cnt:<6d} | {pct:<6.1f}% | {avg_cands:<10.1f} | {avg_tan:.3f}")

    print("=" * 100 + "\n")

    # Cohort breakdown
    print("=" * 60)
    print("  COHORT DISTRIBUTION OF THE 198 UNRESOLVED CASES")
    print("=" * 60)
    coh_counts = df_diag["cohort"].value_counts()
    for coh, cnt in coh_counts.items():
        print(f"  - {coh}: {cnt:3d} queries ({cnt/len(df_diag)*100:.1f}%)")
    print("=" * 60 + "\n")

    # Isomer rate
    isomer_count = int(df_diag["is_isomer"].sum())
    print(f"Total Decoys that are Exact Formula Isomers: {isomer_count}/{len(df_diag)} ({isomer_count/len(df_diag)*100:.1f}%)")
    mean_tan = float(df_diag["tanimoto_to_top1"].mean())
    print(f"Mean Tanimoto Similarity between True Molecule & Chosen Decoy: {mean_tan:.3f}\n")

    # 5. Save detailed diagnostic JSON and Parquet
    out_json = ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.json"
    with open(out_json, "w") as f:
        json.dump({
            "total_unresolved": len(df_diag),
            "taxonomy_counts": {k: int(v) for k, v in cat_counts.items()},
            "cohort_counts": {k: int(v) for k, v in coh_counts.items()},
            "isomer_count": isomer_count,
            "mean_tanimoto_to_decoy": mean_tan,
            "sample_errors": df_diag.head(20).to_dict(orient="records"),
        }, f, indent=2)

    df_diag.to_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")
    print(f"Saved detailed diagnostics to {out_json} and Parquet!")


if __name__ == "__main__":
    main()
