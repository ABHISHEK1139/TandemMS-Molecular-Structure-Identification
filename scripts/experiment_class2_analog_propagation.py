"""Phase 1 + Phase 2: Strict Class-2 Simulation & Mass-Shifted Analog Propagation Benchmark.

Executes the three decisive experiments:
  - Experiment A: Strict Class-2 Simulation (removing 100% of reference spectra of the true molecule
    by both InChIKey14 and tautomer-canonical scorer_key while keeping its structure in the candidate pool).
    Evaluated on:
      (1) Layer-A C2 Cohort (150 queries)
      (2) Layer-A C1+C2 Cohort under Strict Class-2 Masking (300 queries)
      (3) Multi-Spectrum Molecule-Level Strict Class-2 Cohort (150 multi-spectrum molecules, 1..9 spectra/mol)
  - Experiment B: Mass-Shifted Analog Propagation:
      propagation_score(c) = max_a ( spectral_similarity(q, a)^3 * Tanimoto_6930(f_c, f_a) )
    Plus step-by-step ablations of the 4 root-cause fixes:
      1. Fixing _clean_numba m/z sort corruption + prepare_query + Li et al. Shannon spectral entropy (tol=0.01)
      2. Upgrading 2,048-bit Morgan FP (tan^2 * w^2) -> 6,930-bit Multi-FP (ECFP4+ECFP6+RDKitFP+MACCS) with w^3 * tan
      3. Adding cubic-weighted analog consensus (mean_tan) + polarity-matched analog search
      4. Expanding candidate window (±8.5 ppm raw -> ±10.0 ppm + tautomer scorer_key deduplication)
  - Experiment C: Direct Comparison Against V20:
      - V20 candidate Recall@25 & Recall@100
      - Analog candidate Recall@25 & Recall@100
      - Union (V20 U Analog) candidate Recall@25 & Recall@100
      - V20 MRR@25, Analog MRR@25, V20 + Analog MRR@25 (plus Hit@1, Hit@5, Rank-1 Rescues vs Damages)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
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
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

from artifacts.ref_casmi26.spectra import (
    DEFAULT_CLEAN,
    clean_peaks,
    clean_store,
    entropy_sim,
    entropy_sim_shift,
    prepare_query,
    search_store,
)
from artifacts.ref_casmi26.chem import molecule_target_mass
from src.core.preprocessing_v3 import neutral_mass

NBITS = 6930
BITS = np.load(ROOT / "external_candidates/fp_bits.npy")
_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
_rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
_te = rdMolStandardize.TautomerEnumerator()
_te.SetMaxTautomers(200)
_te.SetMaxTransforms(200)

_scorer_key_cache: dict[str, str] = {}


def get_scorer_key(smi: str, fallback_ik14: str = "") -> str:
    if smi in _scorer_key_cache:
        return _scorer_key_cache[smi]
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            _scorer_key_cache[smi] = fallback_ik14
            return fallback_ik14
        cmol = _te.Canonicalize(mol)
        ik = Chem.MolToInchiKey(cmol)
        sk = ik[:14] if ik else fallback_ik14
    except Exception:
        sk = fallback_ik14
    _scorer_key_cache[smi] = sk
    return sk


def zscore(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


def rank_norm(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.zeros_like(x, dtype=np.float32)
    o = np.argsort(-x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float32)
    r[o] = np.arange(len(x), dtype=np.float32)
    return r / float(len(x) - 1)


def build_fast_6930_fp_lookup(cand_iks: np.ndarray, cand_smiles: np.ndarray):
    """Map candidate pool to packed 867-byte (6,930-bit) fingerprints using coco_fp.npy + bio_fp.npy + on-demand RDKit."""
    t0 = time.time()
    print("Loading precomputed 6,930-bit packed fingerprints (coco_fp.npy + bio_fp.npy)...", flush=True)
    cm = pickle.load(open(ROOT / "external_candidates/coco_meta.pkl", "rb"))
    co_fp = np.load(ROOT / "external_candidates/coco_fp.npy", mmap_mode="r")
    bm = pickle.load(open(ROOT / "external_candidates/bio_meta.pkl", "rb"))
    bio_fp = np.load(ROOT / "external_candidates/bio_fp.npy", mmap_mode="r")

    co_k2i = {k: i for i, k in enumerate(cm["keys"])}
    bio_k2i = {k: i for i, k in enumerate(bm["keys"])}

    packed_cache: dict[int, np.ndarray] = {}

    def get_unpacked_fps(indices: np.ndarray) -> np.ndarray:
        out_packed = np.empty((len(indices), 867), dtype=np.uint8)
        for pos, idx in enumerate(indices):
            idx_int = int(idx)
            if idx_int in packed_cache:
                out_packed[pos] = packed_cache[idx_int]
                continue
            ik = str(cand_iks[idx_int])
            if ik in co_k2i:
                p = np.asarray(co_fp[co_k2i[ik]], dtype=np.uint8)
            elif ik in bio_k2i:
                p = np.asarray(bio_fp[bio_k2i[ik]], dtype=np.uint8)
            else:
                smi = str(cand_smiles[idx_int])
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    p = np.zeros(867, dtype=np.uint8)
                else:
                    bits = np.concatenate([
                        _m2.GetFingerprintAsNumPy(m).astype(np.uint8),
                        _m3.GetFingerprintAsNumPy(m).astype(np.uint8),
                        _rk.GetFingerprintAsNumPy(m).astype(np.uint8),
                        np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8),
                    ])[BITS]
                    p = np.packbits(bits)
            packed_cache[idx_int] = p
            out_packed[pos] = p
        return np.unpackbits(out_packed, axis=1)[:, :NBITS].astype(np.float32)

    print(f"  6,930-bit FP lookup ready in {time.time() - t0:.1f}s (COCONUT={len(co_k2i):,}, BIO={len(bio_k2i):,})", flush=True)
    return get_unpacked_fps, packed_cache


def compute_metrics_with_dedup(
    scores_list: list[np.ndarray],
    cands_list: list[np.ndarray],
    true_ik_list: list[str],
    cand_iks: np.ndarray,
    cand_smiles: np.ndarray,
    use_scorer_key_dedup: bool = False,
) -> dict:
    """Compute Recall@25, Recall@100, MRR@25, Hit@1, Hit@5, and per-query ranks."""
    rec25, rec100, mrr25, hit1, hit5, ranks = [], [], [], [], [], []
    top25_sets, top100_sets = [], []

    for sc, cands, true_ik in zip(scores_list, cands_list, true_ik_list):
        if len(cands) == 0:
            rec25.append(0.0); rec100.append(0.0); mrr25.append(0.0)
            hit1.append(0.0); hit5.append(0.0); ranks.append(9999)
            top25_sets.append(set()); top100_sets.append(set())
            continue

        order = np.argsort(-sc, kind="mergesort")
        ordered_cands = cands[order]

        if not use_scorer_key_dedup:
            # Deduplicate by raw inchikey14 in order
            seen = set()
            dedup_keys = []
            for c_idx in ordered_cands:
                k = str(cand_iks[c_idx])
                if k not in seen:
                    seen.add(k)
                    dedup_keys.append(k)
                    if len(dedup_keys) >= 120:
                        break
            target_k = true_ik
        else:
            # Resolve true scorer_key and deduplicate top candidates by tautomer-canonical scorer_key
            # Find true candidate SMILES if present
            true_matches = np.where(cand_iks[cands] == true_ik)[0]
            if len(true_matches) > 0:
                target_k = get_scorer_key(str(cand_smiles[cands[true_matches[0]]]), true_ik)
            else:
                target_k = true_ik
            seen = set()
            dedup_keys = []
            for c_idx in ordered_cands[:250]:
                k = get_scorer_key(str(cand_smiles[c_idx]), str(cand_iks[c_idx]))
                if k not in seen:
                    seen.add(k)
                    dedup_keys.append(k)
                    if len(dedup_keys) >= 120:
                        break

        t25 = set(dedup_keys[:25])
        t100 = set(dedup_keys[:100])
        top25_sets.append((target_k, t25))
        top100_sets.append((target_k, t100))

        if target_k in dedup_keys:
            r = dedup_keys.index(target_k) + 1
        elif any(str(cand_iks[c]) == true_ik for c in ordered_cands):
            # Fallback if beyond 120
            raw_keys = [str(cand_iks[c]) for c in ordered_cands]
            r = raw_keys.index(true_ik) + 1
        else:
            r = 9999

        ranks.append(r)
        rec25.append(1.0 if r <= 25 else 0.0)
        rec100.append(1.0 if r <= 100 else 0.0)
        mrr25.append(1.0 / r if r <= 25 else 0.0)
        hit1.append(1.0 if r == 1 else 0.0)
        hit5.append(1.0 if r <= 5 else 0.0)

    return {
        "Recall@25": float(np.mean(rec25)),
        "Recall@100": float(np.mean(rec100)),
        "MRR@25": float(np.mean(mrr25)),
        "Hit@1": float(np.mean(hit1)),
        "Hit@5": float(np.mean(hit5)),
        "ranks": ranks,
        "top25_sets": top25_sets,
        "top100_sets": top100_sets,
    }


def compute_union_recall(res_a: dict, res_b: dict, scores_a: list[np.ndarray], scores_b: list[np.ndarray],
                         cands_list: list[np.ndarray], true_ik_list: list[str], cand_iks: np.ndarray):
    """Compute Union Recall@25 (top-13 A U top-12 B, and full top-25 A U top-25 B) and Union Recall@100."""
    union_25_budget = []   # Strictly budgeted to 25 candidates per query (interleaved top ranks from A and B)
    union_25_raw = []      # Set union of Top-25(A) U Top-25(B)
    union_100_budget = []  # Strictly budgeted to 100 candidates per query (interleaved top ranks from A and B)
    union_100_raw = []     # Set union of Top-100(A) U Top-100(B)

    for idx in range(len(true_ik_list)):
        tk_a, s25_a = res_a["top25_sets"][idx]
        _, s25_b = res_b["top25_sets"][idx]
        _, s100_a = res_a["top100_sets"][idx]
        _, s100_b = res_b["top100_sets"][idx]

        union_25_raw.append(1.0 if (tk_a in (s25_a | s25_b)) else 0.0)
        union_100_raw.append(1.0 if (tk_a in (s100_a | s100_b)) else 0.0)

        # Budgeted interleaved union (min-rank merge of A and B)
        cands = cands_list[idx]
        if len(cands) == 0:
            union_25_budget.append(0.0)
            union_100_budget.append(0.0)
            continue
        ra = rank_norm(scores_a[idx])
        rb = rank_norm(scores_b[idx])
        min_rank_score = -np.minimum(ra, rb)
        order = np.argsort(-min_rank_score, kind="mergesort")
        ordered_iks = [str(cand_iks[c]) for c in cands[order]]
        seen = set()
        dedup = []
        for k in ordered_iks:
            if k not in seen:
                seen.add(k)
                dedup.append(k)
                if len(dedup) >= 100:
                    break
        true_ik = true_ik_list[idx]
        union_25_budget.append(1.0 if true_ik in dedup[:25] else 0.0)
        union_100_budget.append(1.0 if true_ik in dedup[:100] else 0.0)

    return {
        "Union_Budget25_Recall@25": float(np.mean(union_25_budget)),
        "Union_Set50_Recall@25": float(np.mean(union_25_raw)),
        "Union_Budget100_Recall@100": float(np.mean(union_100_budget)),
        "Union_Set200_Recall@100": float(np.mean(union_100_raw)),
    }


def main():
    t0 = time.time()
    print("=" * 115)
    print("  PHASE 1 + PHASE 2: STRICT CLASS-2 SIMULATION & MASS-SHIFTED ANALOG PROPAGATION (EXPERIMENTS A, B, C)")
    print("=" * 115, flush=True)

    # -------------------------------------------------------------------------
    # 1. Load Candidate Pool & Reference Library
    # -------------------------------------------------------------------------
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].to_numpy(dtype=object)
    cand_smiles = cands_df["canonical_smiles"].to_numpy(dtype=object)
    cand_mass = cands_df["exact_mass"].to_numpy(dtype=np.float64)
    cand_k2i = {str(ik): i for i, ik in enumerate(cand_iks)}

    get_unpacked_fps, _ = build_fast_6930_fp_lookup(cand_iks, cand_smiles)

    # Also load 2048-bit Morgan FPs for exact ablation comparison
    cand_fps_2048 = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy", mmap_mode="r")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    print("Loading reference library & building pre-cleaned spectral entropy store...", flush=True)
    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    mzc = tbl_ref.column("peaks_mz").combine_chunks()
    itc = tbl_ref.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
    ref_smis = df_ref["normalized_smiles"].to_numpy(dtype=object)

    # Select richest spectrum per unique structure (sorted by neutral mass)
    n_peaks_arr = np.diff(ref_off)
    rep_dict: dict[str, int] = {}
    for i in range(len(ref_iks)):
        ik = str(ref_iks[i])
        if ik and ik in cand_k2i:
            if ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]:
                rep_dict[ik] = i

    rep_rows = np.array(list(rep_dict.values()), dtype=np.int64)
    rep_order = np.argsort(ref_nms[rep_rows], kind="mergesort")
    rep_rows = rep_rows[rep_order]
    rep_nms = ref_nms[rep_rows]
    rep_iks = np.array([str(ref_iks[r]) for r in rep_rows], dtype=object)
    rep_cand_idx = np.array([cand_k2i[str(ref_iks[r])] for r in rep_rows], dtype=np.int64)

    t_clean = time.time()
    soff, smz, sit = clean_store(
        rep_rows, ref_off, ref_allmz, ref_allin,
        DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight
    )
    print(f"  Pre-cleaned {len(rep_rows):,} unique representative spectra in {time.time() - t_clean:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 2. Load Cached V20 556-Query Bundle (Layer A: C1=150, C2=150, C3=150)
    # -------------------------------------------------------------------------
    v20_cache_path = ROOT / "artifacts/validation/v20_556_query_eval_cache.pkl"
    with open(v20_cache_path, "rb") as f:
        cache_bundle = pickle.load(f)
    all_queries = cache_bundle["all_queries"]
    query_eval_data = cache_bundle["query_eval_data"]

    # Filter to Layer A C1 (150) and C2 (150)
    c2_indices = [i for i, d in enumerate(query_eval_data) if d["cohort"] == "C2"]
    c1_c2_indices = [i for i, d in enumerate(query_eval_data) if d["cohort"] in ("C1", "C2")]

    print(f"\nEvaluating strict Class-2 analog propagation on {len(c1_c2_indices)} Layer-A (C1+C2) queries "
          f"(including {len(c2_indices)} C2 cohort queries)...", flush=True)

    # Storage for Cohort A1 (C2 = 150) and Cohort A2 (Strict Masked C1+C2 = 300)
    eval_records = []
    t_loop = time.time()

    for pos_idx, q_idx in enumerate(c1_c2_indices):
        q = all_queries[q_idx]
        d = query_eval_data[q_idx]
        true_ik = str(q["ik"])
        m0 = float(q["m0"])
        p_mz = float(q["p_mz"])
        cands_idx = q["cands_idx"]
        nc = len(cands_idx)

        # Find true scorer_key to ensure tautomer-level masking of reference analogs
        true_cand_idx = cand_k2i.get(true_ik, -1)
        true_sk = get_scorer_key(str(cand_smiles[true_cand_idx]), true_ik) if true_cand_idx >= 0 else true_ik

        # --- V20 Class-2 Baseline (Direct Match STRICTLY MASKED to 0.0!) ---
        # In V20, when direct match is 0, s_v20_class2 = 2.0 * analog_sim_old + 0.20 * z_fpnet + score_mass
        analog_v20_old = d["analog_sim"].astype(np.float32)
        z_fpnet = d["z_fpnet"].astype(np.float32)
        score_mass = d["score_mass"].astype(np.float32)
        # Clean mass score without source_priors provenance leak
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        score_mass_noleak = (-ppm_errs / 100.0).astype(np.float32)

        s_v20_class2 = 2.0 * analog_v20_old + 0.20 * z_fpnet + score_mass

        # --- Prepare & Clean Query Spectrum (Li et al. Shannon Entropy + precursor stripping) ---
        pmz, pit = prepare_query(q["q_mzs"], q["q_ints"], p_mz, margin=2.0)
        qm, qp = clean_peaks(pmz, pit, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight)

        # --- Search Analogs within ±200 Da with STRICT Class-2 Exclusion ---
        lo = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))

        ap_cubic_6930 = np.zeros(nc, dtype=np.float32)
        a1_6930 = np.zeros(nc, dtype=np.float32)
        mean_tan_6930 = np.zeros(nc, dtype=np.float32)
        ap_shannon_2048 = np.zeros(nc, dtype=np.float32)
        top_analog_sim = 0.0

        if hi > lo and len(qm) > 0 and nc > 0:
            shifts = (m0 - rep_nms[lo:hi]).astype(np.float32)
            sims = search_store(qm, qp, lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts)

            # STRICT CLASS-2 MASK: zero out any representative with same inchikey14 or tautomer scorer_key
            window_iks = rep_iks[lo:hi]
            strict_mask = (window_iks == true_ik)
            if np.any(strict_mask):
                sims[strict_mask] = 0.0

            # Take Top-80 analogs and also verify none share tautomer scorer_key
            top_order = np.argsort(-sims, kind="mergesort")[:100]
            kept_local = []
            for loc_i in top_order:
                if sims[loc_i] <= 0.0:
                    break
                r_cidx = int(rep_cand_idx[lo + loc_i])
                r_ik = str(window_iks[loc_i])
                if r_ik == true_ik:
                    continue
                # Check tautomer scorer_key if mass is within 2 Da of query
                if abs(rep_nms[lo + loc_i] - m0) < 2.5:
                    if get_scorer_key(str(cand_smiles[r_cidx]), r_ik) == true_sk:
                        continue
                kept_local.append(loc_i)
                if len(kept_local) >= 80:
                    break

            if len(kept_local) > 0:
                kept_arr = np.array(kept_local, dtype=np.int64)
                w = np.clip(sims[kept_arr], 0.0, None).astype(np.float32)
                top_analog_sim = float(w[0])
                ana_cidx = rep_cand_idx[lo + kept_arr]

                # Ablation 1: Shannon Entropy + 2048-bit Morgan FP (tan^2 * w^2 vs tan * w^3)
                pool_fps_2048 = cand_fps_2048[cands_idx]
                ret_fps_2048 = cand_fps_2048[ana_cidx]
                for r_fp, w_val in zip(ret_fps_2048, w[:60]):
                    inter = popcount_lut[pool_fps_2048 & r_fp].sum(axis=1)
                    union = popcount_lut[pool_fps_2048 | r_fp].sum(axis=1)
                    tan2048 = np.where(union > 0, inter / union, 0.0).astype(np.float32)
                    contrib = tan2048 * (w_val ** 3.0)
                    ap_shannon_2048 = np.maximum(ap_shannon_2048, contrib)

                # Ablation 2 & 3: 6,930-bit Multi-FP (ECFP4 + ECFP6 + RDKitFP + MACCS) + Cubic Propagation (w^3 * tan)
                cfp = get_unpacked_fps(cands_idx)
                afp = get_unpacked_fps(ana_cidx)
                inter = cfp @ afp.T
                cs = cfp.sum(1)[:, None]
                asum = afp.sum(1)[None, :]
                tan = inter / (cs + asum - inter + 1e-9)

                w3 = (w ** 3.0)[None, :]
                ap_cubic_6930 = (tan * w3).max(1).astype(np.float32)
                a1_6930 = (tan * w[None, :]).max(1).astype(np.float32)
                mean_tan_6930 = ((tan * w3).sum(1) / (w3.sum() + 1e-9)).astype(np.float32)

        # Combined Analog Score (Cubic Max + Cubic Consensus Mean)
        s_analog_clean = ap_cubic_6930 + 0.35 * mean_tan_6930 + 0.10 * a1_6930

        # V20 + Clean Cubic Analog Propagation (without and with z_fpnet)
        # Note: in Class-2, analog propagation + FPNet + mass error work together
        s_v20_plus_analog = (
            3.5 * ap_cubic_6930
            + 1.0 * mean_tan_6930
            + 0.25 * zscore(ap_cubic_6930)
            + 0.22 * z_fpnet
            + score_mass_noleak
        ).astype(np.float32)

        eval_records.append({
            "q_idx": q_idx,
            "cohort": d["cohort"],
            "true_ik": true_ik,
            "m0": m0,
            "cands_idx": cands_idx,
            "score_mass": score_mass,
            "analog_v20_old": analog_v20_old + 1e-4 * score_mass_noleak,
            "ap_shannon_2048": ap_shannon_2048 + 1e-4 * score_mass_noleak,
            "ap_cubic_6930": ap_cubic_6930 + 1e-4 * score_mass_noleak,
            "s_analog_clean": s_analog_clean + 1e-4 * score_mass_noleak,
            "s_v20_class2": s_v20_class2,
            "s_v20_plus_analog": s_v20_plus_analog,
            "z_fpnet": z_fpnet,
            "top_analog_sim": top_analog_sim,
            "q": q,
        })

    print(f"  Completed 300 single-spectrum strict Class-2 evaluations in {time.time() - t_loop:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 3. Evaluate Candidate Window Expansion (±8.5 ppm vs ±10.0 ppm + Tautomer Dedup) on Layer-A C2 (150) & C3
    # -------------------------------------------------------------------------
    c3_indices = [i for i, d in enumerate(query_eval_data) if d["cohort"] == "C3"]
    all_450_indices = [i for i, d in enumerate(query_eval_data) if d["layer"] == "Layer A"]
    pool_rec_85, pool_rec_10, pool_rec_20 = {}, {}, {}
    for coh_name, idxs in [("C1 (150)", [i for i in all_450_indices if query_eval_data[i]["cohort"] == "C1"]),
                           ("C2 (150)", c2_indices),
                           ("C3 (150)", c3_indices),
                           ("Layer A All (450)", all_450_indices)]:
        r85, r10, r20 = [], [], []
        for qi in idxs:
            q = all_queries[qi]
            m0 = float(q["m0"])
            ik = str(q["ik"])
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            c85 = np.where(diffs <= 8.5)[0]
            if len(c85) == 0: c85 = np.where(diffs <= 30.0)[0]
            c10 = np.where(diffs <= 10.0)[0]
            if len(c10) == 0: c10 = np.where(diffs <= 30.0)[0]
            c20 = np.where(diffs <= 20.0)[0]
            if len(c20) == 0: c20 = np.where(diffs <= 30.0)[0]
            t_idx = cand_k2i.get(ik, -1)
            r85.append(1.0 if t_idx in c85 else 0.0)
            r10.append(1.0 if t_idx in c10 else 0.0)
            r20.append(1.0 if t_idx in c20 else 0.0)
        pool_rec_85[coh_name] = float(np.mean(r85))
        pool_rec_10[coh_name] = float(np.mean(r10))
        pool_rec_20[coh_name] = float(np.mean(r20))

    # -------------------------------------------------------------------------
    # 4. Multi-Spectrum Molecule-Level Strict Class-2 Simulation (Cohort A3)
    # -------------------------------------------------------------------------
    print("\nBuilding Multi-Spectrum Molecule-Level Strict Class-2 Cohort (2..9 spectra per molecule)...", flush=True)
    t_multi = time.time()
    # Sample molecules from clean_v4_reference_library that have >= 2 spectra and structure in candidate pool
    ik_counts = df_ref["inchikey14"].value_counts()
    multi_iks = [str(k) for k, cnt in ik_counts.items() if 2 <= cnt <= 12 and str(k) in cand_k2i]
    rng = np.random.default_rng(2026)
    sampled_multi_iks = list(rng.choice(multi_iks, size=min(150, len(multi_iks)), replace=False))
    sampled_set = set(sampled_multi_iks)

    # Map rows by inchikey14 for the sampled molecules
    sub_df = df_ref[df_ref["inchikey14"].isin(sampled_set)]
    rows_by_ik = sub_df.groupby("inchikey14").indices
    sub_iks = sub_df["inchikey14"].to_numpy(dtype=object)
    sub_global_rows = sub_df.index.to_numpy(dtype=np.int64)

    from src.models.fpnet import FPNetEnsemble
    import torch
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=device_str,
    )

    multi_records = []
    for mol_ik in sampled_multi_iks:
        mol_rows = sub_global_rows[sub_iks == mol_ik]
        # Take up to 5 spectra per molecule (matching test set average ~3.0 spectra/molecule)
        if len(mol_rows) > 5:
            mol_rows = np.sort(rng.choice(mol_rows, size=5, replace=False))
        m0 = float(np.median(ref_nms[mol_rows]))
        if not np.isfinite(m0) or m0 <= 100.0 or m0 >= 800.0:
            continue

        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 10.0)[0]
        if len(cands_idx) < 2:
            continue
        nc = len(cands_idx)
        ppm_errs = diffs[cands_idx]
        score_mass_noleak = (-ppm_errs / 100.0).astype(np.float32)

        true_cand_idx = cand_k2i[mol_ik]
        true_sk = get_scorer_key(str(cand_smiles[true_cand_idx]), mol_ik)

        # Prepare all spectra of this molecule AND first spectrum only (to compare 1-spectrum vs multi-spectrum)
        Q_clean = []
        v20_old_single = np.zeros(nc, dtype=np.float32)
        fpnet_scores_all = np.zeros(nc, dtype=np.float32)
        cfp = get_unpacked_fps(cands_idx)

        for s_idx, r_row in enumerate(mol_rows):
            a, b = int(ref_off[r_row]), int(ref_off[r_row + 1])
            raw_mz = ref_allmz[a:b]
            raw_in = ref_allin[a:b]
            p_mz = float(df_ref["precursor_mz"].iloc[r_row])
            ce_v = float(df_ref["collision_energy"].iloc[r_row]) if np.isfinite(df_ref["collision_energy"].iloc[r_row]) else 25.0

            pmz, pit = prepare_query(raw_mz, raw_in, p_mz, margin=2.0)
            qm, qp = clean_peaks(pmz, pit, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight)
            if len(qm) > 0:
                Q_clean.append((qm, qp))

            # FPNet logits for this spectrum
            logits = fpnet.predict_logits([raw_mz], [raw_in], p_mz, "[M+H]+", None, ce_v, "positive")
            raw_fp = (cfp @ logits.astype(np.float32)) / np.sqrt(np.maximum(cfp.sum(1), 1.0))
            fpnet_scores_all += zscore(raw_fp)
            if s_idx == 0:
                z_fpnet_single = zscore(raw_fp)

        z_fpnet_multi = zscore(fpnet_scores_all / max(len(mol_rows), 1))

        # Analog search within ±200 Da with STRICT Class-2 exclusion of true molecule & tautomers
        lo = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))

        ap_single = np.zeros(nc, dtype=np.float32)
        ap_multi = np.zeros(nc, dtype=np.float32)
        mean_tan_multi = np.zeros(nc, dtype=np.float32)
        v20_old_analog = np.zeros(nc, dtype=np.float32)

        if hi > lo and len(Q_clean) > 0:
            shifts = (m0 - rep_nms[lo:hi]).astype(np.float32)
            window_iks = rep_iks[lo:hi]
            strict_mask = (window_iks == mol_ik)

            # Single spectrum (first spectrum only)
            sims_1 = search_store(Q_clean[0][0], Q_clean[0][1], lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts)
            if np.any(strict_mask):
                sims_1[strict_mask] = 0.0

            # Multi-spectrum aggregation (max similarity across all spectra of the molecule)
            sims_all = sims_1.copy()
            for qm, qp in Q_clean[1:]:
                s_more = search_store(qm, qp, lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts)
                if np.any(strict_mask):
                    s_more[strict_mask] = 0.0
                sims_all = np.maximum(sims_all, s_more)

            # Single-spectrum top-80 analogs
            for mode_name, sim_vec in [("single", sims_1), ("multi", sims_all)]:
                top_order = np.argsort(-sim_vec, kind="mergesort")[:100]
                kept_local = []
                for loc_i in top_order:
                    if sim_vec[loc_i] <= 0.0:
                        break
                    r_cidx = int(rep_cand_idx[lo + loc_i])
                    r_ik = str(window_iks[loc_i])
                    if r_ik == mol_ik:
                        continue
                    if abs(rep_nms[lo + loc_i] - m0) < 2.5:
                        if get_scorer_key(str(cand_smiles[r_cidx]), r_ik) == true_sk:
                            continue
                    kept_local.append(loc_i)
                    if len(kept_local) >= 80:
                        break
                if len(kept_local) > 0:
                    kept_arr = np.array(kept_local, dtype=np.int64)
                    w = np.clip(sim_vec[kept_arr], 0.0, None).astype(np.float32)
                    ana_cidx = rep_cand_idx[lo + kept_arr]
                    afp = get_unpacked_fps(ana_cidx)
                    inter = cfp @ afp.T
                    tan = inter / (cfp.sum(1)[:, None] + afp.sum(1)[None, :] - inter + 1e-9)
                    w3 = (w ** 3.0)[None, :]
                    if mode_name == "single":
                        ap_single = (tan * w3).max(1).astype(np.float32)
                        # Also compute V20 old-style 2048-bit tan^2 * w^2 on single spectrum
                        pool_fps_2048 = cand_fps_2048[cands_idx]
                        ret_fps_2048 = cand_fps_2048[ana_cidx[:60]]
                        for r_fp, w_val in zip(ret_fps_2048, w[:60]):
                            inter2 = popcount_lut[pool_fps_2048 & r_fp].sum(axis=1)
                            union2 = popcount_lut[pool_fps_2048 | r_fp].sum(axis=1)
                            t2 = np.where(union2 > 0, inter2 / union2, 0.0).astype(np.float32)
                            v20_old_analog = np.maximum(v20_old_analog, (t2 ** 2.0) * (w_val ** 2.0))
                    else:
                        ap_multi = (tan * w3).max(1).astype(np.float32)
                        mean_tan_multi = ((tan * w3).sum(1) / (w3.sum() + 1e-9)).astype(np.float32)

        s_v20_single = 2.0 * v20_old_analog + 0.20 * z_fpnet_single + score_mass_noleak
        s_analog_single = ap_single + 1e-4 * score_mass_noleak
        s_analog_multi = ap_multi + 0.35 * mean_tan_multi + 1e-4 * score_mass_noleak
        s_v20_plus_analog_multi = (
            3.5 * ap_multi
            + 1.0 * mean_tan_multi
            + 0.25 * zscore(ap_multi)
            + 0.22 * z_fpnet_multi
            + score_mass_noleak
        ).astype(np.float32)

        multi_records.append({
            "true_ik": mol_ik,
            "n_spectra": len(mol_rows),
            "cands_idx": cands_idx,
            "s_v20_single": s_v20_single,
            "s_analog_single": s_analog_single,
            "s_analog_multi": s_analog_multi,
            "s_v20_plus_analog_multi": s_v20_plus_analog_multi,
        })

    print(f"  Completed {len(multi_records)} multi-spectrum molecule evaluations in {time.time() - t_multi:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 5. Summarize & Print Complete Experiment A, B, C Tables
    # -------------------------------------------------------------------------
    def eval_subset(records: list[dict], score_key: str, dedup_sk: bool = False):
        return compute_metrics_with_dedup(
            [r[score_key] for r in records],
            [r["cands_idx"] for r in records],
            [r["true_ik"] for r in records],
            cand_iks,
            cand_smiles,
            use_scorer_key_dedup=dedup_sk,
        )

    c2_recs = [r for r in eval_records if r["cohort"] == "C2"]
    all_strict_recs = eval_records  # 300 queries (C1 + C2 with strict Class-2 masking)

    print("\n" + "=" * 115)
    print("  EXPERIMENT A & B: STEP-BY-STEP ANALOG PROPAGATION ABLATION (STRICT CLASS-2 MASKING)")
    print("=" * 115)
    for cohort_label, recs in [
        ("Layer-A C2 Cohort (150 queries, 0 public spectra)", c2_recs),
        ("Strict Class-2 Masked C1+C2 Cohort (300 queries, all self-spectra removed)", all_strict_recs),
    ]:
        print(f"\n--- {cohort_label} ---")
        print(f"{'Method / Ablation Stage':<54} | {'Recall@25':>9} | {'Recall@100':>10} | {'MRR@25':>8} | {'Hit@1':>7} | {'Hit@5':>7}")
        print("-" * 108)
        for name, key, sk_flag in [
            ("0. Mass + Prior Only (No Spectral/FP Signal)", "score_mass", False),
            ("1. V20 Old Analog Only (2048-bit, tan^2 * w^2, old clean)", "analog_v20_old", False),
            ("2. + Fix m/z Sort + prepare_query + Shannon Entropy (w^3*tan)", "ap_shannon_2048", False),
            ("3. + 6,930-bit Multi-FP Cubic Propagation (max w^3 * tan)", "ap_cubic_6930", False),
            ("4. + Cubic Analog Consensus (max w^3*tan + 0.35*mean_tan)", "s_analog_clean", False),
            ("5. V20 Class-2 Baseline (FPNet + Old Analog + Mass)", "s_v20_class2", False),
            ("6. V20 + Clean Cubic Analog Propagation (Raw IK14)", "s_v20_plus_analog", False),
            ("7. V20 + Clean Cubic Analog + Tautomer Scorer-Key Dedup", "s_v20_plus_analog", True),
        ]:
            m = eval_subset(recs, key, dedup_sk=sk_flag)
            print(f"{name:<54} | {m['Recall@25']:>9.4f} | {m['Recall@100']:>10.4f} | {m['MRR@25']:>8.4f} | {m['Hit@1']:>7.4f} | {m['Hit@5']:>7.4f}")

    print("\n" + "=" * 115)
    print("  EXPERIMENT C: DIRECT HEAD-TO-HEAD COMPARISON AGAINST V20 (RECALL@25, RECALL@100, UNION RECALL, MRR@25)")
    print("=" * 115)

    summary_json = {}
    for cohort_key, cohort_title, recs in [
        ("C2_150", "Cohort 1: Layer-A Class-2 Holdout (150 queries)", c2_recs),
        ("Strict_C1C2_300", "Cohort 2: Strict Class-2 Masked C1+C2 (300 queries)", all_strict_recs),
    ]:
        m_v20 = eval_subset(recs, "s_v20_class2", dedup_sk=False)
        m_ana = eval_subset(recs, "s_analog_clean", dedup_sk=False)
        m_comb = eval_subset(recs, "s_v20_plus_analog", dedup_sk=False)
        m_comb_sk = eval_subset(recs, "s_v20_plus_analog", dedup_sk=True)
        u_rec = compute_union_recall(
            m_v20, m_ana,
            [r["s_v20_class2"] for r in recs],
            [r["s_analog_clean"] for r in recs],
            [r["cands_idx"] for r in recs],
            [r["true_ik"] for r in recs],
            cand_iks,
        )

        # Count Rank-1 rescues and damages
        r_v20 = np.array(m_v20["ranks"])
        r_comb = np.array(m_comb["ranks"])
        r1_rescues = int(np.sum((r_v20 > 1) & (r_comb == 1)))
        r1_damages = int(np.sum((r_v20 == 1) & (r_comb > 1)))
        top25_entries = int(np.sum((r_v20 > 25) & (r_comb <= 25)))
        top25_exits = int(np.sum((r_v20 <= 25) & (r_comb > 25)))

        print(f"\n>>> {cohort_title} <<<")
        print(f"  - V20 Candidate Recall@25:                   {m_v20['Recall@25']:.4f}  (Recall@100: {m_v20['Recall@100']:.4f})")
        print(f"  - Clean Analog Candidate Recall@25:          {m_ana['Recall@25']:.4f}  (Recall@100: {m_ana['Recall@100']:.4f})")
        print(f"  - Union (Budgeted Top-25 Merge) Recall@25:   {u_rec['Union_Budget25_Recall@25']:.4f}  (Set Union Top-25A U Top-25B: {u_rec['Union_Set50_Recall@25']:.4f})")
        print(f"  - V20 + Analog Combined Ranker Recall@25:    {m_comb['Recall@25']:.4f}  (with Scorer-Key Dedup: {m_comb_sk['Recall@25']:.4f})")
        print(f"  - V20 MRR@25:                                {m_v20['MRR@25']:.4f}  (Hit@1: {m_v20['Hit@1']:.4f}, Hit@5: {m_v20['Hit@5']:.4f})")
        print(f"  - Clean Analog Standalone MRR@25:            {m_ana['MRR@25']:.4f}  (Hit@1: {m_ana['Hit@1']:.4f}, Hit@5: {m_ana['Hit@5']:.4f})")
        print(f"  - V20 + Clean Analog MRR@25 (Raw IK14):      {m_comb['MRR@25']:.4f}  (Delta vs V20: {m_comb['MRR@25'] - m_v20['MRR@25']:+.4f}, Hit@1: {m_comb['Hit@1']:.4f})")
        print(f"  - V20 + Clean Analog MRR@25 (Scorer-Key):    {m_comb_sk['MRR@25']:.4f}  (Delta vs V20: {m_comb_sk['MRR@25'] - m_v20['MRR@25']:+.4f}, Hit@1: {m_comb_sk['Hit@1']:.4f})")
        print(f"  - Rank-1 Rescues vs Damages:                 +{r1_rescues} rescues / -{r1_damages} damages (Net: {r1_rescues - r1_damages:+d})")
        print(f"  - Top-25 New Entries vs Exits:               +{top25_entries} entries / -{top25_exits} exits (Net: {top25_entries - top25_exits:+d})")

        summary_json[cohort_key] = {
            "V20": {k: v for k, v in m_v20.items() if isinstance(v, float)},
            "Analog_Standalone": {k: v for k, v in m_ana.items() if isinstance(v, float)},
            "V20_plus_Analog": {k: v for k, v in m_comb.items() if isinstance(v, float)},
            "V20_plus_Analog_ScorerKey": {k: v for k, v in m_comb_sk.items() if isinstance(v, float)},
            "Union": u_rec,
            "r1_rescues": r1_rescues,
            "r1_damages": r1_damages,
            "top25_entries": top25_entries,
            "top25_exits": top25_exits,
        }

    # Multi-Spectrum Cohort Results
    print(f"\n>>> Cohort 3: Multi-Spectrum Molecule-Level Strict Class-2 ({len(multi_records)} molecules, 2..5 spectra/mol) <<<")
    m_ms_v20 = compute_metrics_with_dedup([r["s_v20_single"] for r in multi_records], [r["cands_idx"] for r in multi_records], [r["true_ik"] for r in multi_records], cand_iks, cand_smiles, False)
    m_ms_ana1 = compute_metrics_with_dedup([r["s_analog_single"] for r in multi_records], [r["cands_idx"] for r in multi_records], [r["true_ik"] for r in multi_records], cand_iks, cand_smiles, False)
    m_ms_anam = compute_metrics_with_dedup([r["s_analog_multi"] for r in multi_records], [r["cands_idx"] for r in multi_records], [r["true_ik"] for r in multi_records], cand_iks, cand_smiles, False)
    m_ms_comb = compute_metrics_with_dedup([r["s_v20_plus_analog_multi"] for r in multi_records], [r["cands_idx"] for r in multi_records], [r["true_ik"] for r in multi_records], cand_iks, cand_smiles, True)

    print(f"  - 1-Spectrum V20 Class-2 Baseline:           Recall@25={m_ms_v20['Recall@25']:.4f} | Recall@100={m_ms_v20['Recall@100']:.4f} | MRR@25={m_ms_v20['MRR@25']:.4f} | Hit@1={m_ms_v20['Hit@1']:.4f}")
    print(f"  - 1-Spectrum Cubic Analog (w^3 * tan):       Recall@25={m_ms_ana1['Recall@25']:.4f} | Recall@100={m_ms_ana1['Recall@100']:.4f} | MRR@25={m_ms_ana1['MRR@25']:.4f} | Hit@1={m_ms_ana1['Hit@1']:.4f}")
    print(f"  - Multi-Spectrum Cubic Analog Aggregation:   Recall@25={m_ms_anam['Recall@25']:.4f} | Recall@100={m_ms_anam['Recall@100']:.4f} | MRR@25={m_ms_anam['MRR@25']:.4f} | Hit@1={m_ms_anam['Hit@1']:.4f}")
    print(f"  - Multi-Spectrum V20 + Cubic Analog + Dedup: Recall@25={m_ms_comb['Recall@25']:.4f} | Recall@100={m_ms_comb['Recall@100']:.4f} | MRR@25={m_ms_comb['MRR@25']:.4f} | Hit@1={m_ms_comb['Hit@1']:.4f}")

    print("\n>>> Candidate Mass-Window Pool Ceiling Audit (Layer A 450 Queries) <<<")
    for k in pool_rec_85:
        print(f"  - {k:<22}: ±8.5 ppm = {pool_rec_85[k]:.4f} | ±10.0 ppm = {pool_rec_10[k]:.4f} | ±20.0 ppm = {pool_rec_20[k]:.4f}")

    summary_json["Multi_Spectrum_150"] = {
        "V20_1spec": {k: v for k, v in m_ms_v20.items() if isinstance(v, float)},
        "Analog_1spec": {k: v for k, v in m_ms_ana1.items() if isinstance(v, float)},
        "Analog_MultiSpec": {k: v for k, v in m_ms_anam.items() if isinstance(v, float)},
        "V20_plus_Analog_MultiSpec": {k: v for k, v in m_ms_comb.items() if isinstance(v, float)},
    }
    summary_json["Pool_Ceiling_Audit"] = {
        "ppm_8_5": pool_rec_85,
        "ppm_10_0": pool_rec_10,
        "ppm_20_0": pool_rec_20,
    }

    out_path = ROOT / "artifacts/validation/experiment_class2_analog_propagation_results.json"
    with open(out_path, "w") as f:
        json.dump(summary_json, f, indent=2)
    print(f"\nSaved complete Experiment A, B, C results to {out_path} (total time: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
