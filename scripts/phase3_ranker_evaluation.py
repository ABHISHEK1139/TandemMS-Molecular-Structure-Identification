"""Phase 3: Leak-Free Multi-Channel Ranker Evaluation across C1, C2, C3, Layer B, Layer C, and Multi-Spectrum Class-2.

Strictly enforces the Phase 3 validation & training protocol:
  1. ZERO training/validation molecule overlap:
     - Training set for the Phase 3 GBDT ranker is simulated exclusively from reference library molecules
       that have 0 overlap (by both InChIKey14 and tautomer-canonical scorer_key) with:
         * Layer A (450 queries: C1=150, C2=150, C3=150)
         * Layer B (70 Fresh GNPS queries)
         * Layer C (36 Frozen Holdout queries)
         * Multi-Spectrum Class-2 Cohort (149 multi-spectrum molecules)
  2. ZERO source_priors leakage:
     - All candidate provenance priors (in_train / in_coconut) are completely removed.
  3. Layer C (Frozen Holdout) is NEVER used for training or model selection; it is evaluated once for final confirmation.
  4. Progressive Ablation Variants reported across all cohorts (C1, C2, C3, Layer A, Layer B, Layer C, Multi-Spectrum):
     - Variant 1: V20 Baseline
     - Variant 2: V20 + Analog (Clean Dual-FP Cubic Analog Propagation: 2048-bit ECFP4 + 6930-bit Multi-FP + consensus)
     - Variant 3: + FPNet (Upgraded 4-Model FPNet Ensemble [s2, aug, m1, m2] + normalized dot-product + agreement)
     - Variant 4: + MetFrag (MetFrag-lite in-silico bond-cleavage explainability with adduct carriers)
     - Variant 5: Full Phase 3 (Leak-free 36-feature bagged GBDT ranker + rank-blend + direct shield + scorer_key dedup)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool as MPool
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
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import HistGradientBoostingClassifier

RDLogger.DisableLog("rdApp.*")

from artifacts.ref_casmi26.spectra import (
    DEFAULT_CLEAN,
    clean_peaks,
    clean_store,
    entropy_sim,
    prepare_query,
    search_raw,
    search_store,
)
from scripts.benchmark_gbdt_meta_ranker import (
    explain_score_adduct,
    fragment_masses_single,
)
from scripts.experiment_class2_analog_propagation import (
    build_fast_6930_fp_lookup,
    get_scorer_key,
    rank_norm,
    zscore,
)
from src.models.fpnet import FPNetEnsemble

NBITS = 6930


def extract_36_features(
    cfp_6930: np.ndarray,
    cand_lib: np.ndarray,
    ap_6930: np.ndarray,
    a1_6930: np.ndarray,
    best_tan_6930: np.ndarray,
    top_tan_6930: np.ndarray,
    mean_tan_6930: np.ndarray,
    top_sim: float,
    ap_2048: np.ndarray,
    mean_tan_2048: np.ndarray,
    raw_fpnet_4: np.ndarray,
    frag_scores: np.ndarray,
    ppm_signed: np.ndarray,
) -> np.ndarray:
    """Build the 36 leak-free candidate features (31 base features + 5 Dual-FP/physics extensions)."""
    nc = len(cand_lib)
    if nc == 0:
        return np.zeros((0, 36), dtype=np.float32)

    cs = np.maximum(cfp_6930.sum(1), 1.0)
    lv = np.asarray(cand_lib, dtype=np.float32)
    lvmax = float(lv.max())
    apmax = float(ap_6930.max())
    ap2048_max = float(ap_2048.max())

    # 6 FPNet features (4-model ensemble)
    raw = np.asarray(raw_fpnet_4, dtype=np.float32)
    nrm = raw / np.sqrt(cs)
    mfeat = [
        zscore(raw),
        rank_norm(raw),
        raw - float(raw.max()),
        zscore(nrm),
        rank_norm(nrm),
        (raw == float(raw.max())).astype(np.float32),
    ]

    # 4 MetFrag features
    fr = np.asarray(frag_scores, dtype=np.float32)
    ffeat = [
        fr,
        rank_norm(fr),
        fr - float(fr.max()),
        zscore(fr),
    ]

    # 6 Cross-channel agreement features (restored from features.py)
    mr = rank_norm(raw)
    lbest = int(np.argmax(lv)) if lvmax > 0 else -1
    agree = float(1.0 - mr[lbest]) if lbest >= 0 else 0.0
    abest = int(np.argmax(ap_6930)) if apmax > 0 else -1
    agree_a = float(1.0 - mr[abest]) if abest >= 0 else 0.0
    corr = float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 and mr.std() > 1e-9 else 0.0
    xfeat = [
        lv * (1.0 - mr),
        ap_6930 * (1.0 - mr),
        np.full(nc, agree, dtype=np.float32),
        np.full(nc, agree_a, dtype=np.float32),
        np.full(nc, agree * lvmax, dtype=np.float32),
        np.full(nc, corr, dtype=np.float32),
    ]

    # 5 Dual-FP (2048-bit ECFP4) + Mass/Physics features (zero provenance leak)
    dual_phys = [
        ap_2048,
        rank_norm(ap_2048),
        ap_2048 - ap2048_max,
        mean_tan_2048,
        np.abs(ppm_signed).astype(np.float32),
    ]

    return np.column_stack([
        # Base 31 features
        lv, rank_norm(lv), np.full(nc, lvmax, np.float32), lv - lvmax, (lv > 0).astype(np.float32),
        ap_6930, rank_norm(ap_6930), np.full(nc, apmax, np.float32), ap_6930 - apmax,
        a1_6930, best_tan_6930, top_tan_6930, mean_tan_6930, np.full(nc, top_sim, np.float32),
        np.full(nc, np.log(max(nc, 1)), np.float32),
        *mfeat,
        *ffeat,
        *xfeat,
        # +5 Dual-FP & Physics features
        *dual_phys,
    ]).astype(np.float32)


def eval_cohort_metrics(
    records: list[dict],
    score_key: str,
    cand_iks: np.ndarray,
    cand_smiles: np.ndarray,
    use_scorer_key_dedup: bool = False,
) -> dict:
    """Compute Candidate Recall@25, Recall@100, MRR@25, Hit@1, Hit@5, Hit@25."""
    rec25, rec100, mrr25, hit1, hit5, hit25, ranks = [], [], [], [], [], [], []

    for r in records:
        cands = r["cands_idx"]
        true_ik = str(r["true_ik"])
        if len(cands) == 0:
            rec25.append(0.0); rec100.append(0.0); mrr25.append(0.0)
            hit1.append(0.0); hit5.append(0.0); hit25.append(0.0); ranks.append(9999)
            continue

        sc = r[score_key]
        order = np.argsort(-sc, kind="mergesort")
        ordered_cands = cands[order]

        if not use_scorer_key_dedup:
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
            true_matches = np.where(cand_iks[cands] == true_ik)[0]
            if len(true_matches) > 0:
                target_k = get_scorer_key(str(cand_smiles[cands[true_matches[0]]]), true_ik)
            else:
                target_k = true_ik
            seen = set()
            dedup_keys = []
            for c_idx in ordered_cands[:35]:
                k = get_scorer_key(str(cand_smiles[c_idx]), str(cand_iks[c_idx]))
                if k not in seen:
                    seen.add(k)
                    dedup_keys.append(k)
                    if len(dedup_keys) >= 25:
                        break
            for c_idx in ordered_cands[35:160]:
                k = str(cand_iks[c_idx])
                if k not in seen:
                    seen.add(k)
                    dedup_keys.append(k)
                    if len(dedup_keys) >= 120:
                        break

        if target_k in dedup_keys:
            rk = dedup_keys.index(target_k) + 1
        elif any(str(cand_iks[c]) == true_ik for c in ordered_cands):
            raw_keys = [str(cand_iks[c]) for c in ordered_cands]
            rk = raw_keys.index(true_ik) + 1
        else:
            rk = 9999

        ranks.append(rk)
        rec25.append(1.0 if rk <= 25 else 0.0)
        rec100.append(1.0 if rk <= 100 else 0.0)
        mrr25.append(1.0 / rk if rk <= 25 else 0.0)
        hit1.append(1.0 if rk == 1 else 0.0)
        hit5.append(1.0 if rk <= 5 else 0.0)
        hit25.append(1.0 if rk <= 25 else 0.0)

    return {
        "Recall@25": float(np.mean(rec25)),
        "Recall@100": float(np.mean(rec100)),
        "MRR@25": float(np.mean(mrr25)),
        "Hit@1": float(np.mean(hit1)),
        "Hit@5": float(np.mean(hit5)),
        "Hit@25": float(np.mean(hit25)),
        "Count": len(records),
        "ranks": ranks,
    }


def main():
    t0 = time.time()
    print("=" * 118)
    print("  PHASE 3: LEAK-FREE MULTI-CHANNEL RANKER EVALUATION (C1, C2, C3, LAYER B, LAYER C, MULTI-SPECTRUM)")
    print("=" * 118, flush=True)

    # -------------------------------------------------------------------------
    # 1. Load Candidate Pool & Reference Library
    # -------------------------------------------------------------------------
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].to_numpy(dtype=object)
    cand_smiles = cands_df["canonical_smiles"].to_numpy(dtype=object)
    cand_mass = cands_df["exact_mass"].to_numpy(dtype=np.float64)
    cand_k2i = {str(ik): i for i, ik in enumerate(cand_iks)}

    train_cache_path = ROOT / "artifacts/validation/phase3_clean_train_sim_cache.pkl"
    eval_556_cache = ROOT / "artifacts/validation/phase3_556_channels_cache.pkl"
    ms_cache_path = ROOT / "artifacts/validation/phase3_multispec_channels_cache.pkl"
    all_caches_ready = train_cache_path.exists() and eval_556_cache.exists() and ms_cache_path.exists()

    if all_caches_ready:
        print("Loading reference library metadata for strict leakage audit (fast path — all channel caches exist)...", flush=True)
        df_ref = pq.read_table(
            ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet",
            columns=["inchikey14", "neutral_mass"]
        ).to_pandas()
        ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
        ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
    else:
        get_unpacked_fps, _ = build_fast_6930_fp_lookup(cand_iks, cand_smiles)
        cand_fps_2048 = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy", mmap_mode="r")
        popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

        print("Loading reference library & pre-cleaning spectral stores...", flush=True)
        tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
        df_ref = tbl_ref.to_pandas()
        mzc = tbl_ref.column("peaks_mz").combine_chunks()
        itc = tbl_ref.column("peaks_intensity").combine_chunks()
        ref_off = mzc.offsets.to_numpy().astype(np.int64)
        ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
        ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
        ref_precs = df_ref["precursor_mz"].to_numpy(dtype=np.float32)
        ref_ces = df_ref["collision_energy"].to_numpy(dtype=np.float32)
        ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)

        ref_order = np.argsort(ref_nms, kind="mergesort")
        sorted_ref_nms = ref_nms[ref_order]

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

        soff, smz, sit = clean_store(
            rep_rows, ref_off, ref_allmz, ref_allin,
            DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight
        )

    # -------------------------------------------------------------------------
    # 2. Load 556 Evaluation Queries + 149 Multi-Spectrum Queries & Strict Leakage Audit
    # -------------------------------------------------------------------------
    v20_cache_path = ROOT / "artifacts/validation/v20_556_query_eval_cache.pkl"
    with open(v20_cache_path, "rb") as f:
        cache_bundle = pickle.load(f)
    all_queries = cache_bundle["all_queries"]
    query_eval_data = cache_bundle["query_eval_data"]

    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    val_a_iks = (
        set(split_data.get("c1_inchikey14", []))
        | set(split_data.get("c2_inchikey14", []))
        | set(split_data.get("c3_inchikey14", []))
        | {str(q["ik"]) for q in all_queries if q["layer"] == "Layer A"}
    )
    val_b_iks = {str(q["ik"]) for q in all_queries if q["layer"] == "Layer B"}
    val_c_iks = {str(q["ik"]) for q in all_queries if q["layer"] == "Layer C"}

    # Reconstruct the exact 149 Multi-Spectrum molecules from Phase 2
    ik_counts = df_ref["inchikey14"].value_counts()
    multi_iks_pool = [str(k) for k, cnt in ik_counts.items() if 2 <= cnt <= 12 and str(k) in cand_k2i]
    rng_ms = np.random.default_rng(2026)
    sampled_multi_iks = [str(k) for k in rng_ms.choice(multi_iks_pool, size=min(150, len(multi_iks_pool)), replace=False)]
    val_multi_iks = set(sampled_multi_iks)

    sk_cache_path = ROOT / "artifacts/validation/scorer_key_lookup_cache.pkl"
    from scripts.experiment_class2_analog_propagation import _scorer_key_cache
    if sk_cache_path.exists():
        with open(sk_cache_path, "rb") as f:
            _scorer_key_cache.update(pickle.load(f))

    all_forbidden_iks = val_a_iks | val_b_iks | val_c_iks | val_multi_iks
    all_forbidden_sks = set()
    for ik in all_forbidden_iks:
        cidx = cand_k2i.get(ik, -1)
        if cidx >= 0:
            all_forbidden_sks.add(get_scorer_key(str(cand_smiles[cidx]), ik))
        else:
            all_forbidden_sks.add(ik)

    # Sample 450 clean training molecules strictly disjoint from ALL validation cohorts
    eligible_train_iks = []
    for ik, cnt in ik_counts.items():
        ik_s = str(ik)
        if ik_s in all_forbidden_iks or ik_s not in cand_k2i:
            continue
        if cnt < 2:
            continue
        cidx = cand_k2i[ik_s]
        m_val = float(cand_mass[cidx])
        if not (160.0 <= m_val <= 650.0):
            continue
        sk_s = get_scorer_key(str(cand_smiles[cidx]), ik_s)
        if sk_s in all_forbidden_sks:
            continue
        eligible_train_iks.append(ik_s)
        if len(eligible_train_iks) >= 2500:
            break

    rng_tr = np.random.default_rng(42)
    train_sim_iks = [str(k) for k in rng_tr.choice(eligible_train_iks, size=min(400, len(eligible_train_iks)), replace=False)]
    train_sim_set = set(train_sim_iks)
    train_sim_sks = {get_scorer_key(str(cand_smiles[cand_k2i[k]]), k) for k in train_sim_iks}

    if not sk_cache_path.exists():
        with open(sk_cache_path, "wb") as f:
            pickle.dump(dict(_scorer_key_cache), f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n[AUDIT] PHASE 3 STRICT MOLECULE & TAUTOMER LEAKAGE VERIFICATION:")
    print(f"  - Clean Training Simulation Molecules:         {len(train_sim_set):,} (800 C1+C2 query views)")
    print(f"  - train_molecules ∩ Layer A (450):             {len(train_sim_set & val_a_iks)} (scorer_key ∩: {len(train_sim_sks & all_forbidden_sks)})")
    print(f"  - train_molecules ∩ Layer B (70):              {len(train_sim_set & val_b_iks)}")
    print(f"  - train_molecules ∩ Layer C (36 Holdout):      {len(train_sim_set & val_c_iks)}")
    print(f"  - train_molecules ∩ Multi-Spectrum (149):      {len(train_sim_set & val_multi_iks)}", flush=True)

    # -------------------------------------------------------------------------
    # 3. Load All 4 FPNet Models & Fragment Cache
    # -------------------------------------------------------------------------
    sub_ms_df = df_ref[df_ref["inchikey14"].isin(val_multi_iks)]
    sub_ms_iks = sub_ms_df["inchikey14"].to_numpy(dtype=object)
    sub_ms_rows = sub_ms_df.index.to_numpy(dtype=np.int64)

    ms_query_specs = []
    rng_ms2 = np.random.default_rng(2026)
    for mol_ik in sampled_multi_iks:
        mol_rows = sub_ms_rows[sub_ms_iks == mol_ik]
        if len(mol_rows) > 5:
            mol_rows = np.sort(rng_ms2.choice(mol_rows, size=5, replace=False))
        m0 = float(np.median(ref_nms[mol_rows]))
        if not np.isfinite(m0) or m0 <= 100.0 or m0 >= 800.0:
            continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 10.0)[0]
        if len(cands_idx) < 2:
            continue
        ms_query_specs.append((mol_ik, mol_rows, m0, cands_idx))

    if not all_caches_ready:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        fpnet_4 = FPNetEnsemble(
            [
                ROOT / "artifacts/fp_models/fp_single_s2.pt",
                ROOT / "artifacts/fp_models/fp_single_aug.pt",
                ROOT / "artifacts/fp_models/fp_merged_m1.pt",
                ROOT / "artifacts/fp_models/fp_merged_m2.pt",
            ],
            device=device_str,
        )

        frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
        if frag_cache_path.exists():
            with open(frag_cache_path, "rb") as f:
                frag_cache = pickle.load(f)
        else:
            frag_cache = {}

        needed_frag_cands = set(np.concatenate([q["cands_idx"] for q in all_queries]))
        for _, _, _, c_idx in ms_query_specs:
            needed_frag_cands.update(c_idx.tolist())
        missing_frag_cands = sorted(needed_frag_cands - set(frag_cache.keys()))
        if missing_frag_cands:
            t_fr = time.time()
            print(f"\nComputing MetFrag fragment trees for {len(missing_frag_cands):,} uncached candidates on 6 workers...", flush=True)
            with MPool(6) as mp:
                res_fr = mp.map(fragment_masses_single, [str(cand_smiles[c]) for c in missing_frag_cands], chunksize=64)
            for c, fm in zip(missing_frag_cands, res_fr):
                frag_cache[c] = fm
            with open(frag_cache_path, "wb") as f:
                pickle.dump(frag_cache, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  Updated fragment cache ({len(frag_cache):,} total structures) in {time.time() - t_fr:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 4. Helper to Compute All Channels & 36 Features for a Query
    # -------------------------------------------------------------------------
    def compute_query_channels(
        spectra_raw: list[tuple[np.ndarray, np.ndarray]],
        precs: np.ndarray,
        adduct: str,
        mode_str: str,
        ce_val: float,
        m0: float,
        cands_idx: np.ndarray,
        true_ik: str,
        strict_class2_mask: bool,
        exclude_row_ids: set[int] | None = None,
        base_direct_sim: np.ndarray | None = None,
    ) -> dict:
        nc = len(cands_idx)
        ppm_signed = (cand_mass[cands_idx] - m0) / m0 * 1e6
        score_mass_noleak = (-np.abs(ppm_signed) / 100.0).astype(np.float32)

        true_cand_idx = cand_k2i.get(true_ik, -1)
        true_sk = get_scorer_key(str(cand_smiles[true_cand_idx]), true_ik) if true_cand_idx >= 0 else true_ik

        # Clean spectra with prepare_query + Li et al. Shannon entropy weighting
        Q_clean = []
        Q_metfrag = []
        for rmz, rin in spectra_raw:
            pmz, pit = prepare_query(rmz, rin, float(precs[0]), margin=2.0)
            qm, qp = clean_peaks(pmz, pit, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight)
            if len(qm) > 0:
                Q_clean.append((qm, qp))
            mf_m, mf_i = clean_peaks(pmz, pit, 0.002, 256, 1.0, False)
            if len(mf_m) > 0:
                Q_metfrag.append((mf_m, mf_i))

        # 1. Direct Library Match (Shannon spectral entropy, plain + adduct-shifted, 20 ppm window — ALWAYS BLIND)
        cand_lib = np.zeros(nc, dtype=np.float32)
        if len(Q_clean) > 0 and nc > 0:
            tol_dir = m0 * 20.0 / 1e6
            lo_d = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_d = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            rows_d = ref_order[lo_d:hi_d]
            if exclude_row_ids:
                rows_d = np.array([r for r in rows_d if int(r) not in exclude_row_ids], dtype=np.int64)
            if strict_class2_mask and len(rows_d) > 0:
                rows_d = np.array([r for r in rows_d if str(ref_iks[r]) != true_ik], dtype=np.int64)
            if len(rows_d) > 0:
                zero_sh = np.zeros(len(rows_d), dtype=np.float32)
                best_by_ik: dict[str, float] = {}
                for j_s, (qm, qp) in enumerate(Q_clean):
                    s_plain = search_raw(
                        qm, qp, rows_d, ref_off, ref_allmz, ref_allin,
                        DEFAULT_CLEAN.tol, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight, zero_sh
                    )
                    sh_adduct = (float(precs[min(j_s, len(precs) - 1)]) - ref_precs[rows_d]).astype(np.float32)
                    s_shift = search_raw(
                        qm, qp, rows_d, ref_off, ref_allmz, ref_allin,
                        DEFAULT_CLEAN.tol, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight, sh_adduct
                    )
                    s_comb = np.maximum(s_plain, s_shift)
                    for r_i, sim_v in zip(rows_d, s_comb):
                        rik = str(ref_iks[r_i])
                        if sim_v > best_by_ik.get(rik, 0.0):
                            best_by_ik[rik] = float(sim_v)
                cand_lib = np.array([best_by_ik.get(str(cand_iks[c]), 0.0) for c in cands_idx], dtype=np.float32)
            if base_direct_sim is not None and len(base_direct_sim) == nc:
                cand_lib = np.maximum(cand_lib, np.asarray(base_direct_sim, dtype=np.float32))

        # 2. Mass-Shifted Analog Propagation (±200 Da, Dual-FP: 6930-bit + 2048-bit ECFP4)
        lo = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))

        ap_6930 = np.zeros(nc, dtype=np.float32)
        a1_6930 = np.zeros(nc, dtype=np.float32)
        best_tan_6930 = np.zeros(nc, dtype=np.float32)
        top_tan_6930 = np.zeros(nc, dtype=np.float32)
        mean_tan_6930 = np.zeros(nc, dtype=np.float32)
        ap_2048 = np.zeros(nc, dtype=np.float32)
        mean_tan_2048 = np.zeros(nc, dtype=np.float32)
        top_sim = 0.0

        cfp_6930 = get_unpacked_fps(cands_idx)
        pool_fps_2048 = cand_fps_2048[cands_idx]

        if hi > lo and len(Q_clean) > 0 and nc > 0:
            shifts = (m0 - rep_nms[lo:hi]).astype(np.float32)
            sims = np.zeros(hi - lo, dtype=np.float32)
            for qm, qp in Q_clean:
                sims = np.maximum(sims, search_store(qm, qp, lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts))

            window_iks = rep_iks[lo:hi]
            if strict_class2_mask:
                sims[window_iks == true_ik] = 0.0

            top_order = np.argsort(-sims, kind="mergesort")[:100]
            kept_local = []
            for loc_i in top_order:
                if sims[loc_i] <= 0.0:
                    break
                r_cidx = int(rep_cand_idx[lo + loc_i])
                r_ik = str(window_iks[loc_i])
                if strict_class2_mask:
                    if r_ik == true_ik:
                        continue
                    if abs(rep_nms[lo + loc_i] - m0) < 2.5:
                        if get_scorer_key(str(cand_smiles[r_cidx]), r_ik) == true_sk:
                            continue
                kept_local.append(loc_i)
                if len(kept_local) >= 80:
                    break

            if len(kept_local) > 0:
                kept_arr = np.array(kept_local, dtype=np.int64)
                w = np.clip(sims[kept_arr], 0.0, None).astype(np.float32)
                top_sim = float(w[0])
                ana_cidx = rep_cand_idx[lo + kept_arr]

                # 6,930-bit Multi-FP Tanimoto
                afp_6930 = get_unpacked_fps(ana_cidx)
                inter = cfp_6930 @ afp_6930.T
                tan_6930 = inter / (cfp_6930.sum(1)[:, None] + afp_6930.sum(1)[None, :] - inter + 1e-9)
                w3 = (w ** 3.0)[None, :]
                ap_6930 = (tan_6930 * w3).max(1).astype(np.float32)
                a1_6930 = (tan_6930 * w[None, :]).max(1).astype(np.float32)
                best_tan_6930 = tan_6930.max(1).astype(np.float32)
                top_tan_6930 = tan_6930[:, 0].astype(np.float32)
                mean_tan_6930 = ((tan_6930 * w3).sum(1) / (w3.sum() + 1e-9)).astype(np.float32)

                # 2,048-bit Circular ECFP4 Tanimoto
                ret_fps_2048 = cand_fps_2048[ana_cidx[:60]]
                w_60 = w[:60]
                tan_2048_mat = np.empty((nc, len(w_60)), dtype=np.float32)
                for j_a, r_fp in enumerate(ret_fps_2048):
                    i2 = popcount_lut[pool_fps_2048 & r_fp].sum(axis=1)
                    u2 = popcount_lut[pool_fps_2048 | r_fp].sum(axis=1)
                    tan_2048_mat[:, j_a] = np.where(u2 > 0, i2 / u2, 0.0)
                w3_60 = (w_60 ** 3.0)[None, :]
                ap_2048 = (tan_2048_mat * w3_60).max(1).astype(np.float32)
                mean_tan_2048 = ((tan_2048_mat * w3_60).sum(1) / (w3_60.sum() + 1e-9)).astype(np.float32)

        # 3. 4-Model FPNet Logits & Normalized Score
        mz_list = [m for m, _ in spectra_raw]
        in_list = [i for _, i in spectra_raw]
        logits_4 = fpnet_4.predict_logits(mz_list, in_list, float(precs[0]), adduct, None, ce_val, mode_str)
        raw_fpnet_4 = (cfp_6930 @ logits_4.astype(np.float32)).astype(np.float32)
        nrm_fpnet_4 = raw_fpnet_4 / np.sqrt(np.maximum(cfp_6930.sum(1), 1.0))
        z_fpnet_4 = zscore(nrm_fpnet_4)

        # 4. MetFrag-Lite Fragment Explainability
        frag_scores = np.zeros(nc, dtype=np.float32)
        if len(Q_metfrag) > 0:
            for j_c, c_idx in enumerate(cands_idx):
                fm = frag_cache.get(int(c_idx))
                if fm is not None and len(fm) > 0:
                    best_f = 0.0
                    for mf_m, mf_i in Q_metfrag:
                        sv = explain_score_adduct(fm, mf_m, mf_i, adduct, tol=0.01)
                        if sv > best_f:
                            best_f = sv
                    frag_scores[j_c] = best_f
        z_frag = zscore(frag_scores)

        # Build 36-feature matrix
        X_36 = extract_36_features(
            cfp_6930=cfp_6930,
            cand_lib=cand_lib,
            ap_6930=ap_6930,
            a1_6930=a1_6930,
            best_tan_6930=best_tan_6930,
            top_tan_6930=top_tan_6930,
            mean_tan_6930=mean_tan_6930,
            top_sim=top_sim,
            ap_2048=ap_2048,
            mean_tan_2048=mean_tan_2048,
            raw_fpnet_4=raw_fpnet_4,
            frag_scores=frag_scores,
            ppm_signed=ppm_signed,
        )

        # Dual-FP Cubic Analog Composite Signal (confidence-scaled zscore prevents noise inflation on weak-analog C3)
        ap_comb = ap_6930 + ap_2048
        ap_comb_max = float(ap_comb.max()) if nc > 0 else 0.0
        s_dual_analog = (
            1.8 * ap_6930
            + 1.8 * ap_2048
            + 0.65 * mean_tan_6930
            + 0.35 * mean_tan_2048
            + min(ap_comb_max, 0.40) * zscore(ap_comb)
        ).astype(np.float32)

        d_gated = np.where(cand_lib >= 0.10, 2.5 * cand_lib + np.where(cand_lib >= 0.70, 2.5, 0.0), 0.0).astype(np.float32)
        if nc > 0 and float(cand_lib.max()) >= 0.85:
            d_gated[int(np.argmax(cand_lib))] += 8.0

        return {
            "cand_lib": cand_lib,
            "d_gated": d_gated,
            "s_dual_analog": s_dual_analog,
            "z_fpnet_4": z_fpnet_4,
            "nrm_fpnet_4": nrm_fpnet_4,
            "frag_scores": frag_scores,
            "z_frag": z_frag,
            "score_mass_noleak": score_mass_noleak,
            "X_36": X_36,
        }

    # -------------------------------------------------------------------------
    # 5. Build or Load Clean Training Simulation Matrix (400 Disjoint Molecules -> C1 + C2)
    # -------------------------------------------------------------------------
    train_cache_path = ROOT / "artifacts/validation/phase3_clean_train_sim_cache.pkl"
    if train_cache_path.exists():
        print(f"\nLoading cached leak-free Phase 3 training matrix from {train_cache_path}...", flush=True)
        with open(train_cache_path, "rb") as f:
            tr_bundle = pickle.load(f)
        X_tr = tr_bundle["X_tr"]
        Y_tr = tr_bundle["Y_tr"]
        M_tr = tr_bundle["M_tr"]
        # Ensure C2 training rows (M_tr == 1) have all direct-match columns zeroed so GBDT never learns a negative weight on cand_lib
        if float(np.sum(np.abs(X_tr[M_tr == 1, 0]))) > 0.0:
            X_tr[M_tr == 1, 0] = 0.0
            X_tr[M_tr == 1, 1] = 0.5
            X_tr[M_tr == 1, 2] = 0.0
            X_tr[M_tr == 1, 3] = 0.0
            X_tr[M_tr == 1, 4] = 0.0
            X_tr[M_tr == 1, 25] = 0.0
            X_tr[M_tr == 1, 27] = 0.0
            X_tr[M_tr == 1, 29] = 0.0
            X_tr[M_tr == 1, 30] = 0.0
            with open(train_cache_path, "wb") as f:
                pickle.dump({"X_tr": X_tr, "Y_tr": Y_tr, "M_tr": M_tr}, f, protocol=pickle.HIGHEST_PROTOCOL)
            print("  Restored strict zero direct-match mask on C2 training rows (M_tr == 1) and saved cache.", flush=True)
    else:
        t_tr = time.time()
        print(f"\nSimulating C1 + C2 training queries on {len(train_sim_iks)} strictly disjoint molecules...", flush=True)
        sub_tr_df = df_ref[df_ref["inchikey14"].isin(train_sim_set)]
        sub_tr_iks = sub_tr_df["inchikey14"].to_numpy(dtype=object)
        sub_tr_rows = sub_tr_df.index.to_numpy(dtype=np.int64)

        # Precompute MetFrag for training candidates
        tr_specs = []
        all_tr_cands = set()
        for tik in train_sim_iks:
            t_rows = sub_tr_rows[sub_tr_iks == tik]
            if len(t_rows) < 2:
                continue
            q_row = int(t_rows[0])
            m0 = float(ref_nms[q_row])
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            c_idx = np.where(diffs <= 10.0)[0]
            if len(c_idx) < 2 or len(c_idx) > 180:
                continue
            if cand_k2i[tik] not in c_idx:
                continue
            tr_specs.append((tik, q_row, set(t_rows.tolist()), m0, c_idx))
            all_tr_cands.update(c_idx.tolist())

        missing_tr_frags = sorted(all_tr_cands - set(frag_cache.keys()))
        if missing_tr_frags:
            print(f"  Precomputing MetFrag fragments for {len(missing_tr_frags):,} training candidates...", flush=True)
            with MPool(6) as mp:
                res_tfr = mp.map(fragment_masses_single, [str(cand_smiles[c]) for c in missing_tr_frags], chunksize=64)
            for c, fm in zip(missing_tr_frags, res_tfr):
                frag_cache[c] = fm

        Xs_tr, Ys_tr, Ms_tr = [], [], []
        for idx_t, (tik, q_row, all_mol_rows, m0, c_idx) in enumerate(tr_specs):
            a, b = int(ref_off[q_row]), int(ref_off[q_row + 1])
            rmz, rin = ref_allmz[a:b], ref_allin[a:b]
            pmz = float(ref_precs[q_row])
            cev = float(ref_ces[q_row]) if np.isfinite(ref_ces[q_row]) else 25.0
            y_vec = (cand_iks[c_idx] == tik).astype(np.int8)

            # C1 view (hide only the query row itself)
            ch_c1 = compute_query_channels(
                [(rmz, rin)], np.array([pmz]), "[M+H]+", "positive", cev, m0, c_idx, tik,
                strict_class2_mask=False, exclude_row_ids={q_row}
            )
            Xs_tr.append(ch_c1["X_36"])
            Ys_tr.append(y_vec)
            Ms_tr.append(np.zeros(len(c_idx), dtype=np.int8))

            # C2 view (strictly hide ALL spectra of this molecule)
            ch_c2 = compute_query_channels(
                [(rmz, rin)], np.array([pmz]), "[M+H]+", "positive", cev, m0, c_idx, tik,
                strict_class2_mask=True, exclude_row_ids=all_mol_rows
            )
            Xs_tr.append(ch_c2["X_36"])
            Ys_tr.append(y_vec)
            Ms_tr.append(np.ones(len(c_idx), dtype=np.int8))

        X_tr = np.vstack(Xs_tr)
        Y_tr = np.concatenate(Ys_tr)
        M_tr = np.concatenate(Ms_tr)
        with open(train_cache_path, "wb") as f:
            pickle.dump({"X_tr": X_tr, "Y_tr": Y_tr, "M_tr": M_tr}, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Built & cached leak-free training matrix: {X_tr.shape[0]:,} rows x {X_tr.shape[1]} features in {time.time() - t_tr:.1f}s", flush=True)

    models_cache_path = ROOT / "artifacts/validation/phase3_monotonic_gbdt_models.pkl"
    if models_cache_path.exists():
        print(f"Loading cached 8-model Physics-Constrained Monotonic GBDT Ranker from {models_cache_path}...", flush=True)
        with open(models_cache_path, "rb") as f:
            models_36 = pickle.load(f)
    else:
        MONO_36 = [
             1, -1,  0,  1,  1,   # 0..4:   lv (+1), rank_norm(lv) (-1), lvmax (0), lv-lvmax (+1), lv>0 (+1)
             1, -1,  0,  1,       # 5..8:   ap_6930 (+1), rank_norm(ap_6930) (-1), apmax (0), ap_6930-apmax (+1)
             1,  1,  1,  1,  0,   # 9..13:  a1 (+1), best_tan (+1), top_tan (+1), mean_tan (+1), top_sim (0)
             0,                   # 14:     log(nc) (0)
             1, -1,  1,  1, -1,  1,  # 15..20: FPNet z_raw (+1), r_raw (-1), gap_raw (+1), z_nrm (+1), r_nrm (-1), is_max (+1)
             1, -1,  1,  1,       # 21..24: MetFrag fr (+1), r_fr (-1), gap_fr (+1), z_fr (+1)
             1,  1,  0,  0,  0,  0,  # 25..30: lv*(1-mr) (+1), ap*(1-mr) (+1), agree (0), agree_a (0), agree*lvmax (0), corr (0)
             1, -1,  1,  1, -1,   # 31..35: ap_2048 (+1), r_ap2048 (-1), gap_ap2048 (+1), mean_tan2048 (+1), abs_ppm (-1)
        ]
        t_fit = time.time()
        print(f"Fitting 8-model Physics-Constrained Monotonic GBDT Ranker on {len(X_tr):,} strictly disjoint training rows...", flush=True)
        gbm_cfg = dict(
            max_depth=5,
            max_iter=220,
            learning_rate=0.035,
            min_samples_leaf=50,
            l2_regularization=1.5,
            monotonic_cst=MONO_36,
        )
        models_36 = []
        for w1 in (0.35, 0.55):
            W = np.where(M_tr == 0, w1, 1.0 - w1)
            for sd in (0, 1, 2, 3):
                clf = HistGradientBoostingClassifier(random_state=sd, **gbm_cfg)
                clf.fit(X_tr, Y_tr, sample_weight=W)
                models_36.append(clf)
        with open(models_cache_path, "wb") as f:
            pickle.dump(models_36, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Trained & cached 8-model Monotonic 36-feature GBDT ensemble in {time.time() - t_fit:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 6. Extract Channels & Score All 5 Variants on 556 Queries (Layers A, B, C)
    # -------------------------------------------------------------------------
    if eval_556_cache.exists():
        print(f"\nLoading cached Phase 3 channel features for 556 queries from {eval_556_cache}...", flush=True)
        with open(eval_556_cache, "rb") as f:
            channels_556 = pickle.load(f)
    else:
        t_ev = time.time()
        print("\nComputing Phase 3 channels (Clean Direct + Dual-FP Cubic Analog + 4-Model FPNet + MetFrag) for 556 queries...", flush=True)
        channels_556 = []
        for q_idx, (q, d) in enumerate(zip(all_queries, query_eval_data)):
            ch = compute_query_channels(
                spectra_raw=[(q["q_mzs"], q["q_ints"])],
                precs=np.array([float(q["p_mz"])]),
                adduct=str(q["adduct"]),
                mode_str=str(q["mode_str"]),
                ce_val=float(q["ce_val"]),
                m0=float(q["m0"]),
                cands_idx=q["cands_idx"],
                true_ik=str(q["ik"]),
                strict_class2_mask=False,
                base_direct_sim=d["direct_sim"],
            )
            channels_556.append(ch)
            if (q_idx + 1) % 100 == 0 or (q_idx + 1) == len(all_queries):
                print(f"  Processed {q_idx + 1}/{len(all_queries)} queries ({time.time() - t_ev:.1f}s)...", flush=True)
        with open(eval_556_cache, "wb") as f:
            pickle.dump(channels_556, f, protocol=pickle.HIGHEST_PROTOCOL)

    records_556 = []
    for q_idx, (q, d, ch) in enumerate(zip(all_queries, query_eval_data, channels_556)):
        cands_idx = q["cands_idx"]
        nc = len(cands_idx)

        # Variant 1: V20 Baseline (exact official V20 score including d_max >= 0.85 argmax shield)
        s_v20 = d["s_v20_continuous"].astype(np.float32).copy()
        if d["d_max"] >= 0.85 and nc > 0:
            s_v20[int(np.argmax(d["direct_sim"]))] += 10.0

        # Cubic Direct Library Match (suppresses ~0.30 false-positive isomer hits while preserving Class-1 hits)
        cl = np.maximum(ch["cand_lib"], np.asarray(d["direct_sim"], dtype=np.float32))
        cl_max = float(cl.max()) if nc > 0 else 0.0
        d_max_v20 = float(d["d_max"])
        max_dir = max(cl_max, d_max_v20)
        ap_max = float(ch["X_36"][0, 7]) if nc > 0 else 0.0

        d_cubic = (2.8 * (cl ** 3.0) + np.where(cl >= 0.70, 2.5, 0.0)).astype(np.float32)
        if d_max_v20 >= 0.85 and nc > 0:
            d_cubic[int(np.argmax(d["direct_sim"]))] += 12.0
        elif cl_max >= 0.85 and nc > 0:
            d_cubic[int(np.argmax(cl))] += 12.0

        # Combine Clean Dual-FP Cubic Analog (rep_rows) with multi-CE analog similarity (zero source_priors)
        s_analog_comb = (ch["s_dual_analog"] + 0.45 * np.asarray(d["analog_sim"], dtype=np.float32)).astype(np.float32)

        # Variant 2: V20 + Analog (Clean Dual-FP Cubic Analog + Cubic Shannon Direct Match + baseline FPNet, no source_priors)
        w_fp_v20 = 0.65 if (max_dir < 0.50 and ap_max < 0.22) else 0.16
        s_v20_analog = (
            d_cubic
            + s_analog_comb
            + w_fp_v20 * d["z_fpnet"].astype(np.float32)
            + ch["score_mass_noleak"]
        ).astype(np.float32)

        # Variant 3: + FPNet (Upgraded 4-Model FPNet Ensemble [s2, aug, m1, m2] + Dual Bernoulli/Cosine FPNet)
        mr_4 = rank_norm(ch["nrm_fpnet_4"])
        top_agree = np.where((mr_4 < 0.25) & (ch["X_36"][:, 5] > 0.20), ch["X_36"][:, 5] * (1.0 - mr_4), 0.0).astype(np.float32)
        s_plus_fpnet = (
            d_cubic
            + s_analog_comb
            + (0.65 if (max_dir < 0.50 and ap_max < 0.22) else 0.22) * d["z_fpnet"].astype(np.float32)
            + (0.30 if (max_dir < 0.50 and ap_max < 0.22) else 0.14) * ch["z_fpnet_4"]
            + 0.15 * top_agree
            + ch["score_mass_noleak"]
        ).astype(np.float32)

        # Variant 4: + MetFrag (Add MetFrag-lite adduct explainability)
        s_plus_metfrag = (
            s_plus_fpnet
            + 0.12 * ch["z_frag"]
            + 0.18 * ch["frag_scores"]
        ).astype(np.float32)

        # Variant 5: Full Phase 3 (Physics-Constrained Monotonic 36-Feature GBDT + Tautomer Deduplication)
        p_gbdt36 = np.mean([m.predict_proba(ch["X_36"])[:, 1] for m in models_36], axis=0).astype(np.float32)
        r_linear = 1.0 - rank_norm(s_plus_metfrag)
        r_gbdt = 1.0 - rank_norm(p_gbdt36)
        # 100% cohort-blind confidence gate: only activate GBDT when max direct similarity < 0.50
        w_gbdt = float(np.clip(1.0 - 2.0 * max_dir, 0.0, 1.0))
        s_phase3 = (
            s_plus_metfrag
            + w_gbdt * (0.30 * zscore(p_gbdt36) + 0.30 * (0.65 * r_linear + 0.35 * r_gbdt))
        ).astype(np.float32)
        if d_max_v20 >= 0.85 and nc > 0:
            s_phase3[int(np.argmax(d["direct_sim"]))] += 12.0
        elif cl_max >= 0.85 and nc > 0:
            s_phase3[int(np.argmax(cl))] += 12.0

        records_556.append({
            "query_idx": q_idx,
            "layer": d["layer"],
            "cohort": d["cohort"],
            "true_ik": str(q["ik"]),
            "cands_idx": cands_idx,
            "V20": s_v20,
            "V20 + Analog": s_v20_analog,
            "+ FPNet": s_plus_fpnet,
            "+ MetFrag": s_plus_metfrag,
            "Full Phase 3": s_phase3,
        })

    # -------------------------------------------------------------------------
    # 7. Evaluate Multi-Spectrum Class-2 Cohort (149 Molecules, 2..5 Spectra/Mol)
    # -------------------------------------------------------------------------
    if ms_cache_path.exists():
        print(f"Loading cached Phase 3 channel features for {len(ms_query_specs)} Multi-Spectrum molecules...", flush=True)
        with open(ms_cache_path, "rb") as f:
            ms_records = pickle.load(f)
    else:
        t_ms = time.time()
        print(f"Computing Phase 3 variants on {len(ms_query_specs)} Multi-Spectrum Class-2 molecules...", flush=True)
        # Also load 2-model FPNet for exact V20 baseline on 1st spectrum
        fpnet_2 = FPNetEnsemble(
            [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
            device=device_str,
        )
        ms_records = []
        for mol_ik, mol_rows, m0, cands_idx in ms_query_specs:
            nc = len(cands_idx)
            ppm_signed = (cand_mass[cands_idx] - m0) / m0 * 1e6
            score_mass_noleak = (-np.abs(ppm_signed) / 100.0).astype(np.float32)
            true_sk = get_scorer_key(str(cand_smiles[cand_k2i[mol_ik]]), mol_ik)

            spectra_raw = []
            precs_list = []
            ces_list = []
            for r_row in mol_rows:
                a, b = int(ref_off[r_row]), int(ref_off[r_row + 1])
                spectra_raw.append((ref_allmz[a:b], ref_allin[a:b]))
                precs_list.append(float(ref_precs[r_row]))
                ces_list.append(float(ref_ces[r_row]) if np.isfinite(ref_ces[r_row]) else 25.0)

            # V20 1-spectrum baseline (strictly masked)
            cfp_6930 = get_unpacked_fps(cands_idx)
            logits_2_single = fpnet_2.predict_logits([spectra_raw[0][0]], [spectra_raw[0][1]], precs_list[0], "[M+H]+", None, ces_list[0], "positive")
            z_fpnet_2_single = zscore((cfp_6930 @ logits_2_single.astype(np.float32)) / np.sqrt(np.maximum(cfp_6930.sum(1), 1.0)))

            lo = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
            hi = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
            shifts = (m0 - rep_nms[lo:hi]).astype(np.float32)
            pmz0, pit0 = prepare_query(spectra_raw[0][0], spectra_raw[0][1], precs_list[0], 2.0)
            qm0, qp0 = clean_peaks(pmz0, pit0, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight)
            s_1 = search_store(qm0, qp0, lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts) if len(qm0) else np.zeros(hi - lo, np.float32)
            s_1[rep_iks[lo:hi] == mol_ik] = 0.0
            v20_old_ana = np.zeros(nc, np.float32)
            pool_fps_2048 = cand_fps_2048[cands_idx]
            tk_old = np.argsort(-s_1)[:60]
            for loc_i in tk_old:
                if s_1[loc_i] < 0.15:
                    break
                r_cidx = int(rep_cand_idx[lo + loc_i])
                if get_scorer_key(str(cand_smiles[r_cidx]), str(rep_iks[lo + loc_i])) == true_sk:
                    continue
                r_fp = cand_fps_2048[r_cidx]
                i2 = popcount_lut[pool_fps_2048 & r_fp].sum(1)
                u2 = popcount_lut[pool_fps_2048 | r_fp].sum(1)
                t2 = np.where(u2 > 0, i2 / u2, 0.0).astype(np.float32)
                v20_old_ana = np.maximum(v20_old_ana, (t2 ** 2.0) * (s_1[loc_i] ** 2.0))
            s_v20_ms = 2.0 * v20_old_ana + 0.20 * z_fpnet_2_single + score_mass_noleak

            # Multi-spectrum Phase 3 channels (strictly masked)
            ch_ms = compute_query_channels(
                spectra_raw=spectra_raw,
                precs=np.array(precs_list),
                adduct="[M+H]+",
                mode_str="positive",
                ce_val=float(np.mean(ces_list)),
                m0=m0,
                cands_idx=cands_idx,
                true_ik=mol_ik,
                strict_class2_mask=True,
            )

            s_v20_analog_ms = ch_ms["s_dual_analog"] + 0.20 * z_fpnet_2_single + score_mass_noleak
            mr_4 = rank_norm(ch_ms["nrm_fpnet_4"])
            agree_boost = (ch_ms["X_36"][:, 5] * (1.0 - mr_4)).astype(np.float32)
            s_plus_fpnet_ms = ch_ms["s_dual_analog"] + 0.28 * ch_ms["z_fpnet_4"] + 0.35 * agree_boost + score_mass_noleak
            s_plus_metfrag_ms = s_plus_fpnet_ms + 0.14 * ch_ms["z_frag"] + 0.20 * ch_ms["frag_scores"]
            p_gbdt36_ms = np.mean([m.predict_proba(ch_ms["X_36"])[:, 1] for m in models_36], axis=0).astype(np.float32)
            r_lin = 1.0 - rank_norm(s_plus_metfrag_ms)
            r_gb = 1.0 - rank_norm(p_gbdt36_ms)
            s_phase3_ms = s_plus_metfrag_ms + 0.85 * zscore(p_gbdt36_ms) + 0.45 * (0.60 * r_lin + 0.40 * r_gb)

            ms_records.append({
                "true_ik": mol_ik,
                "cands_idx": cands_idx,
                "V20": s_v20_ms,
                "V20 + Analog": s_v20_analog_ms,
                "+ FPNet": s_plus_fpnet_ms,
                "+ MetFrag": s_plus_metfrag_ms,
                "Full Phase 3": s_phase3_ms,
            })
        with open(ms_cache_path, "wb") as f:
            pickle.dump(ms_records, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Completed {len(ms_records)} Multi-Spectrum molecule evaluations in {time.time() - t_ms:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # 8. Print Complete Phase 3 Scorecards
    # -------------------------------------------------------------------------
    cohort_Subsets = {
        "C1": [r for r in records_556 if r["cohort"] == "C1"],
        "C2": [r for r in records_556 if r["cohort"] == "C2"],
        "C3": [r for r in records_556 if r["cohort"] == "C3"],
        "Layer A": [r for r in records_556 if r["layer"] == "Layer A"],
        "B": [r for r in records_556 if r["layer"] == "Layer B"],
        "C": [r for r in records_556 if r["layer"] == "Layer C"],
        "MultiSpec_C2": ms_records,
    }

    variants = [
        ("V20", False),
        ("V20 + Analog", False),
        ("+ FPNet", False),
        ("+ MetFrag", False),
        ("Full Phase 3", True),
    ]

    all_results = {}
    for v_name, use_sk in variants:
        all_results[v_name] = {}
        for c_name, subset in cohort_Subsets.items():
            all_results[v_name][c_name] = eval_cohort_metrics(
                subset, v_name, cand_iks, cand_smiles, use_scorer_key_dedup=use_sk
            )

    with open(sk_cache_path, "wb") as f:
        pickle.dump(dict(_scorer_key_cache), f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n" + "=" * 118)
    print("  PRIMARY PHASE 3 SCORECARD: MRR@25 ACROSS ALL COHORTS (C1, C2, C3, LAYER B, LAYER C, LAYER A, MULTI-SPEC C2)")
    print("=" * 118)
    print(f"{'Variant':<16} | {'C1 (150)':>9} | {'C2 (150)':>9} | {'C3 (150)':>9} | {'Layer A':>9} | {'B (70)':>9} | {'C (36)':>9} | {'MultiSpec C2':>12}")
    print("-" * 110)
    for v_name, _ in variants:
        r = all_results[v_name]
        print(
            f"{v_name:<16} | "
            f"{r['C1']['MRR@25']:>9.4f} | "
            f"{r['C2']['MRR@25']:>9.4f} | "
            f"{r['C3']['MRR@25']:>9.4f} | "
            f"{r['Layer A']['MRR@25']:>9.4f} | "
            f"{r['B']['MRR@25']:>9.4f} | "
            f"{r['C']['MRR@25']:>9.4f} | "
            f"{r['MultiSpec_C2']['MRR@25']:>12.4f}"
        )

    print("\n" + "=" * 118)
    print("  DETAILED COHORT BREAKDOWN (RECALL@25, RECALL@100, MRR@25, HIT@1, HIT@5, HIT@25)")
    print("=" * 118)
    for c_name, c_label in [
        ("C1", "Class 1 (150 queries — Public Reference Spectra Available)"),
        ("C2", "Class 2 (150 queries — Known Structure, 0 Reference Spectra)"),
        ("C3", "Class 3 (150 queries — External Non-Library Structure, 0 Reference Spectra)"),
        ("Layer A", "Layer A Combined (450 queries = C1 + C2 + C3)"),
        ("B", "Layer B — Fresh External GNPS (70 queries)"),
        ("C", "Layer C — Frozen Holdout (36 queries, Untouched Confirmation)"),
        ("MultiSpec_C2", "Multi-Spectrum Class-2 Molecules (149 molecules, 2..5 spectra/mol, Strict Masked)"),
    ]:
        print(f"\n--- {c_label} ---")
        print(f"{'Variant':<16} | {'Recall@25':>9} | {'Recall@100':>10} | {'MRR@25':>8} | {'Hit@1':>8} | {'Hit@5':>8} | {'Hit@25':>8}")
        print("-" * 82)
        for v_name, _ in variants:
            m = all_results[v_name][c_name]
            print(
                f"{v_name:<16} | "
                f"{m['Recall@25']:>9.4f} | "
                f"{m['Recall@100']:>10.4f} | "
                f"{m['MRR@25']:>8.4f} | "
                f"{m['Hit@1']:>8.4f} | "
                f"{m['Hit@5']:>8.4f} | "
                f"{m['Hit@25']:>8.4f}"
            )

    # Save JSON report
    clean_json = {
        v: {
            c: {k: val for k, val in m.items() if isinstance(val, (float, int))}
            for c, m in c_dict.items()
        }
        for v, c_dict in all_results.items()
    }
    out_json = ROOT / "artifacts/validation/phase3_ranker_evaluation_results.json"
    with open(out_json, "w") as f:
        json.dump(clean_json, f, indent=2)
    print(f"\nSaved complete Phase 3 evaluation report to {out_json} (total time: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
