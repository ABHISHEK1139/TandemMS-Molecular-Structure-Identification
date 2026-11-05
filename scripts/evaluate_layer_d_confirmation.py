"""
FRESH LAYER D CONFIRMATION BENCHMARK (ZERO-TUNING LOCKED PHASE 3 / V25 CANDIDATE)
=================================================================================
Evaluates the locked Phase 3 ranker (with zero weight or threshold changes) on
a completely fresh cohort of 100 unseen molecules (Layer D) that have:
  - 0 molecule (inchikey14) or tautomer (scorer_key) overlap with Layer A (450)
  - 0 molecule or tautomer overlap with Layer B (70)
  - 0 molecule or tautomer overlap with Layer C (36)
  - 0 molecule or tautomer overlap with Multi-Spectrum C2 (149)
  - 0 molecule or tautomer overlap with Phase 3 GBDT Training (400)

Evaluates 4 locked confirmation views on Layer D:
  - D1 (100 queries): Fresh Class-1 single-spectrum (query row excluded, other reference rows visible)
  - D2 (100 queries): Fresh Class-2 single-spectrum (ALL spectra of true molecule & tautomers masked; blind unmasked & strict masked)
  - D_Mixed (200 queries = D1 + D2): Mixed single-spectrum blind cohort
  - D_MultiSpec_C2 (100 molecules, 2..5 spectra/mol): Fresh multi-spectrum Class-2 molecules (ALL self/tautomer spectra masked)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool as MPool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.experiment_class2_analog_propagation as exp2
from scripts.experiment_class2_analog_propagation import (
    DEFAULT_CLEAN,
    build_fast_6930_fp_lookup,
    clean_peaks,
    clean_store,
    get_scorer_key,
    prepare_query,
    search_store,
    zscore,
)
from scripts.phase3_ranker_evaluation import (
    eval_cohort_metrics,
    explain_score_adduct,
    extract_36_features,
    fragment_masses_single,
    rank_norm,
    search_raw,
)
from src.models.fpnet import FPNetEnsemble


def main():
    t0 = time.time()
    print("=" * 118)
    print("  FRESH LAYER D CONFIRMATION: LOCKED PHASE 3 (V25 CANDIDATE) — ZERO TUNING")
    print("=" * 118, flush=True)

    # 1. Load Candidate Universe & Cached Scorer Keys
    sk_cache_path = ROOT / "artifacts/validation/scorer_key_lookup_cache.pkl"
    if sk_cache_path.exists():
        with open(sk_cache_path, "rb") as f:
            exp2._scorer_key_cache.update(pickle.load(f))

    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].to_numpy(dtype=object)
    cand_smiles = cands_df["canonical_smiles"].to_numpy(dtype=object)
    cand_mass = cands_df["exact_mass"].to_numpy(dtype=np.float64)
    cand_k2i = {str(ik): i for i, ik in enumerate(cand_iks)}

    get_unpacked_fps, _ = build_fast_6930_fp_lookup(cand_iks, cand_smiles)
    cand_fps_2048 = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy", mmap_mode="r")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    # 2. Load Reference Library & Representative Store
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

    ref_valid = np.isfinite(ref_nms)
    ref_order = np.argsort(np.where(ref_valid, ref_nms, 1e18), kind="mergesort")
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

    # 3. Reconstruct ALL Previously Seen Molecules (Layer A, B, C, MultiSpec, Phase-3 Train)
    with open(ROOT / "artifacts/validation/v20_556_query_eval_cache.pkl", "rb") as f:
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

    ik_counts = df_ref["inchikey14"].value_counts()
    multi_iks_pool = [str(k) for k, cnt in ik_counts.items() if 2 <= cnt <= 12 and str(k) in cand_k2i]
    rng_ms = np.random.default_rng(2026)
    sampled_multi_iks = [str(k) for k in rng_ms.choice(multi_iks_pool, size=min(150, len(multi_iks_pool)), replace=False)]
    val_multi_iks = set(sampled_multi_iks)

    all_prev_val_iks = val_a_iks | val_b_iks | val_c_iks | val_multi_iks
    all_prev_val_sks = set()
    for ik in all_prev_val_iks:
        cidx = cand_k2i.get(ik, -1)
        if cidx >= 0:
            all_prev_val_sks.add(get_scorer_key(str(cand_smiles[cidx]), ik))
        else:
            all_prev_val_sks.add(ik)

    eligible_train_iks = []
    for ik, cnt in ik_counts.items():
        ik_s = str(ik)
        if ik_s in all_prev_val_iks or ik_s not in cand_k2i:
            continue
        if cnt < 2:
            continue
        cidx = cand_k2i[ik_s]
        m_val = float(cand_mass[cidx])
        if not (160.0 <= m_val <= 650.0):
            continue
        sk_s = get_scorer_key(str(cand_smiles[cidx]), ik_s)
        if sk_s in all_prev_val_sks:
            continue
        eligible_train_iks.append(ik_s)
        if len(eligible_train_iks) >= 2500:
            break

    rng_tr = np.random.default_rng(42)
    train_sim_iks = [str(k) for k in rng_tr.choice(eligible_train_iks, size=min(400, len(eligible_train_iks)), replace=False)]
    train_sim_set = set(train_sim_iks)
    train_sim_sks = {get_scorer_key(str(cand_smiles[cand_k2i[k]]), k) for k in train_sim_iks}

    forbidden_iks = all_prev_val_iks | train_sim_set
    forbidden_sks = all_prev_val_sks | train_sim_sks

    # 4. Sample Fresh Unseen Layer D Molecules (Strictly Disjoint from ALL Previous Sets)
    eligible_layer_d = []
    for k, cnt in ik_counts.items():
        ks = str(k)
        if 2 <= cnt <= 10 and ks in cand_k2i and ks not in forbidden_iks:
            m_val = float(cand_mass[cand_k2i[ks]])
            if not (160.0 <= m_val <= 650.0):
                continue
            sk = get_scorer_key(str(cand_smiles[cand_k2i[ks]]), ks)
            if sk not in forbidden_sks:
                eligible_layer_d.append(ks)
        if len(eligible_layer_d) >= 500:
            break

    rng_d = np.random.default_rng(9999)
    sampled_d_iks = [str(k) for k in rng_d.choice(eligible_layer_d, size=min(100, len(eligible_layer_d)), replace=False)]

    sub_d_df = df_ref[df_ref["inchikey14"].isin(set(sampled_d_iks))]
    sub_d_iks = sub_d_df["inchikey14"].to_numpy(dtype=object)
    sub_d_rows = sub_d_df.index.to_numpy(dtype=np.int64)
    sub_d_npk = n_peaks_arr[sub_d_rows]

    layer_d_specs = []
    for mol_ik in sampled_d_iks:
        mask_m = (sub_d_iks == mol_ik) & (sub_d_npk >= 5)
        m_rows = sub_d_rows[mask_m]
        if len(m_rows) < 2:
            continue
        if len(m_rows) > 5:
            m_rows = np.sort(rng_d.choice(m_rows, size=5, replace=False))
        all_mol_rows = set(sub_d_rows[sub_d_iks == mol_ik].tolist())
        m0 = float(np.median(ref_nms[m_rows]))
        if not np.isfinite(m0) or m0 <= 100.0 or m0 >= 800.0:
            continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 10.0)[0]
        if len(cands_idx) < 2 or cand_k2i[mol_ik] not in cands_idx:
            continue
        layer_d_specs.append((mol_ik, m_rows, all_mol_rows, m0, cands_idx))

    layer_d_ik_set = {x[0] for x in layer_d_specs}
    layer_d_sk_set = {get_scorer_key(str(cand_smiles[cand_k2i[x[0]]]), x[0]) for x in layer_d_specs}

    print("\n[AUDIT] LAYER D STRICT DISJOINTNESS VERIFICATION:")
    print(f"  - Fresh Layer D Molecules:                     {len(layer_d_specs):,}")
    print(f"  - Layer D ∩ Phase 3 Train (400):               {len(layer_d_ik_set & train_sim_set)} (scorer_key ∩: {len(layer_d_sk_set & train_sim_sks)})")
    print(f"  - Layer D ∩ Layer A (450):                     {len(layer_d_ik_set & val_a_iks)} (scorer_key ∩: {len(layer_d_sk_set & all_prev_val_sks)})")
    print(f"  - Layer D ∩ Layer B (70):                      {len(layer_d_ik_set & val_b_iks)}")
    print(f"  - Layer D ∩ Layer C (36):                      {len(layer_d_ik_set & val_c_iks)}")
    print(f"  - Layer D ∩ Multi-Spectrum C2 (149):           {len(layer_d_ik_set & val_multi_iks)}", flush=True)

    # 5. Load Locked Models (2-Model V20 FPNet, 4-Model Phase 3 FPNet, Locked 8-Model Monotonic GBDT)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet_2 = FPNetEnsemble(
        [
            ROOT / "artifacts/fp_models/fp_single_aug.pt",
            ROOT / "artifacts/fp_models/fp_merged_m1.pt",
        ],
        device=device_str,
    )
    fpnet_4 = FPNetEnsemble(
        [
            ROOT / "artifacts/fp_models/fp_single_s2.pt",
            ROOT / "artifacts/fp_models/fp_single_aug.pt",
            ROOT / "artifacts/fp_models/fp_merged_m1.pt",
            ROOT / "artifacts/fp_models/fp_merged_m2.pt",
        ],
        device=device_str,
    )
    with open(ROOT / "artifacts/validation/phase3_monotonic_gbdt_models.pkl", "rb") as f:
        models_36 = pickle.load(f)

    # Ensure MetFrag cache covers Layer D candidates
    frag_cache_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    with open(frag_cache_path, "rb") as f:
        frag_cache = pickle.load(f)

    needed_cands = set()
    for _, _, _, _, c_idx in layer_d_specs:
        needed_cands.update(c_idx.tolist())
    missing_cands = sorted(needed_cands - set(frag_cache.keys()))
    if missing_cands:
        print(f"Precomputing MetFrag fragments for {len(missing_cands):,} Layer D candidates...", flush=True)
        with MPool(6) as mp:
            res_fr = mp.map(fragment_masses_single, [str(cand_smiles[c]) for c in missing_cands], chunksize=64)
        for c, fm in zip(missing_cands, res_fr):
            frag_cache[c] = fm
        with open(frag_cache_path, "wb") as f:
            pickle.dump(frag_cache, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Helper to compute V20 legacy baseline + Phase 3 channels on any query view
    def evaluate_view(
        mol_ik: str,
        spectra_raw: list[tuple[np.ndarray, np.ndarray]],
        precs: np.ndarray,
        ces: np.ndarray,
        m0: float,
        cands_idx: np.ndarray,
        strict_class2_mask: bool,
        exclude_row_ids: set[int],
    ) -> dict:
        nc = len(cands_idx)
        ppm_signed = (cand_mass[cands_idx] - m0) / m0 * 1e6
        score_mass_noleak = (-np.abs(ppm_signed) / 100.0).astype(np.float32)
        true_sk = get_scorer_key(str(cand_smiles[cand_k2i[mol_ik]]), mol_ik)

        cfp_6930 = get_unpacked_fps(cands_idx)
        pool_fps_2048 = cand_fps_2048[cands_idx]

        # Clean spectra
        Q_clean = []
        Q_metfrag = []
        for j_s, (rmz, rin) in enumerate(spectra_raw):
            pmz, pit = prepare_query(rmz, rin, float(precs[j_s]), margin=2.0)
            qm, qp = clean_peaks(pmz, pit, DEFAULT_CLEAN.floor, DEFAULT_CLEAN.topk, DEFAULT_CLEAN.power, DEFAULT_CLEAN.ent_weight)
            if len(qm) > 0:
                Q_clean.append((qm, qp))
            mf_m, mf_i = clean_peaks(pmz, pit, 0.002, 256, 1.0, False)
            if len(mf_m) > 0:
                Q_metfrag.append((mf_m, mf_i))

        # Direct library match (20 ppm window)
        cand_lib = np.zeros(nc, dtype=np.float32)
        if len(Q_clean) > 0 and nc > 0:
            tol_dir = m0 * 20.0 / 1e6
            lo_d = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_d = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            rows_d = ref_order[lo_d:hi_d]
            if exclude_row_ids:
                rows_d = np.array([r for r in rows_d if int(r) not in exclude_row_ids], dtype=np.int64)
            if strict_class2_mask and len(rows_d) > 0:
                rows_d = np.array([
                    r for r in rows_d
                    if str(ref_iks[r]) != mol_ik
                    and get_scorer_key(str(cand_smiles[cand_k2i.get(str(ref_iks[r]), 0)]), str(ref_iks[r])) != true_sk
                ], dtype=np.int64)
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

        # Analog propagation (±200 Da)
        lo = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))

        ap_6930 = np.zeros(nc, dtype=np.float32)
        a1_6930 = np.zeros(nc, dtype=np.float32)
        best_tan_6930 = np.zeros(nc, dtype=np.float32)
        top_tan_6930 = np.zeros(nc, dtype=np.float32)
        mean_tan_6930 = np.zeros(nc, dtype=np.float32)
        ap_2048 = np.zeros(nc, dtype=np.float32)
        mean_tan_2048 = np.zeros(nc, dtype=np.float32)
        v20_old_ana = np.zeros(nc, dtype=np.float32)
        top_sim = 0.0

        if hi > lo and len(Q_clean) > 0 and nc > 0:
            shifts = (m0 - rep_nms[lo:hi]).astype(np.float32)
            # V20 baseline uses 1st spectrum and quadratic tan^2 * sim^2
            s_first = search_store(Q_clean[0][0], Q_clean[0][1], lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts)
            sims = np.zeros(hi - lo, dtype=np.float32)
            for qm, qp in Q_clean:
                sims = np.maximum(sims, search_store(qm, qp, lo, hi, soff, smz, sit, DEFAULT_CLEAN.tol, shifts))

            window_iks = rep_iks[lo:hi]
            if strict_class2_mask:
                s_first[window_iks == mol_ik] = 0.0
                sims[window_iks == mol_ik] = 0.0
            else:
                # Even in C1 view, exclude exact same spectrum row if representative is in exclude_row_ids
                for loc_i, r_row in enumerate(rep_rows[lo:hi]):
                    if int(r_row) in exclude_row_ids:
                        s_first[loc_i] = 0.0
                        sims[loc_i] = 0.0

            # V20 old analog (top 60, tan_2048^2 * s_first^2)
            tk_old = np.argsort(-s_first, kind="mergesort")[:60]
            for loc_i in tk_old:
                if s_first[loc_i] < 0.15:
                    break
                r_cidx = int(rep_cand_idx[lo + loc_i])
                r_ik = str(window_iks[loc_i])
                if strict_class2_mask and abs(rep_nms[lo + loc_i] - m0) < 2.5:
                    if get_scorer_key(str(cand_smiles[r_cidx]), r_ik) == true_sk:
                        continue
                r_fp = cand_fps_2048[r_cidx]
                i2 = popcount_lut[pool_fps_2048 & r_fp].sum(axis=1)
                u2 = popcount_lut[pool_fps_2048 | r_fp].sum(axis=1)
                t2 = np.where(u2 > 0, i2 / u2, 0.0).astype(np.float32)
                v20_old_ana = np.maximum(v20_old_ana, (t2 ** 2.0) * (s_first[loc_i] ** 2.0))

            # Phase 3 clean Dual-FP cubic analog
            top_order = np.argsort(-sims, kind="mergesort")[:100]
            kept_local = []
            for loc_i in top_order:
                if sims[loc_i] <= 0.0:
                    break
                r_cidx = int(rep_cand_idx[lo + loc_i])
                r_ik = str(window_iks[loc_i])
                if strict_class2_mask:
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
                w = np.clip(sims[kept_arr], 0.0, None).astype(np.float32)
                top_sim = float(w[0])
                ana_cidx = rep_cand_idx[lo + kept_arr]

                afp_6930 = get_unpacked_fps(ana_cidx)
                inter = cfp_6930 @ afp_6930.T
                tan_6930 = inter / (cfp_6930.sum(1)[:, None] + afp_6930.sum(1)[None, :] - inter + 1e-9)
                w3 = (w ** 3.0)[None, :]
                ap_6930 = (tan_6930 * w3).max(1).astype(np.float32)
                a1_6930 = (tan_6930 * w[None, :]).max(1).astype(np.float32)
                best_tan_6930 = tan_6930.max(1).astype(np.float32)
                top_tan_6930 = tan_6930[:, 0].astype(np.float32)
                mean_tan_6930 = ((tan_6930 * w3).sum(1) / (w3.sum() + 1e-9)).astype(np.float32)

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

        # FPNet (2-model V20 baseline vs 4-model Phase 3 ensemble)
        mz_list = [m for m, _ in spectra_raw]
        in_list = [i for _, i in spectra_raw]
        ce_mean = float(np.mean(ces))
        logits_2 = fpnet_2.predict_logits([mz_list[0]], [in_list[0]], float(precs[0]), "[M+H]+", None, float(ces[0]), "positive")
        z_fpnet_2 = zscore((cfp_6930 @ logits_2.astype(np.float32)) / np.sqrt(np.maximum(cfp_6930.sum(1), 1.0)))

        logits_4 = fpnet_4.predict_logits(mz_list, in_list, float(precs[0]), "[M+H]+", None, ce_mean, "positive")
        raw_fpnet_4 = (cfp_6930 @ logits_4.astype(np.float32)).astype(np.float32)
        nrm_fpnet_4 = raw_fpnet_4 / np.sqrt(np.maximum(cfp_6930.sum(1), 1.0))
        z_fpnet_4 = zscore(nrm_fpnet_4)

        # MetFrag-Lite
        frag_scores = np.zeros(nc, dtype=np.float32)
        if len(Q_metfrag) > 0:
            for j_c, c_idx in enumerate(cands_idx):
                fm = frag_cache.get(int(c_idx))
                if fm is not None and len(fm) > 0:
                    best_f = 0.0
                    for mf_m, mf_i in Q_metfrag:
                        sv = explain_score_adduct(fm, mf_m, mf_i, "[M+H]+", tol=0.01)
                        if sv > best_f:
                            best_f = sv
                    frag_scores[j_c] = best_f
        z_frag = zscore(frag_scores)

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

        ap_comb = ap_6930 + ap_2048
        ap_comb_max = float(ap_comb.max()) if nc > 0 else 0.0
        s_dual_analog = (
            1.8 * ap_6930
            + 1.8 * ap_2048
            + 0.65 * mean_tan_6930
            + 0.35 * mean_tan_2048
            + min(ap_comb_max, 0.40) * zscore(ap_comb)
        ).astype(np.float32)

        cl_max = float(cand_lib.max()) if nc > 0 else 0.0
        ap_max = float(X_36[0, 7]) if nc > 0 else 0.0

        # Variant 1: V20 Baseline
        s_v20 = (3.0 * cand_lib + 2.0 * v20_old_ana + 0.20 * z_fpnet_2 + score_mass_noleak).astype(np.float32)
        if cl_max >= 0.85 and nc > 0:
            s_v20[int(np.argmax(cand_lib))] += 10.0

        # Exact Locked Phase 3 Scoring (lines 830-880 of phase3_ranker_evaluation.py)
        d_cubic = (2.8 * (cand_lib ** 3.0) + np.where(cand_lib >= 0.70, 2.5, 0.0)).astype(np.float32)
        if cl_max >= 0.85 and nc > 0:
            d_cubic[int(np.argmax(cand_lib))] += 12.0

        s_analog_comb = (s_dual_analog + 0.45 * v20_old_ana).astype(np.float32)
        w_fp_v20 = 0.65 if (cl_max < 0.50 and ap_max < 0.22) else 0.16
        s_v20_analog = (d_cubic + s_analog_comb + w_fp_v20 * z_fpnet_2 + score_mass_noleak).astype(np.float32)

        mr_4 = rank_norm(nrm_fpnet_4)
        top_agree = np.where((mr_4 < 0.25) & (X_36[:, 5] > 0.20), X_36[:, 5] * (1.0 - mr_4), 0.0).astype(np.float32)
        s_plus_fpnet = (
            d_cubic
            + s_analog_comb
            + (0.65 if (cl_max < 0.50 and ap_max < 0.22) else 0.22) * z_fpnet_2
            + (0.30 if (cl_max < 0.50 and ap_max < 0.22) else 0.14) * z_fpnet_4
            + 0.15 * top_agree
            + score_mass_noleak
        ).astype(np.float32)

        s_plus_metfrag = (s_plus_fpnet + 0.12 * z_frag + 0.18 * frag_scores).astype(np.float32)

        p_gbdt36 = np.mean([m.predict_proba(X_36)[:, 1] for m in models_36], axis=0).astype(np.float32)
        r_linear = 1.0 - rank_norm(s_plus_metfrag)
        r_gbdt = 1.0 - rank_norm(p_gbdt36)
        w_gbdt = float(np.clip(1.0 - 2.0 * cl_max, 0.0, 1.0))
        s_phase3 = (
            s_plus_metfrag
            + w_gbdt * (0.30 * zscore(p_gbdt36) + 0.30 * (0.65 * r_linear + 0.35 * r_gbdt))
        ).astype(np.float32)
        if cl_max >= 0.85 and nc > 0:
            s_phase3[int(np.argmax(cand_lib))] += 12.0

        return {
            "true_ik": mol_ik,
            "cands_idx": cands_idx,
            "V20": s_v20,
            "V20 + Analog": s_v20_analog,
            "+ FPNet": s_plus_fpnet,
            "+ MetFrag": s_plus_metfrag,
            "Full Phase 3": s_phase3,
        }

    print(f"\nEvaluating Locked Phase 3 across {len(layer_d_specs)} Fresh Layer D molecules (D1, D2, D_Mixed, D_MultiSpec_C2)...", flush=True)
    recs_d1 = []
    recs_d2 = []
    recs_d_ms = []

    for idx_m, (mol_ik, m_rows, all_mol_rows, m0, cands_idx) in enumerate(layer_d_specs):
        spectra_raw = []
        precs_list = []
        ces_list = []
        for r_row in m_rows:
            a, b = int(ref_off[r_row]), int(ref_off[r_row + 1])
            spectra_raw.append((ref_allmz[a:b], ref_allin[a:b]))
            precs_list.append(float(ref_precs[r_row]))
            ces_list.append(float(ref_ces[r_row]) if np.isfinite(ref_ces[r_row]) else 25.0)

        # D1: Single-spectrum Class-1 view (hide only the query spectrum row itself)
        r1 = evaluate_view(
            mol_ik=mol_ik,
            spectra_raw=[spectra_raw[0]],
            precs=np.array([precs_list[0]]),
            ces=np.array([ces_list[0]]),
            m0=m0,
            cands_idx=cands_idx,
            strict_class2_mask=False,
            exclude_row_ids={int(m_rows[0])},
        )
        recs_d1.append(r1)

        # D2: Single-spectrum Class-2 view (strictly mask all spectra of true molecule & tautomers; blind to false-positive library isomers)
        r2 = evaluate_view(
            mol_ik=mol_ik,
            spectra_raw=[spectra_raw[0]],
            precs=np.array([precs_list[0]]),
            ces=np.array([ces_list[0]]),
            m0=m0,
            cands_idx=cands_idx,
            strict_class2_mask=True,
            exclude_row_ids=all_mol_rows,
        )
        recs_d2.append(r2)

        # D_MultiSpec_C2: Multi-spectrum Class-2 view (2..5 spectra aggregated, all self/tautomer spectra masked)
        rms = evaluate_view(
            mol_ik=mol_ik,
            spectra_raw=spectra_raw,
            precs=np.array(precs_list),
            ces=np.array(ces_list),
            m0=m0,
            cands_idx=cands_idx,
            strict_class2_mask=True,
            exclude_row_ids=all_mol_rows,
        )
        recs_d_ms.append(rms)

        if (idx_m + 1) % 25 == 0 or (idx_m + 1) == len(layer_d_specs):
            print(f"  Processed {idx_m + 1}/{len(layer_d_specs)} Layer D molecules ({time.time() - t0:.1f}s)...", flush=True)

    recs_d_mixed = recs_d1 + recs_d2
    cohorts_d = {
        "D1_Class1": recs_d1,
        "D2_Class2_Single": recs_d2,
        "D_Mixed_Single": recs_d_mixed,
        "D3_MultiSpec_C2": recs_d_ms,
    }

    variants = [
        ("V20", False),
        ("V20 + Analog", False),
        ("+ FPNet", False),
        ("+ MetFrag", False),
        ("Full Phase 3", True),
    ]

    results_d = {}
    for v_name, use_sk in variants:
        results_d[v_name] = {}
        for c_name, subset in cohorts_d.items():
            results_d[v_name][c_name] = eval_cohort_metrics(
                subset, v_name, cand_iks, cand_smiles, use_scorer_key_dedup=use_sk
            )

    with open(sk_cache_path, "wb") as f:
        pickle.dump(dict(exp2._scorer_key_cache), f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n" + "=" * 118)
    print("  FRESH LAYER D CONFIRMATION SCORECARD (MRR@25 — ZERO TUNING, LOCKED PHASE 3)")
    print("=" * 118)
    print(f"{'Variant':<16} | {'D1 Class-1 (100)':>16} | {'D2 Class-2 (100)':>16} | {'D Mixed (200)':>14} | {'D3 MultiSpec C2 (100)':>21}")
    print("-" * 96)
    for v_name, _ in variants:
        r = results_d[v_name]
        print(
            f"{v_name:<16} | "
            f"{r['D1_Class1']['MRR@25']:>16.4f} | "
            f"{r['D2_Class2_Single']['MRR@25']:>16.4f} | "
            f"{r['D_Mixed_Single']['MRR@25']:>14.4f} | "
            f"{r['D3_MultiSpec_C2']['MRR@25']:>21.4f}"
        )

    for c_name, c_label in [
        ("D1_Class1", "Layer D1 — Fresh Unseen Class-1 Single-Spectrum (100 queries)"),
        ("D2_Class2_Single", "Layer D2 — Fresh Unseen Class-2 Single-Spectrum, Blind Unmasked (100 queries)"),
        ("D_Mixed_Single", "Layer D Mixed — Combined Single-Spectrum (200 queries = D1 + D2)"),
        ("D3_MultiSpec_C2", "Layer D3 — Fresh Unseen Multi-Spectrum Class-2 Molecules (100 molecules, 2..5 spectra/mol)"),
    ]:
        print(f"\n--- {c_label} ---")
        print(f"{'Variant':<16} | {'Recall@25':>9} | {'Recall@100':>10} | {'MRR@25':>8} | {'Hit@1':>8} | {'Hit@5':>8} | {'Hit@25':>8}")
        print("-" * 82)
        for v_name, _ in variants:
            m = results_d[v_name][c_name]
            print(
                f"{v_name:<16} | "
                f"{m['Recall@25']:>9.4f} | "
                f"{m['Recall@100']:>10.4f} | "
                f"{m['MRR@25']:>8.4f} | "
                f"{m['Hit@1']:>8.4f} | "
                f"{m['Hit@5']:>8.4f} | "
                f"{m['Hit@25']:>8.4f}"
            )

    out_json = ROOT / "artifacts/validation/layer_d_confirmation_results.json"
    clean_json = {
        v: {
            c: {k: val for k, val in m.items() if isinstance(val, (float, int))}
            for c, m in c_dict.items()
        }
        for v, c_dict in results_d.items()
    }
    with open(out_json, "w") as f:
        json.dump(clean_json, f, indent=2)
    print(f"\nSaved fresh Layer D confirmation report to {out_json} (total time: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
