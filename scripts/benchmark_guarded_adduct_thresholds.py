"""Controlled Experiment: Guarded Adduct Fallback Thresholds evaluated on MRR@25.

Evaluates activation thresholds T in [0, 1, 3, 5, 10, 99999]:
- T = 0: Pure Baseline (never fallback)
- T = 1: Fallback only when pool == 0
- T = 3: Fallback when pool < 3
- T = 5: Fallback when pool < 5
- T = 10: Fallback when pool < 10
- T = 99999: Blind multi-adduct (always fallback)

Measures:
- MRR@25
- Hit@1, Hit@5, Hit@25
- Candidate recall
- Pool size (Median, Mean, P95, Max)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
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
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from src.core.adducts import parse_adduct, neutral_mass
from src.core.candidate_retrieval import retrieve_candidates_union
from src.models.fpnet import FPNetEnsemble, score_candidates_fpnet


@njit(cache=True, fastmath=True)
def _clean_numba(mz, it, floor=0.002, topk=128):
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)

    thresh = mx * floor
    cnt = 0
    for i in range(n):
        if it[i] >= thresh:
            cnt += 1

    idx = np.empty(cnt, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thresh:
            idx[j] = i
            j += 1

    if cnt > topk:
        vals = np.empty(cnt, np.float32)
        for i in range(cnt):
            vals[i] = it[idx[i]]
        order = np.argsort(-vals)[:topk]
        idx = idx[order]
        cnt = topk

    out_mz = np.empty(cnt, np.float32)
    out_it = np.empty(cnt, np.float32)
    for i in range(cnt):
        out_mz[i] = mz[idx[i]]
        out_it[i] = it[idx[i]]

    s_order = np.argsort(out_mz)
    res_mz = np.empty(cnt, np.float32)
    res_it = np.empty(cnt, np.float32)
    for i in range(cnt):
        res_mz[i] = out_mz[s_order[i]]
        res_it[i] = out_it[s_order[i]]
    return res_mz, res_it


@njit(cache=True, fastmath=True)
def entropy_similarity_numba(m1, i1, m2, i2, tol=0.015):
    n1 = len(m1)
    n2 = len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0

    s1 = 0.0
    for i in range(n1):
        s1 += i1[i]
    s2 = 0.0
    for i in range(n2):
        s2 += i2[i]
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0

    p1 = np.empty(n1, np.float32)
    for i in range(n1):
        p1[i] = i1[i] / s1
    p2 = np.empty(n2, np.float32)
    for i in range(n2):
        p2[i] = i2[i] / s2

    S_A = 0.0
    for i in range(n1):
        p = p1[i]
        if p > 1e-12:
            S_A -= p * math.log(p)

    S_B = 0.0
    for i in range(n2):
        p = p2[i]
        if p > 1e-12:
            S_B -= p * math.log(p)

    S_AB = 0.0
    p1_idx = 0
    p2_idx = 0
    while p1_idx < n1 and p2_idx < n2:
        diff = m1[p1_idx] - m2[p2_idx]
        if abs(diff) <= tol:
            pm = (p1[p1_idx] + p2[p2_idx]) * 0.5
            if pm > 1e-12:
                S_AB -= pm * math.log(pm)
            p1_idx += 1
            p2_idx += 1
        elif diff < 0:
            pm = 0.5 * p1[p1_idx]
            if pm > 1e-12:
                S_AB -= pm * math.log(pm)
            p1_idx += 1
        else:
            pm = 0.5 * p2[p2_idx]
            if pm > 1e-12:
                S_AB -= pm * math.log(pm)
            p2_idx += 1

    while p1_idx < n1:
        pm = 0.5 * p1[p1_idx]
        if pm > 1e-12:
            S_AB -= pm * math.log(pm)
        p1_idx += 1
    while p2_idx < n2:
        pm = 0.5 * p2[p2_idx]
        if pm > 1e-12:
            S_AB -= pm * math.log(pm)
        p2_idx += 1

    sim = 1.0 - (2.0 * S_AB - S_A - S_B) / 1.3862943611198906
    return max(0.0, min(1.0, sim))


@njit(cache=True, fastmath=True)
def entropy_sim_shift_numba(qmz, qp, cmz, cp, tol=0.015, shift=0.0):
    a = entropy_similarity_numba(qmz, qp, cmz, cp, tol)
    if abs(shift) < 0.005:
        return a
    sm = np.empty(len(cmz), np.float32)
    for i in range(len(cmz)):
        sm[i] = cmz[i] + shift
    b = entropy_similarity_numba(qmz, qp, sm, cp, tol)
    return a if a > b else b


@njit(cache=True, fastmath=True, parallel=True)
def search_direct_numba(qmz, qp, cands, off, allmz, allin, tol=0.015):
    out = np.zeros(len(cands), np.float32)
    for k in prange(len(cands)):
        c = cands[k]
        a = off[c]
        b = off[c + 1]
        if b <= a:
            continue
        cm, cp = _clean_numba(allmz[a:b], allin[a:b], 0.002, 128)
        if len(cm) == 0:
            continue
        out[k] = entropy_similarity_numba(qmz, qp, cm, cp, tol)
    return out


@njit(cache=True, fastmath=True, parallel=True)
def search_shift_numba(qmz, qp, cands, off, allmz, allin, shifts, tol=0.015):
    out = np.zeros(len(cands), np.float32)
    for k in prange(len(cands)):
        c = cands[k]
        a = off[c]
        b = off[c + 1]
        if b <= a:
            continue
        cm, cp = _clean_numba(allmz[a:b], allin[a:b], 0.002, 128)
        if len(cm) == 0:
            continue
        out[k] = entropy_sim_shift_numba(qmz, qp, cm, cp, tol, shifts[k])
    return out


def _z(x):
    s = float(np.std(x))
    if s > 1e-9:
        return (x - float(np.mean(x))) / s
    return np.zeros_like(x, dtype=np.float32)


def main():
    print("=" * 80)
    print("  CONTROLLED EXPERIMENT: GUARDED ADDUCT FALLBACK THRESHOLDS ON MRR@25")
    print("=" * 80)

    # 1. Load candidate universe
    cand_path = ROOT / "artifacts/v3_clean/candidate_union.parquet"
    print("Loading candidate catalog...", flush=True)
    df_cands = pq.read_table(cand_path, columns=["inchikey14", "canonical_smiles", "exact_mass", "source"]).to_pandas()
    cand_iks = df_cands["inchikey14"].to_numpy()
    cand_smiles = df_cands["canonical_smiles"].to_numpy()
    cand_masses = df_cands["exact_mass"].to_numpy(dtype=np.float64)
    cand_sources = df_cands["source"].to_numpy()
    cand_k2i = {k: i for i, k in enumerate(cand_iks)}
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # 2. Load Reference Library
    print("Loading Clean Reference Library...", flush=True)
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

    # Analog library representative index
    n_peaks_arr = np.diff(ref_off)
    rep_dict = {}
    for i in range(len(ref_iks)):
        ik = ref_iks[i]
        if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
            rep_dict[ik] = i
    rep_indices = np.array(sorted(rep_dict.values()), dtype=np.int64)
    rep_nms = ref_nms[rep_indices]
    rep_iks = ref_iks[rep_indices]
    rep_ces = ref_ces[rep_indices]
    o_rep = np.argsort(rep_nms)
    rep_indices = rep_indices[o_rep]
    rep_nms = rep_nms[o_rep]
    rep_iks = rep_iks[o_rep]
    rep_ces = rep_ces[o_rep]
    rep_fp_indices = np.array([cand_k2i.get(k, -1) for k in rep_iks], dtype=np.int32)

    # 3. Load FPNet ensemble
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=device,
    )
    bits = np.load(ROOT / "external_candidates/fp_bits.npy")
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    mfpgen3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rdkgen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)

    cand_fp6930_cache: dict[str, np.ndarray] = {}

    def get_candidate_6930_fp(smi: str) -> np.ndarray:
        if smi in cand_fp6930_cache:
            return cand_fp6930_cache[smi]
        m = Chem.MolFromSmiles(smi)
        if not m:
            fp_6930 = np.zeros(len(bits), dtype=np.float32)
        else:
            v1 = np.asarray(mfpgen.GetFingerprint(m), dtype=np.uint8)
            v2 = np.asarray(mfpgen3.GetFingerprint(m), dtype=np.uint8)
            v3 = np.asarray(rdkgen.GetFingerprint(m), dtype=np.uint8)
            v4 = np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            full = np.concatenate([v1, v2, v3, v4])
            fp_6930 = full[bits].astype(np.float32)
        cand_fp6930_cache[smi] = fp_6930
        return fp_6930

    # 4. Extract 50 novel GNPS queries (the exact verified zero-overlap cohort)
    df_gnps = pq.read_table(ROOT / "artifacts/external/gnps_spectra.parquet").to_pandas()
    train_ref_path = ROOT / "artifacts/v3_clean/clean_reference_library.parquet"
    train_iks = set(pq.read_table(train_ref_path, columns=["inchikey14"]).to_pandas()["inchikey14"].unique())

    gnps_evaluated = []
    for _, row in df_gnps.iterrows():
        smi = row["canonical_smiles"]
        if not smi or pd.isna(smi):
            continue
        m = Chem.MolFromSmiles(smi)
        if not m:
            continue
        ik_full = Chem.MolToInchiKey(m)
        if not ik_full or len(ik_full) < 14:
            continue
        ik = ik_full[:14]
        if ik in train_iks or ik not in cand_k2i:
            continue
        p_mz = float(row["precursor_mz"])
        adduct = str(row.get("precursor_type", "[M+H]+"))
        if not adduct or adduct == "None" or adduct not in ["[M+H]+", "[M-H]-"]:
            adduct = "[M+H]+" if row.get("ion_mode", "P") == "P" else "[M-H]-"
        m0 = neutral_mass(p_mz, adduct)
        if m0 is None or not np.isfinite(m0) or m0 <= 0:
            m0 = p_mz - 1.007825
        q_mzs = np.asarray(row["peaks_mz"], dtype=np.float32)
        q_ints = np.asarray(row["peaks_intensity"], dtype=np.float32)
        if len(q_mzs) == 0:
            continue
        ce_val = float(row["collision_energy"]) if pd.notna(row.get("collision_energy")) and float(row["collision_energy"]) > 0 else 25.0
        mode_str = "positive" if row.get("ion_mode", "P") == "P" else "negative"

        gnps_evaluated.append({
            "ik": ik, "smi": smi, "p_mz": p_mz, "adduct": adduct, "m0": m0,
            "q_mzs": q_mzs, "q_ints": q_ints, "ce_val": ce_val, "mode_str": mode_str,
        })
        if len(gnps_evaluated) >= 100:
            break

    print(f"Isolated {len(gnps_evaluated)} evaluation queries. Precomputing query representations...", flush=True)

    # 5. Precompute per-query spectral features
    precomputed_queries = []
    for q in gnps_evaluated:
        qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
        precomputed_queries.append({
            "ik": q["ik"],
            "target_idx": cand_k2i[q["ik"]],
            "p_mz": q["p_mz"],
            "m0": q["m0"],
            "adduct": q["adduct"],
            "ce_val": q["ce_val"],
            "mode_str": q["mode_str"],
            "qm": qm,
            "qp": qp,
            "z_logits": z_logits,
        })

    # 6. Evaluate Guarded Thresholds T in [0, 1, 3, 5, 10, 99999]
    thresholds = [0, 1, 3, 5, 10, 99999]
    results = []

    print("\n" + "=" * 90)
    print(f"{'Threshold T':<15} | {'MRR@25':<8} | {'Hit@1':<7} | {'Hit@5':<7} | {'Hit@25':<7} | {'Recall':<7} | {'Median Pool':<12} | {'Mean Pool':<10}")
    print("-" * 90)

    for T in thresholds:
        ranks = []
        pools = []
        recall_hits = 0

        for q in precomputed_queries:
            p_mz = q["p_mz"]
            m0 = q["m0"]
            target_idx = q["target_idx"]
            mode_str = q["mode_str"]

            # Primary retrieval
            primary_cands = set(retrieve_candidates_union(m0, cand_masses, precursor_mz=p_mz))

            # Guarded fallback check
            if len(primary_cands) < T:
                # Add secondary adduct hypotheses
                if mode_str == "positive":
                    sec_adducts = ["[M+Na]+", "[M+NH4]+"]
                else:
                    sec_adducts = ["[M+CH2O2-H]-"]
                for add in sec_adducts:
                    m_sec = neutral_mass(p_mz, add)
                    if m_sec and m_sec > 0:
                        primary_cands.update(retrieve_candidates_union(m_sec, cand_masses, precursor_mz=p_mz))

            cands_idx = np.array(sorted(primary_cands), dtype=np.int64)
            n_cands = len(cands_idx)
            pools.append(n_cands)

            if target_idx in primary_cands:
                recall_hits += 1
                true_pos = int(np.where(cands_idx == target_idx)[0][0])
            else:
                true_pos = -1

            # Score candidates with Calibrated Soft Fusion (W_FPNET = 0.10)
            if n_cands == 0 or true_pos < 0:
                ranks.append(999999)
                continue

            # Mass error
            c_masses = cand_masses[cands_idx]
            ppm_errors = np.abs(c_masses - m0) / m0 * 1e6
            cand_srcs = cand_sources[cands_idx]
            source_priors = (cand_srcs == "TRAIN").astype(np.float32) * 0.05 + (cand_srcs == "COCONUT").astype(np.float32) * 0.02

            # Direct
            tol_dir = m0 * 20.0 / 1e6
            lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            dir_cands = ref_order[lo_dir:hi_dir]
            direct_hits = {}
            if len(dir_cands) > 0 and len(q["qm"]) > 0:
                sims_dir = search_direct_numba(q["qm"], q["qp"], dir_cands, ref_off, ref_allmz, ref_allin, tol=0.015)
                for c_idx, s in zip(dir_cands, sims_dir):
                    ik_match = ref_iks[c_idx]
                    if s > direct_hits.get(ik_match, -1.0):
                        direct_hits[ik_match] = float(s)

            pool_iks = cand_iks[cands_idx]
            direct_sim = np.zeros(n_cands, dtype=np.float32)
            for i_loc, ik_c in enumerate(pool_iks):
                if ik_c in direct_hits:
                    direct_sim[i_loc] = direct_hits[ik_c]

            # Analog
            lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
            hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
            analog_cands = rep_indices[lo_rep:hi_rep]
            s_analog = np.zeros(n_cands, dtype=np.float32)
            if len(analog_cands) > 0 and len(q["qm"]) > 0:
                shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
                shift_sims = search_shift_numba(q["qm"], q["qp"], analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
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

                    for afp_idx, aw in zip(top_fp_idx, analog_weights):
                        if afp_idx >= 0 and aw > 0:
                            a_fp = cand_fps[afp_idx]
                            inter = np.bitwise_and(cand_pool_fps, a_fp)
                            inter_c = popcount_lut[inter].sum(axis=-1)
                            a_count = popcount_lut[a_fp].sum()
                            union_c = cs_counts + a_count - inter_c
                            tan = np.where(union_c > 0, inter_c / union_c, 0.0)
                            contrib = (tan * aw).astype(np.float32)
                            s_analog = np.maximum(s_analog, contrib)

            # FPNet
            cand_smis = cand_smiles[cands_idx]
            pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in cand_smis])
            score_fpnet_raw = score_candidates_fpnet(pool_6930_fps, q["z_logits"], normalize=True)
            # Clipped z-score (Scheme 2 from Phase C)
            raw_mu = float(np.mean(score_fpnet_raw))
            raw_sig = max(float(np.std(score_fpnet_raw)), 0.5)
            z_fp = np.clip((score_fpnet_raw - raw_mu) / raw_sig, -2.5, 2.5)

            # Calibrated Continuous Fusion
            d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)
            score_total = -ppm_errors / 100.0 + source_priors + d_gated + 1.5 * s_analog + 0.10 * z_fp

            rank = int(np.sum(score_total > score_total[true_pos])) + 1
            ranks.append(rank)

        # Compute metrics
        rrs = [1.0 / r if r <= 25 else 0.0 for r in ranks]
        mrr = float(np.mean(rrs))
        h1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks]) * 100.0)
        h5 = float(np.mean([1.0 if r <= 5 else 0.0 for r in ranks]) * 100.0)
        h25 = float(np.mean([1.0 if r <= 25 else 0.0 for r in ranks]) * 100.0)
        rec = float(recall_hits / len(precomputed_queries) * 100.0)
        med_p = float(np.median(pools))
        mean_p = float(np.mean(pools))

        label = f"T = {T}" if T != 99999 else "Blind Multi"
        if T == 0:
            label += " (Base)"
        print(f"{label:<15} | {mrr:6.4f}   | {h1:5.1f}%  | {h5:5.1f}%  | {h25:5.1f}%  | {rec:5.1f}%  | {med_p:8.1f}     | {mean_p:8.1f}")
        results.append({
            "threshold": T,
            "mrr25": mrr,
            "hit1": h1,
            "hit5": h5,
            "hit25": h25,
            "recall": rec,
            "median_pool": med_p,
            "mean_pool": mean_p,
        })

    out_file = ROOT / "artifacts/v3_clean/guarded_adduct_threshold_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved threshold benchmark results to {out_file}")


if __name__ == "__main__":
    main()
