"""Large-Scale Leak-Free Validation of MetFrag-Lite on 450 Clean-v4 Benchmark Queries + 50 GNPS.

Measures:
- Candidate Recall and Median Candidate Pool Size at 8.5 ppm
- Runtime Profiling: ms / candidate and seconds / query
- Systematic w_frag sweep across [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
- Stratification: Clean-v4 Overall (N=450), C1 (Library Match), C2 (Database Known), C3 (Novel Scaffolds), External GNPS (N=50)
- Metrics: MRR@25, Hit@1, Hit@5, Hit@25
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from multiprocessing import Pool as MPool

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

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble, score_candidates_fpnet

# -----------------------------------------------------------------------------
# MetFrag-Lite Fragmentation Engine
# -----------------------------------------------------------------------------
AMU = {'C': 12.0, 'H': 1.00782503207, 'N': 14.0030740048, 'O': 15.9949146196, 'P': 30.97376163,
       'S': 31.97207100, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473,
       'Na': 22.9897692809, 'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213}
H = AMU['H']
E = 0.00054857990
PROTON = H - E
FORMATE = 12.0 + 2*H + 2*15.9949146
NH4 = 14.003074 + 4*H

CARRIERS = {
    "[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, NH4 - E), "[M+Na]+": (PROTON, AMU['Na'] - E), "[M+K]+": (PROTON, AMU['K'] - E),
    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),
    "[M+Cl]-": (-PROTON, AMU['Cl'] + E),
}

def mol_graph(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    n = m.GetNumAtoms()
    w = np.zeros(n, dtype=np.float64)
    for a in m.GetAtoms():
        w[a.GetIdx()] = AMU.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * H
    if (w == 0).any(): return None
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return w, bonds, n

def _components(n: int, bonds: list, drop: set):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(bonds):
        if i in drop: continue
        adj[a].append(b); adj[b].append(a)
    seen = np.zeros(n, bool); comps = []
    for s in range(n):
        if seen[s]: continue
        stack = [s]; seen[s] = True; cur = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]: seen[v] = True; stack.append(v); cur.append(v)
        comps.append(cur)
    return comps

def fragment_masses_single(smi: str, max_breaks: int = 2, max_bonds: int = 34) -> np.ndarray:
    try:
        g = mol_graph(smi)
        if g is None: return np.zeros(0, dtype=np.float64)
        w, bonds, n = g
        nb = len(bonds)
        if nb == 0 or nb > max_bonds: return np.array([float(w.sum())], dtype=np.float64)
        out = {float(w.sum())}
        for i in range(nb):
            for c in _components(n, bonds, {i}):
                out.add(float(w[c].sum()))
        if max_breaks >= 2:
            for i in range(nb):
                for j in range(i + 1, nb):
                    for c in _components(n, bonds, {i, j}):
                        out.add(float(w[c].sum()))
        return np.array(sorted(out), dtype=np.float64)
    except Exception:
        return np.zeros(0, dtype=np.float64)

def explain_score_adduct(frag_mass: np.ndarray, peak_mz: np.ndarray, peak_int: np.ndarray, adduct: str, tol: float = 0.015) -> float:
    if len(frag_mass) == 0 or len(peak_mz) == 0: return 0.0
    car = CARRIERS.get(adduct, (PROTON,) if "+" in adduct[-2:] else (-PROTON,))
    ion = np.sort(np.concatenate([frag_mass + dh * H + c for dh in (-2, -1, 0, 1, 2) for c in car]))
    w = np.sqrt(np.asarray(peak_int, dtype=np.float64)); tot = float(w.sum())
    if tot <= 0: return 0.0
    idx = np.searchsorted(ion, peak_mz)
    ok = np.zeros(len(peak_mz), bool)
    for off in (-1, 0):
        k = np.clip(idx + off, 0, len(ion) - 1)
        ok |= np.abs(ion[k] - peak_mz) <= tol
    return float(w[ok].sum() / tot)


# -----------------------------------------------------------------------------
# Fast Numba Spectral Kernels
# -----------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _clean_numba(mz, it, floor=0.002, topk=128):
    n = len(mz)
    if n == 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx: mx = it[i]
    if mx <= 0: return np.empty(0, np.float32), np.empty(0, np.float32)
    thresh = mx * floor; cnt = 0
    for i in range(n):
        if it[i] >= thresh: cnt += 1
    idx = np.empty(cnt, np.int64); j = 0
    for i in range(n):
        if it[i] >= thresh: idx[j] = i; j += 1
    if cnt > topk:
        vals = np.empty(cnt, np.float32)
        for i in range(cnt): vals[i] = it[idx[i]]
        order = np.argsort(-vals)[:topk]
        idx = idx[order]; cnt = topk
    out_mz = np.empty(cnt, np.float32); out_it = np.empty(cnt, np.float32)
    for i in range(cnt): out_mz[i] = mz[idx[i]]; out_it[i] = it[idx[i]]
    s_order = np.argsort(out_mz)
    res_mz = np.empty(cnt, np.float32); res_it = np.empty(cnt, np.float32)
    for i in range(cnt): res_mz[i] = out_mz[s_order[i]]; res_it[i] = out_it[s_order[i]]
    return res_mz, res_it

@njit(cache=True, fastmath=True)
def entropy_similarity_numba(m1, i1, m2, i2, tol=0.015):
    n1 = len(m1); n2 = len(m2)
    if n1 == 0 or n2 == 0: return 0.0
    s1 = 0.0
    for i in range(n1): s1 += i1[i]
    s2 = 0.0
    for i in range(n2): s2 += i2[i]
    if s1 <= 0.0 or s2 <= 0.0: return 0.0
    p1 = np.empty(n1, np.float32)
    for i in range(n1): p1[i] = i1[i] / s1
    p2 = np.empty(n2, np.float32)
    for i in range(n2): p2[i] = i2[i] / s2
    S_A = 0.0
    for i in range(n1):
        if p1[i] > 1e-12: S_A -= p1[i] * math.log(p1[i])
    S_B = 0.0
    for i in range(n2):
        if p2[i] > 1e-12: S_B -= p2[i] * math.log(p2[i])
    S_AB = 0.0; p1_idx = 0; p2_idx = 0
    while p1_idx < n1 and p2_idx < n2:
        diff = m1[p1_idx] - m2[p2_idx]
        if abs(diff) <= tol:
            pm = (p1[p1_idx] + p2[p2_idx]) * 0.5
            if pm > 1e-12: S_AB -= pm * math.log(pm)
            p1_idx += 1; p2_idx += 1
        elif diff < 0:
            pm = 0.5 * p1[p1_idx]
            if pm > 1e-12: S_AB -= pm * math.log(pm)
            p1_idx += 1
        else:
            pm = 0.5 * p2[p2_idx]
            if pm > 1e-12: S_AB -= pm * math.log(pm)
            p2_idx += 1
    while p1_idx < n1:
        pm = 0.5 * p1[p1_idx]
        if pm > 1e-12: S_AB -= pm * math.log(pm)
        p1_idx += 1
    while p2_idx < n2:
        pm = 0.5 * p2[p2_idx]
        if pm > 1e-12: S_AB -= pm * math.log(pm)
        p2_idx += 1
    sim = 1.0 - (2.0 * S_AB - S_A - S_B) / 1.3862943611198906
    return max(0.0, min(1.0, sim))

@njit(cache=True, fastmath=True, parallel=True)
def search_direct_numba(qmz, qp, cands, off, allmz, allin, tol=0.015):
    out = np.zeros(len(cands), np.float32)
    for k in prange(len(cands)):
        c = cands[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean_numba(allmz[a:b], allin[a:b], 0.002, 128)
        if len(cm) == 0: continue
        out[k] = entropy_similarity_numba(qmz, qp, cm, cp, tol)
    return out

@njit(cache=True, fastmath=True, parallel=True)
def search_shift_numba(qmz, qp, cands, off, allmz, allin, shifts, tol=0.015):
    out = np.zeros(len(cands), np.float32)
    for k in prange(len(cands)):
        c = cands[k]; a = off[c]; b = off[c + 1]
        if b <= a: continue
        cm, cp = _clean_numba(allmz[a:b], allin[a:b], 0.002, 128)
        if len(cm) == 0: continue
        shift = shifts[k]
        sim_dir = entropy_similarity_numba(qmz, qp, cm, cp, tol)
        if abs(shift) < 0.005:
            out[k] = sim_dir
            continue
        sm = np.empty(len(cm), np.float32)
        for i in range(len(cm)): sm[i] = cm[i] + shift
        sim_shift = entropy_similarity_numba(qmz, qp, sm, cp, tol)
        out[k] = sim_dir if sim_dir > sim_shift else sim_shift
    return out


def main():
    print("=" * 95)
    print("  RIGOROUS SCIENTIFIC VALIDATION: METFRAG-LITE ON 450 CLEAN QUERIES + 50 GNPS")
    print("  Testing V20 Baseline vs + MetFrag-Lite Across w_frag in [0.0 ... 2.0]")
    print("=" * 95, flush=True)

    t0 = time.time()

    # 1. Load Candidate Library
    cand_path = ROOT / "artifacts/v3_clean/candidate_union.parquet"
    print(f"[1/5] Loading candidates from {cand_path}...", flush=True)
    df_cand = pq.read_table(cand_path, columns=["inchikey14", "canonical_smiles", "exact_mass", "source"]).to_pandas()
    cand_iks = df_cand["inchikey14"].values
    cand_smiles = df_cand["canonical_smiles"].values
    cand_masses = df_cand["exact_mass"].values.astype(np.float64)
    cand_sources = df_cand["source"].values
    cand_k2i = {k: i for i, k in enumerate(cand_iks)}
    print(f"      Loaded {len(cand_iks):,} candidates in {time.time()-t0:.1f}s.")

    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # 2. Load Clean Reference Library
    print("[2/5] Loading Clean Reference Library...", flush=True)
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

    # Build Representative Analog Library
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
    print(f"      Index built: {len(rep_indices):,} scaffold spectra.")

    # 3. Load Neural FPNet Ensemble
    print("[3/5] Loading Neural FPNet Ensemble...", flush=True)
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
        if smi in cand_fp6930_cache: return cand_fp6930_cache[smi]
        m = Chem.MolFromSmiles(smi)
        if not m:
            fp_6930 = np.zeros(len(bits), dtype=np.float32)
        else:
            v1 = np.asarray(mfpgen.GetFingerprint(m), dtype=np.uint8)
            v2 = np.asarray(mfpgen3.GetFingerprint(m), dtype=np.uint8)
            v3 = np.asarray(rdkgen.GetFingerprint(m), dtype=np.uint8)
            v4 = np.asarray(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
            fp_6930 = np.concatenate([v1, v2, v3, v4])[bits].astype(np.float32)
        cand_fp6930_cache[smi] = fp_6930
        return fp_6930

    # 4. Load 450 Clean-v4 Benchmark Queries with Group Stratification
    print("[4/5] Loading 450 Clean-v4 Benchmark Queries...", flush=True)
    df_bm = pq.read_table(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet").to_pandas()
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)

    c1_set = set(split_data.get("c1_inchikey14", []))
    c2_set = set(split_data.get("c2_inchikey14", []))
    c3_set = set(split_data.get("c3_inchikey14", []))

    eval_queries = []
    clean_recalls = []
    clean_pool_sizes = []

    for _, row in df_bm.iterrows():
        p_mz = float(row["observed_precursor_mz"])
        adduct = str(row["observed_adduct"])
        ik = str(row["true_inchikey14"])
        m0 = neutral_mass(p_mz, adduct)
        if m0 is None or not np.isfinite(m0) or m0 <= 0:
            m0 = p_mz - 1.007825

        # Window: strict 8.5 ppm baseline
        tol = m0 * (8.5 / 1e6)
        lo = int(np.searchsorted(cand_masses, m0 - tol, side="left"))
        hi = int(np.searchsorted(cand_masses, m0 + tol, side="right"))
        cands_idx = np.arange(lo, hi, dtype=np.int64)
        if len(cands_idx) == 0:
            tol_fb = m0 * (30.0 / 1e6)
            lo = int(np.searchsorted(cand_masses, m0 - tol_fb, side="left"))
            hi = int(np.searchsorted(cand_masses, m0 + tol_fb, side="right"))
            cands_idx = np.arange(lo, hi, dtype=np.int64)

        target_in_cand = (ik in cand_k2i) and (cand_k2i[ik] in cands_idx)
        clean_recalls.append(1.0 if target_in_cand else 0.0)
        clean_pool_sizes.append(len(cands_idx))

        if len(cands_idx) == 0:
            continue

        cohort = "C1" if ik in c1_set else ("C2" if ik in c2_set else "C3")
        q_mzs = np.asarray(row["observed_ms2_mzs"], dtype=np.float32)
        q_ints = np.asarray(row["observed_ms2_intensities"], dtype=np.float32)
        ce_val = float(row["observed_collision_energy"]) if pd.notna(row["observed_collision_energy"]) else 25.0
        mode_str = str(row["observed_ionization_mode"]).lower()

        eval_queries.append({
            "dataset": "Clean-v4",
            "query_id": row["query_id"],
            "cohort": cohort,
            "ik": ik,
            "p_mz": p_mz,
            "adduct": adduct,
            "m0": m0,
            "q_mzs": q_mzs,
            "q_ints": q_ints,
            "ce_val": ce_val,
            "mode_str": mode_str,
            "cands_idx": cands_idx
        })

    print(f"      Clean-v4 (N=450): Candidate Recall = {np.mean(clean_recalls)*100:.2f}%, Median Candidate Count = {np.median(clean_pool_sizes):.1f}")

    # 5. Load 50 External GNPS Zero-Overlap Queries
    print("[5/5] Loading 50 External GNPS Zero-Overlap Queries...", flush=True)
    df_gnps = pq.read_table(ROOT / "artifacts/external/gnps_spectra.parquet").to_pandas()
    train_ref_path = ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet"
    train_iks = set(pq.read_table(train_ref_path, columns=["inchikey14"]).to_pandas()["inchikey14"].unique())

    gnps_evaluated = []
    gnps_recalls = []
    gnps_pool_sizes = []

    for _, row in df_gnps.iterrows():
        smi = row["canonical_smiles"]
        if not smi or pd.isna(smi): continue
        m = Chem.MolFromSmiles(smi)
        if not m: continue
        ik_full = Chem.MolToInchiKey(m)
        if not ik_full or len(ik_full) < 14: continue
        ik = ik_full[:14]

        # Zero overlap with train/reference library
        if ik in train_iks or ik not in cand_k2i: continue

        p_mz = float(row["precursor_mz"])
        adduct = str(row.get("precursor_type", "[M+H]+"))
        if not adduct or adduct == "None" or adduct not in ["[M+H]+", "[M-H]-"]:
            adduct = "[M+H]+" if row.get("ion_mode", "P") == "P" else "[M-H]-"

        m0 = neutral_mass(p_mz, adduct)
        if m0 is None or not np.isfinite(m0) or m0 <= 0:
            m0 = p_mz - 1.007825

        true_m = float(Descriptors.ExactMolWt(m))
        if abs(m0 - true_m) > 0.05: continue

        tol = m0 * (8.5 / 1e6)
        lo = int(np.searchsorted(cand_masses, m0 - tol, side="left"))
        hi = int(np.searchsorted(cand_masses, m0 + tol, side="right"))
        cands_idx = np.arange(lo, hi, dtype=np.int64)
        if len(cands_idx) == 0:
            tol_fb = m0 * (30.0 / 1e6)
            lo = int(np.searchsorted(cand_masses, m0 - tol_fb, side="left"))
            hi = int(np.searchsorted(cand_masses, m0 + tol_fb, side="right"))
            cands_idx = np.arange(lo, hi, dtype=np.int64)

        target_in_cand = (cand_k2i[ik] in cands_idx)
        gnps_recalls.append(1.0 if target_in_cand else 0.0)
        gnps_pool_sizes.append(len(cands_idx))

        if len(cands_idx) == 0: continue

        q_mzs = np.asarray(row["peaks_mz"], dtype=np.float32)
        q_ints = np.asarray(row["peaks_intensity"], dtype=np.float32)
        if len(q_mzs) == 0: continue

        ce_val = float(row["collision_energy"]) if pd.notna(row.get("collision_energy")) and float(row["collision_energy"]) > 0 else 25.0
        mode_str = "positive" if row.get("ion_mode", "P") == "P" else "negative"

        gnps_evaluated.append({
            "dataset": "GNPS",
            "query_id": f"GNPS_{len(gnps_evaluated)}",
            "cohort": "GNPS",
            "ik": ik,
            "p_mz": p_mz,
            "adduct": adduct,
            "m0": m0,
            "q_mzs": q_mzs,
            "q_ints": q_ints,
            "ce_val": ce_val,
            "mode_str": mode_str,
            "cands_idx": cands_idx
        })
        if len(gnps_evaluated) >= 50:
            break

    print(f"      GNPS (N={len(gnps_evaluated)}): Candidate Recall = {np.mean(gnps_recalls)*100:.2f}%, Median Candidate Count = {np.median(gnps_pool_sizes):.1f}")

    all_queries = eval_queries + gnps_evaluated
    print(f"\nTotal queries assembled for evaluation: {len(all_queries)} ({len(eval_queries)} Clean-v4 + {len(gnps_evaluated)} GNPS).")

    # 6. Precompute MetFrag Fragment Masses in Parallel
    print("\nPrecomputing MetFrag fragment masses across unique candidates in pool...", flush=True)
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    unique_smiles = [cand_smiles[idx] for idx in all_needed_cand_idx]
    print(f"Unique candidate structures to fragment: {len(unique_smiles):,}...", flush=True)

    t_frag_start = time.time()
    with MPool(4) as p:
        all_frag_masses = p.map(fragment_masses_single, unique_smiles, chunksize=64)
    frag_map = dict(zip(all_needed_cand_idx.tolist(), all_frag_masses))
    t_frag_end = time.time()
    ms_cand = ((t_frag_end - t_frag_start) / len(unique_smiles)) * 1000.0
    print(f"Fragment precomputation completed in {t_frag_end - t_frag_start:.2f}s ({ms_cand:.3f} ms/candidate)!\n")

    # 7. Evaluate All Channels for All Queries
    print("Computing channels and scores for all queries...", flush=True)
    records = []
    t_channels_start = time.time()

    for i_q, q in enumerate(all_queries):
        ik = q["ik"]
        m0 = q["m0"]
        p_mz = q["p_mz"]
        ce_val = q["ce_val"]
        mode_str = q["mode_str"]
        cands_idx = q["cands_idx"]
        adduct = q["adduct"]
        n_cands = len(cands_idx)
        pool_iks = cand_iks[cands_idx]
        pool_smis = cand_smiles[cands_idx]

        target_idx = cand_k2i.get(ik, -1)
        if target_idx in cands_idx:
            true_pos = int(np.where(cands_idx == target_idx)[0][0])
        else:
            true_pos = -1

        qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)

        # 1. Mass error & source priors
        c_masses = cand_masses[cands_idx]
        ppm_errors = np.abs(c_masses - m0) / m0 * 1e6
        cand_srcs = cand_sources[cands_idx]
        source_priors = (cand_srcs == "TRAIN").astype(np.float32) * 0.05 + (cand_srcs == "COCONUT").astype(np.float32) * 0.02
        score_mass = -ppm_errors / 100.0 + source_priors

        # 2. Direct spectral match
        tol_dir = m0 * 20.0 / 1e6
        lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
        hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
        dir_cands = ref_order[lo_dir:hi_dir]
        direct_hits = {}
        if len(dir_cands) > 0 and len(qm) > 0:
            sims_dir = search_direct_numba(qm, qp, dir_cands, ref_off, ref_allmz, ref_allin, tol=0.015)
            for c_idx, s in zip(dir_cands, sims_dir):
                ik_match = ref_iks[c_idx]
                if s > direct_hits.get(ik_match, -1.0):
                    direct_hits[ik_match] = float(s)
        direct_sim = np.zeros(n_cands, dtype=np.float32)
        for i_loc, ik_c in enumerate(pool_iks):
            if ik_c in direct_hits: direct_sim[i_loc] = direct_hits[ik_c]
        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # 3. Analog spectral match
        lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
        hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
        analog_cands = rep_indices[lo_rep:hi_rep]
        s_analog = np.zeros(n_cands, dtype=np.float32)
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
                ce_weights = np.exp(-np.abs(ce_val - top_ces) / 20.0)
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
                        s_analog = np.maximum(s_analog, (tan * aw).astype(np.float32))

        # 4. FPNet Bayes Score
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], p_mz, adduct, None, ce_val, mode_str)
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        score_fpnet_raw = score_candidates_fpnet(pool_6930_fps, z_logits, normalize=True)
        s_std = float(np.std(score_fpnet_raw))
        z_fpnet = (score_fpnet_raw - float(np.mean(score_fpnet_raw))) / s_std if s_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # Baseline V20 score:
        score_base = score_mass + d_gated + 1.5 * s_analog + 1.20 * z_fpnet
        if float(direct_sim.max()) >= 0.85:
            score_base[int(np.argmax(direct_sim))] += 10.0

        # 5. MetFrag-Lite Fragmentation Explainability Channel
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_map[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], adduct, tol=0.015)
        
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        records.append({
            "dataset": q["dataset"],
            "cohort": q["cohort"],
            "true_pos": true_pos,
            "score_base": score_base,
            "frag_scores": frag_scores,
            "z_frag": z_frag,
            "n_cands": n_cands
        })

        if (i_q + 1) % 50 == 0 or (i_q + 1) == len(all_queries):
            print(f"  Processed {i_q+1}/{len(all_queries)} queries in {time.time()-t_channels_start:.1f}s...", flush=True)

    sec_per_query = (time.time() - t_channels_start) / len(all_queries)
    print(f"\nAll {len(all_queries)} benchmark queries evaluated in {time.time()-t_channels_start:.1f}s ({sec_per_query:.3f} s/query).")

    # 8. Systematic w_frag Sweep: [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    weights_frag = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

    print("\n" + "=" * 110)
    print("EMPIRICAL BENCHMARK RESULTS ACROSS N=450 CLEAN QUERIES + 50 GNPS")
    print("=" * 110)
    print(f"{'w_frag':<8} | {'Clean-v4 MRR':<12} | {'C1 (Lib)':<8} | {'C2 (DB)':<8} | {'C3 (Novel)':<10} | {'GNPS MRR':<9} | {'Clean H@1':<9} | {'Clean H@5':<9} | {'Clean H@25':<10}")
    print("-" * 110)

    summary_results = []
    for w in weights_frag:
        ranks_clean = []
        ranks_c1, ranks_c2, ranks_c3 = [], [], []
        ranks_gnps = []

        for r in records:
            if r["true_pos"] < 0:
                rank = 999999
            else:
                sc = r["score_base"] + w * r["z_frag"]
                rank = int(np.sum(sc > sc[r["true_pos"]])) + 1

            if r["dataset"] == "Clean-v4":
                ranks_clean.append(rank)
                if r["cohort"] == "C1": ranks_c1.append(rank)
                elif r["cohort"] == "C2": ranks_c2.append(rank)
                elif r["cohort"] == "C3": ranks_c3.append(rank)
            elif r["dataset"] == "GNPS":
                ranks_gnps.append(rank)

        def calc_mrr(ranks):
            return float(np.mean([1.0 / r if r <= 25 else 0.0 for r in ranks])) if len(ranks) > 0 else 0.0

        mrr_clean = calc_mrr(ranks_clean)
        mrr_c1 = calc_mrr(ranks_c1)
        mrr_c2 = calc_mrr(ranks_c2)
        mrr_c3 = calc_mrr(ranks_c3)
        mrr_gnps = calc_mrr(ranks_gnps)

        h1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks_clean]) * 100.0)
        h5 = float(np.mean([1.0 if r <= 5 else 0.0 for r in ranks_clean]) * 100.0)
        h25 = float(np.mean([1.0 if r <= 25 else 0.0 for r in ranks_clean]) * 100.0)

        gnps_h1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks_gnps]) * 100.0)
        gnps_h5 = float(np.mean([1.0 if r <= 5 else 0.0 for r in ranks_gnps]) * 100.0)
        gnps_h25 = float(np.mean([1.0 if r <= 25 else 0.0 for r in ranks_gnps]) * 100.0)

        label = "Baseline" if w == 0.0 else f"w={w:<4.2f}"
        print(f"{label:<8} | {mrr_clean:12.4f} | {mrr_c1:8.4f} | {mrr_c2:8.4f} | {mrr_c3:10.4f} | {mrr_gnps:9.4f} | {h1:8.1f}% | {h5:8.1f}% | {h25:9.1f}%")

        summary_results.append({
            "w_frag": w,
            "clean_mrr25": mrr_clean,
            "c1_mrr25": mrr_c1,
            "c2_mrr25": mrr_c2,
            "c3_mrr25": mrr_c3,
            "gnps_mrr25": mrr_gnps,
            "clean_hit1": h1,
            "clean_hit5": h5,
            "clean_hit25": h25,
            "gnps_hit1": gnps_h1,
            "gnps_hit5": gnps_h5,
            "gnps_hit25": gnps_h25,
            "clean_recall": float(np.mean(clean_recalls)),
            "clean_median_cands": float(np.median(clean_pool_sizes)),
            "gnps_recall": float(np.mean(gnps_recalls)),
            "gnps_median_cands": float(np.median(gnps_pool_sizes)),
            "ms_per_cand": ms_cand,
            "sec_per_query": sec_per_query
        })

    out_file = ROOT / "artifacts/v3_clean/clean_v4_metfrag_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(summary_results, f, indent=2)
    print(f"\nSaved empirical benchmark results to {out_file}")

if __name__ == "__main__":
    main()
