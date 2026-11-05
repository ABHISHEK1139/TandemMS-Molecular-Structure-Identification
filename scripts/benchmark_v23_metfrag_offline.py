"""V23 Controlled Experiment: In-Silico MetFrag-Lite Fragmentation Channel.

Strictly isolates the single variable:
  Score = MassPrior + Direct + 1.5 * Analog + 1.2 * z_FPNet + w_frag * z_frag

Evaluates:
- Baseline (w_frag = 0.0) -> exact V20 baseline
- w_frag in [0.2, 0.5, 0.8, 1.0, 1.5, 2.0]
Measures: MRR@25, Hit@1, Hit@5, Hit@25, across external unseen GNPS cohort.
"""
from __future__ import annotations

import json
import math
import os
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
import torch
from numba import njit, prange
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from src.core.candidate_retrieval import retrieve_candidates_union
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

CARRIERS = {
    "[M+H]+": (PROTON,), "[M-H2O+H]+": (PROTON,), "[M-2H2O+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, 14.003074 + 4*H - E), "[M+Na]+": (PROTON, AMU['Na'] - E), "[M+K]+": (PROTON, AMU['K'] - E),
    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,), "[M+CH2O2-H]-": (-PROTON, 12.0 + 2*H + 2*15.9949146 - PROTON),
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

frag_cache: dict[str, np.ndarray] = {}

def fragment_masses(smi: str, max_breaks: int = 2, max_bonds: int = 34) -> np.ndarray:
    if smi in frag_cache:
        return frag_cache[smi]
    g = mol_graph(smi)
    if g is None:
        res = np.zeros(0, dtype=np.float64)
        frag_cache[smi] = res
        return res
    w, bonds, n = g
    nb = len(bonds)
    if nb == 0 or nb > max_bonds:
        res = np.array([float(w.sum())], dtype=np.float64)
        frag_cache[smi] = res
        return res
    out = {float(w.sum())}
    for i in range(nb):
        for c in _components(n, bonds, {i}):
            out.add(float(w[c].sum()))
    if max_breaks >= 2:
        for i in range(nb):
            for j in range(i + 1, nb):
                for c in _components(n, bonds, {i, j}):
                    out.add(float(w[c].sum()))
    res = np.array(sorted(out), dtype=np.float64)
    frag_cache[smi] = res
    return res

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
    print("=" * 85)
    print("  V23 CONTROLLED EXPERIMENT: IN-SILICO METFRAG-LITE FRAGMENTATION CHANNEL")
    print("  Testing Marginal MRR Gain of Fragment Explainability on 50 Novel GNPS Queries")
    print("=" * 85, flush=True)

    t0 = time.time()

    # 1. Load Candidate Library
    cand_path = ROOT / "artifacts/v3_clean/candidate_union.parquet"
    print(f"Loading candidates from {cand_path}...", flush=True)
    df_cand = pq.read_table(cand_path, columns=["inchikey14", "canonical_smiles", "exact_mass", "source"]).to_pandas()
    cand_iks = df_cand["inchikey14"].values
    cand_smiles = df_cand["canonical_smiles"].values
    cand_masses = df_cand["exact_mass"].values.astype(np.float64)
    cand_sources = df_cand["source"].values
    cand_k2i = {k: i for i, k in enumerate(cand_iks)}
    print(f"Loaded {len(cand_iks):,} candidates in {time.time()-t0:.1f}s.")

    # Load 2048-bit Morgan fingerprints for analog search
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # 2. Load Clean Reference Library
    print("[2/4] Loading Clean Reference Library for direct & analog search...", flush=True)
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
    print(f"Index built: {len(rep_indices):,} scaffold spectra.")

    # 3. Load Neural FPNet Ensemble
    print("[3/4] Loading Neural FPNet Ensemble...", flush=True)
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
        if not smi or pd.isna(smi): continue
        m = Chem.MolFromSmiles(smi)
        if not m: continue
        ik_full = Chem.MolToInchiKey(m)
        if not ik_full or len(ik_full) < 14: continue
        ik = ik_full[:14]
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
        cands_idx = retrieve_candidates_union(m0, cand_masses, precursor_mz=p_mz)
        if len(cands_idx) < 5 or cand_k2i[ik] not in cands_idx: continue
        q_mzs = np.asarray(row["peaks_mz"], dtype=np.float32)
        q_ints = np.asarray(row["peaks_intensity"], dtype=np.float32)
        if len(q_mzs) == 0: continue
        ce_val = float(row["collision_energy"]) if pd.notna(row.get("collision_energy")) and float(row["collision_energy"]) > 0 else 25.0
        mode_str = "positive" if row.get("ion_mode", "P") == "P" else "negative"

        gnps_evaluated.append({
            "ik": ik, "smi": smi, "p_mz": p_mz, "adduct": adduct, "m0": m0,
            "q_mzs": q_mzs, "q_ints": q_ints, "ce_val": ce_val, "mode_str": mode_str,
            "cands_idx": cands_idx
        })
        if len(gnps_evaluated) >= 50: break

    print(f"Isolated {len(gnps_evaluated)} evaluation queries. Precomputing all channels...", flush=True)

    records = []
    t_comp = time.time()
    for i_q, q in enumerate(gnps_evaluated):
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
        true_pos = int(np.where(cands_idx == cand_k2i[ik])[0][0])

        qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)

        # 1. Mass error & prior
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

        # 5. NEW: MetFrag-Lite Fragmentation Explainability Channel
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_smi in enumerate(pool_smis):
            fm = fragment_masses(c_smi)
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], adduct, tol=0.015)
        
        # Standardize frag_scores
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        records.append({
            "true_pos": true_pos,
            "score_base": score_base,
            "frag_scores": frag_scores,
            "z_frag": z_frag,
            "n_cands": n_cands
        })

        if (i_q + 1) % 10 == 0:
            print(f"  Processed {i_q+1}/{len(gnps_evaluated)} queries in {time.time()-t_comp:.1f}s...", flush=True)

    print(f"\nPrecomputation finished in {time.time()-t_comp:.1f}s. Evaluating w_frag sweep...")

    # Evaluate across sweep: w_frag in [0.0, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0]
    weights_frag = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.2, 1.5, 2.0]

    def eval_weights(use_z: bool = True):
        res = []
        for w in weights_frag:
            ranks = []
            for r in records:
                feat = r["z_frag"] if use_z else r["frag_scores"]
                sc = r["score_base"] + w * feat
                rank = int(np.sum(sc > sc[r["true_pos"]])) + 1
                ranks.append(rank)
            rrs = [1.0 / r if r <= 25 else 0.0 for r in ranks]
            mrr25 = float(np.mean(rrs))
            h1 = float(np.mean([1.0 if r == 1 else 0.0 for r in ranks]) * 100.0)
            h5 = float(np.mean([1.0 if r <= 5 else 0.0 for r in ranks]) * 100.0)
            h25 = float(np.mean([1.0 if r <= 25 else 0.0 for r in ranks]) * 100.0)
            res.append({"w_frag": w, "mrr25": mrr25, "hit1": h1, "hit5": h5, "hit25": h25})
        return res

    print("\n" + "=" * 80)
    print("RESULTS: V23 METFRAG-LITE ABLATION SWEEP (MRR@25 on Unseen GNPS)")
    print("=" * 80)
    print(f"{'w_frag':<10} | {'Mode':<14} | {'MRR@25':<8} | {'Hit@1':<7} | {'Hit@5':<7} | {'Hit@25':<7}")
    print("-" * 80)

    # 1. Standardized z-score
    res_z = eval_weights(use_z=True)
    for r in res_z:
        label = "Baseline (V20)" if r["w_frag"] == 0.0 else f"+ MetFrag z"
        print(f"{r['w_frag']:<10.2f} | {label:<14} | {r['mrr25']:6.4f}   | {r['hit1']:5.1f}%  | {r['hit5']:5.1f}%  | {r['hit25']:5.1f}%")

    # 2. Raw explainability score
    print("\n--- Testing Raw Explainability Score (frag in [0, 1]) ---")
    res_raw = eval_weights(use_z=False)
    for r in res_raw:
        label = "Baseline (V20)" if r["w_frag"] == 0.0 else f"+ MetFrag raw"
        print(f"{r['w_frag']:<10.2f} | {label:<14} | {r['mrr25']:6.4f}   | {r['hit1']:5.1f}%  | {r['hit5']:5.1f}%  | {r['hit25']:5.1f}%")

    out_file = ROOT / "artifacts/v3_clean/v23_metfrag_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump({"zscore": res_z, "raw": res_raw}, f, indent=2)
    print(f"\nSaved empirical results to {out_file}")

if __name__ == "__main__":
    main()
