"""Benchmark Two-Regime Adaptive Ranking (Kernel Version 24 Candidate).

Hypothesis:
1. When max(direct_sim) >= 0.10 (Regime A: Authentic Library Match):
   Direct matching is authoritative. Direct entropy should be preserved and protected.
2. When max(direct_sim) < 0.05 (Regime B: Novel / De Novo Scaffolds):
   Direct matches are spurious baseline noise (e.g., 0.02 vs 0.01).
   Direct channel should be completely zeroed out, and Analog + FPNet + MetFrag should take full weight.

This script benchmarks the Two-Regime gating function on:
- N=450 Clean-v4 queries (stratified across C1, C2, C3)
- N=50 External GNPS zero-overlap queries
"""
import sys, os, time, math, json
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
    "[M+2H]2+": (PROTON,), "[M]+": (-E,),
    "[M-H]-": (-PROTON,), "[M-H2O-H]-": (-PROTON,),
    "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),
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
        order = np.argsort(vals)[cnt - topk:]
        idx = idx[order]
        cnt = topk
    om = np.empty(cnt, np.float32); oi = np.empty(cnt, np.float32)
    tot = 0.0
    for i in range(cnt):
        om[i] = mz[idx[i]]; oi[i] = it[idx[i]]; tot += oi[i]
    if tot > 0:
        for i in range(cnt): oi[i] /= tot
    return om, oi

@njit(cache=True, fastmath=True)
def entropy_sim_numba(qm, qp, rm, rp, tol=0.015):
    i = 0; j = 0; nq = len(qm); nr = len(rm)
    if nq == 0 or nr == 0: return 0.0
    dot = 0.0
    while i < nq and j < nr:
        diff = qm[i] - rm[j]
        if diff < -tol: i += 1
        elif diff > tol: j += 1
        else:
            dot += np.sqrt(qp[i] * rp[j])
            i += 1; j += 1
    return dot

@njit(cache=True, fastmath=True, parallel=True)
def search_shift_numba(qm, qp, cand_indices, ref_off, ref_allmz, ref_allin, shifts, tol=0.015):
    n = len(cand_indices); out = np.zeros(n, dtype=np.float32)
    for k in prange(n):
        c = cand_indices[k]; a = ref_off[c]; b = ref_off[c+1]
        if b <= a: continue
        rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b])
        if len(rm) == 0: continue
        sim_direct = entropy_sim_numba(qm, qp, rm, rp, tol)
        sh = shifts[k]
        if abs(sh) >= 0.005:
            shifted_rm = rm + sh
            sim_shift = entropy_sim_numba(qm, qp, shifted_rm, rp, tol)
            out[k] = max(sim_direct, sim_shift)
        else:
            out[k] = sim_direct
    return out

# -----------------------------------------------------------------------------
# Fingerprint Cache
# -----------------------------------------------------------------------------
fp_gen_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
fp_gen_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
fp_gen_rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
fp_cache_6930 = {}

def get_candidate_6930_fp(smi: str) -> np.ndarray:
    if smi in fp_cache_6930: return fp_cache_6930[smi]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        v = np.zeros(6930, dtype=np.uint8)
        fp_cache_6930[smi] = v
        return v
    m2 = fp_gen_m2.GetFingerprintAsNumPy(m).astype(np.uint8)
    m3 = fp_gen_m3.GetFingerprintAsNumPy(m).astype(np.uint8)
    rk = fp_gen_rk.GetFingerprintAsNumPy(m).astype(np.uint8)
    mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
    full = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)
    fp_cache_6930[smi] = full
    return full

def main():
    print("=" * 95)
    print("  CASMI 2026: BENCHMARK TWO-REGIME ADAPTIVE RANKING (V24 PROTOTYPE)")
    print("  Evaluating Gating on N=450 Clean-v4 + N=50 GNPS Cohorts")
    print("=" * 95, flush=True)

    # 1. Load Candidate Union (776k)
    print("Loading candidate union...", flush=True)
    cands_df = pd.read_parquet("artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
    cand_fps = np.load("artifacts/v3_clean/candidate_fps_packed.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    print(f"Loaded {len(cands_df):,} candidates.\n")

    # 2. Load Reference Library (274k)
    print("Loading Reference Library (Clean v4)...", flush=True)
    ref_df = pd.read_parquet("artifacts/v3_clean/clean_v4_reference_library.parquet")
    ref_iks = ref_df["inchikey14"].values
    ref_nms = ref_df["exact_mass"].values.astype(np.float64)
    ref_ces = ref_df["collision_energy"].values.astype(np.float32)
    ref_off = ref_df["peak_offset"].values.astype(np.int64)
    ref_allmz = np.load("artifacts/v3_clean/clean_v4_library_peaks_mz.npy").astype(np.float32)
    ref_allin = np.load("artifacts/v3_clean/clean_v4_library_peaks_int.npy").astype(np.float32)

    rep_indices = np.load("artifacts/v3_clean/clean_v4_analog_scaffold_indices.npy")
    rep_nms = ref_nms[rep_indices]
    rep_ces = ref_ces[rep_indices]
    rep_fp_indices = np.array([cand_k2i.get(ref_iks[idx], -1) for idx in rep_indices], dtype=np.int64)
    print(f"Loaded {len(ref_df):,} library spectra; {len(rep_indices):,} analog scaffolds.\n")

    # 3. Load Neural Ensemble
    print("Loading FPNet Ensemble...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(models_dir="artifacts/fp_models_v1", device=device)
    print("FPNet Ensemble ready.\n")

    # 4. Assemble Evaluation Queries
    eval_queries = []
    for split_name in ["benchmark_c1_easy", "benchmark_c2_medium", "benchmark_c3_hard"]:
        df_split = pd.read_parquet(f"artifacts/v3_clean/{split_name}.parquet")
        cohort_tag = split_name.split("_")[1].upper()
        for _, row in df_split.iterrows():
            m0 = neutral_mass(float(row["precursor_mz"]), str(row["adduct"]))
            if not np.isfinite(m0) or m0 <= 0: continue
            
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            cands_idx = np.where(diffs <= 8.5)[0]
            if len(cands_idx) == 0:
                cands_idx = np.where(diffs <= 30.0)[0]
            if len(cands_idx) == 0: continue

            eval_queries.append({
                "query_id": row["molecule_id"],
                "dataset": "Clean-v4",
                "cohort": cohort_tag,
                "ik": row["inchikey14"],
                "p_mz": float(row["precursor_mz"]),
                "adduct": str(row["adduct"]),
                "m0": float(m0),
                "q_mzs": np.asarray(row["ms2_mzs"], dtype=np.float32),
                "q_ints": np.asarray(row["ms2_normalized_intensities"], dtype=np.float32),
                "ce_val": float(row.get("collision_energy", 25.0)),
                "mode_str": str(row.get("ionization_mode", "positive")),
                "cands_idx": cands_idx
            })

    # Add GNPS queries
    gnps_df = pd.read_parquet("artifacts/external/gnps_spectra.parquet")
    gnps_evaluated = []
    for _, row in gnps_df.iterrows():
        ik = row["inchikey14"]
        adduct = str(row["adduct"])
        p_mz = float(row["precursor_mz"])
        m0 = neutral_mass(p_mz, adduct)
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue

        q_mzs = np.asarray(row["peaks_mz"], dtype=np.float32)
        q_ints = np.asarray(row["peaks_intent"], dtype=np.float32)
        ce_val = float(row.get("collision_energy", 25.0)) if row.get("collision_energy") is not None else 25.0
        mode_str = "positive" if "+" in adduct else "negative"

        gnps_evaluated.append({
            "query_id": row.get("spectrum_id", f"GNPS_{len(gnps_evaluated)}"),
            "dataset": "GNPS",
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
        if len(gnps_evaluated) >= 50: break

    all_queries = eval_queries + gnps_evaluated
    print(f"Total benchmark queries: {len(all_queries)} ({len(eval_queries)} Clean-v4 + {len(gnps_evaluated)} GNPS).\n")

    # 5. Precompute MetFrag Fragment Masses
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    unique_smiles = [cand_smiles[idx] for idx in all_needed_cand_idx]
    print(f"Precomputing fragments for {len(unique_smiles):,} unique structures...", flush=True)
    with MPool(4) as p:
        all_frag_masses = p.map(fragment_masses_single, unique_smiles, chunksize=64)
    frag_map = dict(zip(all_needed_cand_idx.tolist(), all_frag_masses))
    print("Fragment precomputation complete.\n")

    # 6. Evaluate Scores and Compare Gating Strategies
    print("Evaluating channels and testing Adaptive Gating strategies...", flush=True)
    records = []
    t_start = time.time()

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
        true_pos = -1
        for i_loc, c_idx in enumerate(cands_idx):
            if c_idx == target_idx:
                true_pos = i_loc
                break

        # 1. Mass error + Catalog Source Prior
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

        # 2. Direct Spectral Match
        qm, qp = _clean_numba(q["q_mzs"], q["q_ints"])
        direct_sim = np.zeros(n_cands, dtype=np.float32)
        if len(qm) > 0:
            for i_loc, c_idx in enumerate(cands_idx):
                c_ik = pool_iks[i_loc]
                ref_matches = np.where(ref_iks == c_ik)[0]
                if len(ref_matches) > 0:
                    best_s = 0.0
                    for r_idx in ref_matches:
                        a = ref_off[r_idx]; b = ref_off[r_idx+1]
                        if b <= a: continue
                        rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b])
                        if len(rm) == 0: continue
                        s = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                        if s > best_s: best_s = s
                    direct_sim[i_loc] = best_s

        d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

        # 3. Analog Spectral Match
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

        # 5. MetFrag-Lite Fragmentation Channel
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_map[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], adduct, tol=0.015)
        
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # Base V23 score (Static Linear Fusion):
        score_v23 = score_mass + d_gated + 1.5 * s_analog + 1.20 * z_fpnet + 0.50 * z_frag
        if float(direct_sim.max()) >= 0.85:
            score_v23[int(np.argmax(direct_sim))] += 10.0

        # Two-Regime Adaptive Gates
        gamma = float(direct_sim.max())
        
        # Test options for w_D when gamma < 0.05:
        # Option A: w_D = 0.00
        # Option B: w_D = 0.25
        # Option C: w_D = 0.50
        # Option D: w_D = 1.00 (Standard baseline)
        # Interpolation in uncertainty zone [0.05, 0.10]:
        alpha = float(np.clip((gamma - 0.05) / 0.05, 0.0, 1.0))
        
        def make_score(w_d_low):
            w_d = alpha * 1.0 + (1.0 - alpha) * w_d_low
            w_ana = 1.5 + (1.0 - alpha) * 0.2
            w_frag = 0.50 + (1.0 - alpha) * 0.2
            sc = score_mass + (w_d * d_gated) + (w_ana * s_analog) + 1.20 * z_fpnet + (w_frag * z_frag)
            if gamma >= 0.85:
                sc[int(np.argmax(direct_sim))] += 10.0
            return sc

        score_opt_A = make_score(0.00)
        score_opt_B = make_score(0.25)
        score_opt_C = make_score(0.50)
        score_opt_D = make_score(1.00) # Baseline weighting with uncertainty ramp

        records.append({
            "dataset": q["dataset"],
            "cohort": q["cohort"],
            "true_pos": true_pos,
            "gamma": gamma,
            "score_v23": score_v23,
            "score_opt_A": score_opt_A,
            "score_opt_B": score_opt_B,
            "score_opt_C": score_opt_C,
            "score_opt_D": score_opt_D,
        })

        if (i_q + 1) % 50 == 0 or (i_q + 1) == len(all_queries):
            print(f"  Processed {i_q+1}/{len(all_queries)} queries in {time.time()-t_start:.1f}s...", flush=True)

    # 7. Compute MRR per Cohort and Compare Sweep Options
    print("\n" + "=" * 115)
    print(f"{'Cohort':<10} | {'Count':<6} | {'V23 (w=1.0)':<13} | {'Opt A (w=0)':<13} | {'Opt B (w=0.25)':<15} | {'Opt C (w=0.50)':<15} | {'Opt D (w=1.0 ramp)':<18}")
    print("-" * 115)

    cohorts = ["C1", "C2", "C3", "GNPS", "Clean-v4", "ALL"]
    for coh in cohorts:
        if coh == "Clean-v4":
            subset = [r for r in records if r["dataset"] == "Clean-v4"]
        elif coh == "ALL":
            subset = records
        else:
            subset = [r for r in records if r["cohort"] == coh]

        def calc_mrr(key):
            rr = []
            for r in subset:
                tp = r["true_pos"]
                if tp < 0:
                    rr.append(0.0)
                else:
                    sc = r[key]
                    rank = int(np.sum(sc > sc[tp])) + 1
                    rr.append(1.0 / rank)
            return float(np.mean(rr))

        m_v23 = calc_mrr("score_v23")
        m_a = calc_mrr("score_opt_A")
        m_b = calc_mrr("score_opt_B")
        m_c = calc_mrr("score_opt_C")
        m_d = calc_mrr("score_opt_D")

        print(f"{coh:<10} | {len(subset):<6} | {m_v23:<13.4f} | {m_a:<13.4f} | {m_b:<15.4f} | {m_c:<15.4f} | {m_d:<18.4f}")

    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
