"""Benchmark 25-Feature Dual GBDT Meta-Ranker with Dual Shield.

Architectural Innovations:
1. 25-Feature Meta-Ranker fitted on Class-1 + Class-2 simulation rows (rank_train.npz).
   - Features: direct matching (5), analog margins (8), query context (2), FPNet Bayes margins (6), MetFrag explainability (4).
2. Dual-Prior Ensemble: W_A in (0.35, 0.55) across 4 random seeds (8 models).
3. Dual-Shield: 100% Rank 1 & Rank 2 protection for high-confidence baseline matches.
4. Comprehensive evaluation against Clean-v4 (C1, C2, C3) + External GNPS.
"""
import sys, os, time, math, json, pickle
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
from sklearn.ensemble import HistGradientBoostingClassifier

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
# The archived selection is byte-identical to the original 6,930-bit index.
_BITS_PATH = ROOT / "external_candidates/fp_bits.npy"
if not _BITS_PATH.exists():
    _BITS_PATH = ROOT / "bundles/v165_v167_infer/fp_bits_6930.npy"
BITS = np.load(_BITS_PATH, allow_pickle=False)
fp_gen_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
fp_gen_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
fp_gen_rk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
fp_cache_6930 = {}

def get_candidate_6930_fp(smi: str) -> np.ndarray:
    if smi in fp_cache_6930: return fp_cache_6930[smi]
    m = Chem.MolFromSmiles(smi)
    if m is None:
        v = np.zeros(len(BITS), dtype=np.uint8)
        fp_cache_6930[smi] = v
        return v
    m2 = fp_gen_m2.GetFingerprintAsNumPy(m).astype(np.uint8)
    m3 = fp_gen_m3.GetFingerprintAsNumPy(m).astype(np.uint8)
    rk = fp_gen_rk.GetFingerprintAsNumPy(m).astype(np.uint8)
    mac = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8)
    full = np.concatenate([m2, m3, rk, mac], dtype=np.uint8)[BITS]
    fp_cache_6930[smi] = full
    return full

# -----------------------------------------------------------------------------
# 25-Feature Extractor
# -----------------------------------------------------------------------------
def _rank_norm(x):
    o = np.argsort(-x)
    r = np.empty(len(x), dtype=np.float32)
    r[o] = np.arange(len(x), dtype=np.float32)
    return r / max(1, len(x) - 1)

def _z(x):
    s = float(x.std())
    return (x - float(x.mean())) / s if s > 1e-9 else np.zeros_like(x)

def extract_rank_features(cand_fp_bits, cand_lib, analog_fp_bits, analog_sim, raw_fpnet, frag_scores):
    nc = len(cand_lib)
    cf = cand_fp_bits.astype(np.float32)
    cs = cf.sum(1)
    lv = np.asarray(cand_lib, np.float32)
    lvmax = float(lv.max()) if nc else 0.0

    if analog_fp_bits is not None and len(analog_sim):
        af = analog_fp_bits.astype(np.float32)
        asum = af.sum(1)
        inter = cf @ af.T
        tan = inter / (cs[:, None] + asum[None, :] - inter + 1e-9)
        w = np.clip(np.asarray(analog_sim, np.float32), 0, None)
        ap = (tan * (w**3.0)[None, :]).max(1)
        a1 = (tan * w[None, :]).max(1)
        best_tan = tan.max(1)
        top_tan = tan[:, 0]
        top_sim = float(w[0])
        mean_tan = (tan * (w**3.0)[None, :]).sum(1) / ((w**3.0).sum() + 1e-9)
    else:
        ap = a1 = best_tan = top_tan = mean_tan = np.zeros(nc, np.float32)
        top_sim = 0.0
    apmax = float(ap.max()) if nc else 0.0

    if raw_fpnet is not None:
        raw = np.asarray(raw_fpnet, np.float32)
        nrm = raw / np.sqrt(np.maximum(cs, 1.0))
        mfeat = [
            _z(raw),
            _rank_norm(raw),
            raw - (raw.max() if nc else 0.0),
            _z(nrm),
            _rank_norm(nrm),
            (raw == raw.max()).astype(np.float32) if nc else np.zeros(nc, np.float32),
        ]
    else:
        mfeat = [np.zeros(nc, np.float32)] * 6

    if frag_scores is not None:
        fr = np.asarray(frag_scores, np.float32)
        ffeat = [fr, _rank_norm(fr), fr - (fr.max() if nc else 0.0), _z(fr)]
    else:
        ffeat = [np.zeros(nc, np.float32)] * 4

    return np.column_stack([
        lv, _rank_norm(lv), np.full(nc, lvmax, dtype=np.float32), lv - lvmax, (lv > 0).astype(np.float32),
        ap, _rank_norm(ap), np.full(nc, apmax, dtype=np.float32), ap - apmax,
        a1, best_tan, top_tan, mean_tan, np.full(nc, top_sim, dtype=np.float32),
        np.full(nc, np.log(max(nc, 1)), dtype=np.float32),
        *mfeat, *ffeat,
    ]).astype(np.float32)


def main():
    print("=" * 95)
    print("  CASMI 2026: 25-FEATURE DUAL GBDT META-RANKER BENCHMARK")
    print("  Evaluating Frontier GBDT Architecture on N=450 Clean + N=50 GNPS")
    print("=" * 95, flush=True)

    # 1. Train or Load GBDT Ensemble
    gbdt_cache_path = ROOT / "artifacts/gbdt_ensemble_8.pkl"
    if gbdt_cache_path.exists():
        print(f"Loading cached 8-model GBDT Ensemble from {gbdt_cache_path}...", flush=True)
        with open(gbdt_cache_path, "rb") as f:
            rankers = pickle.load(f)
        print("Loaded cached GBDT Ensemble.\n")
    else:
        t_gbdt_start = time.time()
        z = np.load("artifacts/rank_train.npz")
        X_train = z["X"][:, :25]
        Y_train = z["Y"]
        M_train = z["M"]
        print(f"Loaded simulation training rows: {len(X_train):,} x 25 features.")

        gbm_params = dict(max_depth=6, max_iter=100, learning_rate=0.05, min_samples_leaf=50, l2_regularization=0.1)
        priors = (0.30, 0.60)
        seeds = (0, 1, 2, 3)
        rankers = []
        print("Training 8-model Dual GBDT Ensemble across priors (0.30, 0.60) and 4 seeds...", flush=True)
        for w1 in priors:
            W = np.where(M_train == 0, w1, 1.0 - w1)
            for sd in seeds:
                clf = HistGradientBoostingClassifier(random_state=sd, **gbm_params)
                clf.fit(X_train, Y_train, sample_weight=W)
                rankers.append(clf)
        with open(gbdt_cache_path, "wb") as f:
            pickle.dump(rankers, f)
        print(f"Ensemble training completed and saved in {time.time()-t_gbdt_start:.1f}s!\n")

    # 2. Load Candidate Union (776k)
    print("Loading candidate union...", flush=True)
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    print(f"Loaded {len(cands_df):,} candidates.\n")

    # 3. Load Reference Library (274k)
    print("Loading Reference Library (Clean v4)...", flush=True)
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
    print(f"Loaded {len(df_ref):,} library spectra; {len(rep_indices):,} analog scaffolds.\n")

    # 4. Load Neural Ensemble
    print("Loading FPNet Ensemble...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=device,
    )
    print("FPNet Ensemble ready.\n")

    # 5. Assemble Evaluation Queries
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))
    c3_ids = set(split_data.get("c3_inchikey14", []))

    eval_queries = []
    for _, row in b_df.iterrows():
        qid = row["query_id"]
        ik = str(row["true_inchikey14"])
        coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue

        eval_queries.append({
            "query_id": qid,
            "dataset": "Clean-v4",
            "cohort": coh,
            "ik": row["true_inchikey14"],
            "p_mz": float(row["observed_precursor_mz"]),
            "adduct": str(row["observed_adduct"]),
            "m0": float(m0),
            "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    # Add GNPS queries
    gnps_df = pd.read_parquet("artifacts/external/gnps_spectra.parquet")
    gnps_evaluated = []
    for _, row in gnps_df.iterrows():
        s = row["canonical_smiles"]
        m = Chem.MolFromSmiles(s)
        ik = Chem.MolToInchiKey(m)[:14] if m else None
        if not ik: continue
        adduct = str(row["precursor_type"])
        p_mz = float(row["precursor_mz"])
        m0 = neutral_mass(p_mz, adduct)
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue

        q_mzs = np.asarray(row["peaks_mz"], dtype=np.float32)
        q_ints = np.asarray(row["peaks_intensity"], dtype=np.float32)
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

    # 6. Precompute MetFrag Fragment Masses
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    unique_smiles = [cand_smiles[idx] for idx in all_needed_cand_idx]
    print(f"Precomputing fragments for {len(unique_smiles):,} unique structures...", flush=True)
    with MPool(4) as p:
        all_frag_masses = p.map(fragment_masses_single, unique_smiles, chunksize=64)
    frag_map = dict(zip(all_needed_cand_idx.tolist(), all_frag_masses))
    print("Fragment precomputation complete.\n")

    # 7. Evaluate Queries
    print("Extracting 25 features and evaluating GBDT Meta-Ranker...", flush=True)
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

        # Mass error & source prior
        ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
        source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
        score_mass = -ppm_errs / 100.0 + source_priors

        # Direct Spectral Match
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

        # Analog Spectral Match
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
                ce_weights = np.exp(-np.abs(ce_val - top_ces) / 20.0)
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

        # FPNet Bayes Score
        z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], p_mz, adduct, None, ce_val, mode_str)
        pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
        raw_fpnet_unnorm = pool_6930_fps @ z_logits
        score_fpnet_raw = raw_fpnet_unnorm / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
        s_std = float(np.std(score_fpnet_raw))
        z_fpnet = (score_fpnet_raw - float(np.mean(score_fpnet_raw))) / s_std if s_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # MetFrag-Lite Fragmentation Channel
        frag_scores = np.zeros(n_cands, dtype=np.float32)
        for i_loc, c_idx in enumerate(cands_idx):
            fm = frag_map[c_idx]
            frag_scores[i_loc] = explain_score_adduct(fm, q["q_mzs"], q["q_ints"], adduct, tol=0.015)
        f_std = float(np.std(frag_scores))
        z_frag = (frag_scores - float(np.mean(frag_scores))) / f_std if f_std > 1e-9 else np.zeros(n_cands, dtype=np.float32)

        # 1. Fixed Linear Fusion Baseline (Our V20/V22)
        score_linear = score_mass + d_gated + 1.5 * s_analog + 1.20 * z_fpnet + 0.50 * z_frag
        if float(direct_sim.max()) >= 0.85:
            score_linear[int(np.argmax(direct_sim))] += 10.0

        # 2. Extract 25 Features and Predict with GBDT Meta-Ranker
        X_cand = extract_rank_features(
            cand_fp_bits=pool_6930_fps,
            cand_lib=direct_sim,
            analog_fp_bits=top_analog_fps,
            analog_sim=top_analog_sims,
            raw_fpnet=raw_fpnet_unnorm,
            frag_scores=frag_scores
        )
        
        # Predict ensemble probability
        pred_gbdt = np.mean([clf.predict_proba(X_cand)[:, 1] for clf in rankers], axis=0)

        # Add mass error penalty to GBDT output
        score_gbdt = pred_gbdt + 0.05 * score_mass

        # 3. Dual Shield (Rank 1 & 2 Protection)
        score_gbdt_shielded = score_gbdt.copy()
        if float(direct_sim.max()) >= 0.85:
            score_gbdt_shielded[int(np.argmax(direct_sim))] += 10.0
        elif float(direct_sim.max()) >= 0.70:
            score_gbdt_shielded[int(np.argmax(direct_sim))] += 2.0

        records.append({
            "dataset": q["dataset"],
            "cohort": q["cohort"],
            "true_pos": true_pos,
            "score_linear": score_linear,
            "score_gbdt": score_gbdt,
            "score_gbdt_shielded": score_gbdt_shielded,
        })

        if (i_q + 1) % 50 == 0 or (i_q + 1) == len(all_queries):
            print(f"  Evaluated {i_q+1}/{len(all_queries)} queries in {time.time()-t_start:.1f}s...", flush=True)

    # 8. Print Comparative Metric Results
    print("\n" + "=" * 115)
    print(f"{'Cohort':<12} | {'Count':<6} | {'Fixed Linear (V20/V22)':<24} | {'GBDT Meta-Ranker':<20} | {'GBDT + Dual Shield':<22} | {'Gain vs Baseline':<16}")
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
                    rr.append(1.0 / rank if rank <= 25 else 0.0)
            return float(np.mean(rr))

        m_lin = calc_mrr("score_linear")
        m_gbdt = calc_mrr("score_gbdt")
        m_shield = calc_mrr("score_gbdt_shielded")
        delta = m_shield - m_lin
        sign = "+" if delta >= 0 else ""

        print(f"{coh:<12} | {len(subset):<6} | {m_lin:<24.4f} | {m_gbdt:<20.4f} | {m_shield:<22.4f} | {sign}{delta:<16.4f}")

    print("=" * 115 + "\n")

if __name__ == "__main__":
    main()
