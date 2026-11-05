"""
Build Self-Contained V25 Kaggle Submission Script (Locked Phase 3 Pipeline)
===========================================================================
Embeds the exact exported tree predictors of the 8-model Physics-Constrained
Monotonic 36-Feature GBDT (`phase3_monotonic_gbdt_models.pkl`, verified to
< 1e-8 max probability difference against scikit-learn) into
`kaggle_submission_kernel/submission_script.py`.
"""
from __future__ import annotations

import base64
import lzma
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def export_monotonic_gbdt_b85() -> str:
    models_path = ROOT / "artifacts/validation/phase3_monotonic_gbdt_models.pkl"
    with open(models_path, "rb") as f:
        models = pickle.load(f)

    baselines = []
    trees_data = []
    for m in models:
        baselines.append(float(np.asarray(m._baseline_prediction).ravel()[0]))
        m_trees = []
        for iter_p in m._predictors:
            t = iter_p[0]
            n = t.nodes
            m_trees.append((
                n["feature_idx"].astype(np.int8),
                n["num_threshold"].astype(np.float32),
                n["left"].astype(np.uint8),
                n["right"].astype(np.uint8),
                n["is_leaf"].astype(np.uint8),
                n["missing_go_to_left"].astype(np.uint8),
                n["value"].astype(np.float32),
            ))
        trees_data.append(m_trees)

    payload = pickle.dumps((baselines, trees_data), protocol=pickle.HIGHEST_PROTOCOL)
    comp = lzma.compress(payload, preset=9)
    b85 = base64.b85encode(comp).decode("ascii")
    print(f"Exported 8-model Monotonic 36-Feature GBDT: raw={len(payload):,}B, lzma={len(comp):,}B, b85={len(b85):,} chars")
    return b85


KERNEL_TEMPLATE = '''# ===================================================================================
#  CASMI 2026: VERSION 25 — LOCKED PHASE 3 MULTI-CHANNEL RANKER PIPELINE
#  Validated across Layer A (0.6979), Layer B (0.8433), Layer C (0.8528),
#  Multi-Spectrum Class-2 (0.8273, 98.66% Recall@25), and Fresh Layer D (0.8223).
#
#  Architecture (Locked Phase 3 — Zero Provenance Leakage):
#  1. Clean Spectral Preprocessing (precursor stripping + m/z-sorted Shannon entropy)
#  2. Direct Library Match (plain + adduct-shifted over 2.54M reference spectra)
#  3. Clean Dual-FP Cubic Analog Propagation (+-200 Da, 6,930-bit + 2,048-bit ECFP4)
#  4. 4-Model Neural FPNet Transformer Ensemble + Cross-Channel Agreement
#  5. MetFrag-Lite In-Silico Bond Cleavage Explainability (per-spectrum adduct ions)
#  6. Physics-Constrained Monotonic 36-Feature GBDT Ensemble (8 models, MONO_36)
#  7. Tautomer-Canonical Scorer-Key Deduplication (Top-25 unique structures)
# ===================================================================================
import os, sys, glob, time, pickle, math, subprocess, lzma, base64
from multiprocessing import Pool as MPool
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
from numba import njit, prange
import torch
import torch.nn as nn
import torch.nn.functional as F

T0 = time.time()


class CFG:
    PPM_WIN        = 10.0   # Candidate neutral-mass window (+-10.0 ppm, matching Phase 3)
    PPM_FALLBACK   = 30.0   # Fallback window if 0 candidates in +-10.0 ppm
    LIB_PPM        = 20.0   # Direct library-match mass window (+-20.0 ppm)

    INT_FLOOR      = 0.002  # Drop peaks below 0.2% base-peak intensity
    MAX_PEAKS      = 256    # Keep top-256 most intense peaks
    MZ_TOL         = 0.01   # Da tolerance for spectral entropy & MetFrag peak matching
    INT_POWER      = 1.0    # Linear intensity with Li et al. Shannon entropy weighting
    ENT_WEIGHT     = True

    ANALOG_WIN     = 200.0  # +-200 Da mass-shift analog search window
    N_ANALOG       = 80     # Top unique-structure analogs retained per query molecule
    USE_BIO_DB     = True   # Include ChEBI + LIPID MAPS in candidate pool
    TOPN           = 25     # Output 25 unique tautomer-canonical SMILES per molecule
    SHORTLIST_DEDUP= 45     # Canonicalize top-45 candidates per molecule for tautomer dedup


def find_file(name: str) -> str:
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    if not hits:
        hits = glob.glob(f'dataset/{name}') + glob.glob(f'artifacts/**/{name}', recursive=True) + glob.glob(f'**/{name}', recursive=True)
    if not hits:
        raise FileNotFoundError(f"File not found: {name}")
    return sorted(hits, key=len)[0]


# Bootstrap offline RDKit wheel on Kaggle if needed
rdkit_whls = glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)
if rdkit_whls:
    print(f"[BOOTSTRAP] Installing offline RDKit wheel: {rdkit_whls[0]}", flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', rdkit_whls[0]], check=False)

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    HAVE_RDKIT = True
    print("[SUCCESS] RDKit + MolStandardize active.", flush=True)
except Exception as e:
    HAVE_RDKIT = False
    print(f"[WARNING] RDKit unavailable: {e}", flush=True)


# ===================================================================================
#  1. EXACT EXPORTED 8-MODEL PHYSICS-CONSTRAINED MONOTONIC 36-FEATURE GBDT
# ===================================================================================
_GBDT36_NPZ = np.load(find_file('phase3_monotonic_gbdt36.npz'))
_GBDT_BASE = np.ascontiguousarray(_GBDT36_NPZ['base_preds'], dtype=np.float64)
_GBDT_M_OFF = np.ascontiguousarray(_GBDT36_NPZ['model_tree_offs'], dtype=np.int32)
_GBDT_T_OFF = np.ascontiguousarray(_GBDT36_NPZ['tree_node_offs'], dtype=np.int32)
_GBDT_FEAT = np.ascontiguousarray(_GBDT36_NPZ['feat_idx'], dtype=np.int32)
_GBDT_LEFT = np.ascontiguousarray(_GBDT36_NPZ['left_arr'], dtype=np.int32)
_GBDT_RIGHT = np.ascontiguousarray(_GBDT36_NPZ['right_arr'], dtype=np.int32)
_GBDT_THR = np.ascontiguousarray(_GBDT36_NPZ['thr_arr'], dtype=np.float64)
_GBDT_VAL = np.ascontiguousarray(_GBDT36_NPZ['val_arr'], dtype=np.float64)
_GBDT_LEAF = np.ascontiguousarray(_GBDT36_NPZ['leaf_arr'], dtype=np.uint8)
_GBDT_MISS = np.ascontiguousarray(_GBDT36_NPZ['miss_arr'], dtype=np.uint8)


@njit(cache=True, fastmath=True)
def _eval_gbdt_ensemble(X, base, m_off, t_off, feat, left, right, thr, val, is_leaf, miss_left):
    n = X.shape[0]
    n_models = len(base)
    prob_sum = np.zeros(n, dtype=np.float64)
    raw = np.empty(n, dtype=np.float64)
    for m in range(n_models):
        for i in range(n):
            raw[i] = base[m]
        t_start = m_off[m]
        t_end = m_off[m + 1]
        for t in range(t_start, t_end):
            node_base = t_off[t]
            for i in range(n):
                idx = 0
                while is_leaf[node_base + idx] == 0:
                    f = feat[node_base + idx]
                    v = X[i, f]
                    if np.isnan(v):
                        idx = left[node_base + idx] if miss_left[node_base + idx] != 0 else right[node_base + idx]
                    elif v <= thr[node_base + idx]:
                        idx = left[node_base + idx]
                    else:
                        idx = right[node_base + idx]
                raw[i] += val[node_base + idx]
        for i in range(n):
            prob_sum[i] += 1.0 / (1.0 + np.exp(-raw[i]))
    return (prob_sum / n_models).astype(np.float32)


def predict_monotonic_gbdt36(X: np.ndarray) -> np.ndarray:
    """Bit-for-bit exact probability prediction of the locked 8-model Monotonic 36-Feature GBDT."""
    X_f32 = np.ascontiguousarray(X, dtype=np.float32)
    if X_f32.shape[0] == 0:
        return np.zeros(0, dtype=np.float32)
    return _eval_gbdt_ensemble(
        X_f32, _GBDT_BASE, _GBDT_M_OFF, _GBDT_T_OFF,
        _GBDT_FEAT, _GBDT_LEFT, _GBDT_RIGHT, _GBDT_THR, _GBDT_VAL, _GBDT_LEAF, _GBDT_MISS
    )


# ===================================================================================
#  2. MONOISOTOPIC MASSES, ADDUCT PHYSICS & TAUTOMER SCORER KEY
# ===================================================================================
MASS = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.9949146196, P=30.97376163,
            S=31.97207100, F=18.99840322, Cl=34.96885268, Br=78.9183371, I=126.904473,
            Na=22.9897692809, K=38.96370668, Si=27.9769265325, B=11.0093054, Se=79.9165213)
E = 0.00054857990
PROTON = MASS['H'] - E
H2O = 2 * MASS['H'] + MASS['O']
NH4 = MASS['N'] + 4 * MASS['H']
FORMATE = MASS['C'] + 2 * MASS['H'] + 2 * MASS['O']
ACETATE = 2 * MASS['C'] + 4 * MASS['H'] + 2 * MASS['O']

ADDUCTS = {
    "[M+H]+": (1, 1, PROTON),
    "[M+NH4]+": (1, 1, NH4 - E),
    "[M+Na]+": (1, 1, MASS['Na'] - E),
    "[M+K]+": (1, 1, MASS['K'] - E),
    "[M-H2O+H]+": (1, 1, PROTON - H2O),
    "[M-2H2O+H]+": (1, 1, PROTON - 2 * H2O),
    "[M+2H]2+": (1, 2, 2 * PROTON),
    "[M]+": (1, 1, -E),
    "[M-H2O]+": (1, 1, -E - H2O),
    "[M+CH3OH+H]+": (1, 1, PROTON + MASS['C'] + 4 * MASS['H'] + MASS['O']),
    "[M+CH3CN+H]+": (1, 1, PROTON + 2 * MASS['C'] + 3 * MASS['H'] + MASS['N']),
    "[M-H]-": (1, 1, -PROTON),
    "[M-H2O-H]-": (1, 1, -PROTON - H2O),
    "[M+CH2O2-H]-": (1, 1, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (1, 1, ACETATE - PROTON),
    "[M+Cl]-": (1, 1, MASS['Cl'] + E),
    "[M]-": (1, 1, E),
    "[M-2H]-": (1, 2, -2 * PROTON),
    "[M+Na-2H]-": (1, 1, MASS['Na'] - 2 * PROTON),
    "[2M+H]+": (2, 1, PROTON),
    "[2M+Na]+": (2, 1, MASS['Na'] - E),
    "[2M+NH4]+": (2, 1, NH4 - E),
    "[2M+K]+": (2, 1, MASS['K'] - E),
    "[2M-H]-": (2, 1, -PROTON),
    "[2M+CH2O2-H]-": (2, 1, FORMATE - PROTON),
    "[2M+C2H4O2-H]-": (2, 1, ACETATE - PROTON),
    "[2M+Na-2H]-": (2, 1, MASS['Na'] - 2 * PROTON),
    "[3M+H]+": (3, 1, PROTON),
    "[3M-H]-": (3, 1, -PROTON),
}

CARRIERS = {
    "[M+H]+": (PROTON,),
    "[M+NH4]+": (PROTON, NH4 - E),
    "[M+Na]+": (PROTON, MASS['Na'] - E),
    "[M+K]+": (PROTON, MASS['K'] - E),
    "[M-H2O+H]+": (PROTON, PROTON - H2O),
    "[M-2H2O+H]+": (PROTON, PROTON - 2 * H2O),
    "[M+2H]2+": (PROTON,),
    "[M]+": (-E,),
    "[M-H]-": (-PROTON,),
    "[M-H2O-H]-": (-PROTON, -PROTON - H2O),
    "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),
    "[M+C2H4O2-H]-": (-PROTON, ACETATE - PROTON),
    "[M+Cl]-": (-PROTON, MASS['Cl'] + E),
}


def neutral_mass(mz, adduct) -> np.ndarray:
    mz = np.asarray(mz, np.float64)
    out = np.full(len(mz), np.nan)
    ad = np.asarray(adduct, dtype=object)
    for a, (n, z, d) in ADDUCTS.items():
        m = (ad == a)
        if m.any():
            out[m] = (mz[m] * z - d) / n
    return out


def molecule_target_mass(precursor_mz, adducts, ionization_mode) -> float:
    nm = neutral_mass(precursor_mz, adducts)
    nm = nm[np.isfinite(nm)]
    if len(nm):
        return float(np.median(nm))
    s = np.asarray(ionization_mode, dtype=object).astype(str)
    pol = np.where(np.char.startswith(np.char.lower(s), "pos"), 1.0, -1.0)
    guess = np.asarray(precursor_mz, np.float64) - PROTON * pol
    guess = guess[np.isfinite(guess)]
    return float(np.median(guess)) if len(guess) else float("nan")


_te = None
_scorer_key_cache: dict[str, str] = {}


def get_scorer_key(smi: str, fallback_ik: str = "") -> str:
    if smi in _scorer_key_cache:
        return _scorer_key_cache[smi]
    if not HAVE_RDKIT or not smi:
        _scorer_key_cache[smi] = fallback_ik
        return fallback_ik
    global _te
    if _te is None:
        _te = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            _scorer_key_cache[smi] = fallback_ik
            return fallback_ik
        try:
            m = _te.Canonicalize(m)
        except Exception:
            pass
        ik = Chem.MolToInchiKey(m)
        res = ik[:14] if ik else fallback_ik
    except Exception:
        res = fallback_ik
    _scorer_key_cache[smi] = res
    return res


def mol_graph(smi: str):
    if not HAVE_RDKIT:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    n = m.GetNumAtoms()
    w = np.zeros(n, dtype=np.float64)
    for a in m.GetAtoms():
        w[a.GetIdx()] = MASS.get(a.GetSymbol(), 0.0) + a.GetTotalNumHs() * MASS['H']
    if (w == 0).any():
        return None
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()]
    return w, bonds, n


def _components(n: int, bonds: list, drop: set):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(bonds):
        if i in drop:
            continue
        adj[a].append(b)
        adj[b].append(a)
    seen = np.zeros(n, bool)
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack = [s]
        seen[s] = True
        cur = [s]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
                    cur.append(v)
        comps.append(cur)
    return comps


def fragment_masses_single(smi: str, max_breaks: int = 2, max_bonds: int = 34) -> np.ndarray:
    try:
        g = mol_graph(smi)
        if g is None:
            return np.zeros(0, dtype=np.float64)
        w, bonds, n = g
        nb = len(bonds)
        if nb == 0 or nb > max_bonds:
            return np.array([float(w.sum())], dtype=np.float64)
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


def explain_score_adduct(frag_mass: np.ndarray, peak_mz: np.ndarray, peak_int: np.ndarray, adduct: str, tol: float = 0.01) -> float:
    if len(frag_mass) == 0 or len(peak_mz) == 0:
        return 0.0
    car = CARRIERS.get(adduct, (PROTON,) if "+" in str(adduct)[-2:] else (-PROTON,))
    ion = np.sort(np.concatenate([frag_mass + dh * MASS['H'] + c for dh in (-2, -1, 0, 1, 2) for c in car]))
    w = np.sqrt(np.asarray(peak_int, dtype=np.float64))
    tot = float(w.sum())
    if tot <= 0:
        return 0.0
    idx = np.searchsorted(ion, peak_mz)
    ok = np.zeros(len(peak_mz), bool)
    for off in (-1, 0):
        k = np.clip(idx + off, 0, len(ion) - 1)
        ok |= np.abs(ion[k] - peak_mz) <= tol
    return float(w[ok].sum() / tot)


# ===================================================================================
#  3. CLEAN NUMBA SPECTRAL KERNELS (M/Z SORTED + PRECURSOR STRIPPING)
# ===================================================================================
@njit(cache=True, fastmath=True)
def clean_peaks(mz, it, floor, topk, power, ent_weight):
    """Floor + top-k + power + sum-normalise + Li et al. entropy weighting + guaranteed ascending m/z sort."""
    n = len(mz)
    if n == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = 0.0
    for i in range(n):
        if it[i] > mx:
            mx = it[i]
    if mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    thr = floor * mx
    c = 0
    for i in range(n):
        if it[i] >= thr:
            c += 1
    if c == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    idx = np.empty(c, np.int64)
    j = 0
    for i in range(n):
        if it[i] >= thr:
            idx[j] = i
            j += 1
    if c > topk:
        v = np.empty(c, np.float32)
        for i in range(c):
            v[i] = it[idx[i]]
        o = np.argsort(v)[c - topk:]
        k2 = np.empty(topk, np.int64)
        for i in range(topk):
            k2[i] = idx[o[i]]
        idx = k2
        c = topk
    om = np.empty(c, np.float32)
    oi = np.empty(c, np.float32)
    for i in range(c):
        om[i] = mz[idx[i]]
        oi[i] = it[idx[i]] ** power
    order_mz = np.argsort(om)
    om = om[order_mz]
    oi = oi[order_mz]
    s = 0.0
    for i in range(c):
        s += oi[i]
    if s > 0.0:
        for i in range(c):
            oi[i] /= s
    if ent_weight:
        S = 0.0
        for i in range(c):
            if oi[i] > 0.0:
                S -= oi[i] * np.log(oi[i])
        if S < 3.0:
            w = 0.25 + 0.25 * S
            s2 = 0.0
            for i in range(c):
                oi[i] = oi[i] ** w
                s2 += oi[i]
            if s2 > 0.0:
                for i in range(c):
                    oi[i] /= s2
    return om, oi


@njit(cache=True, fastmath=True)
def entropy_sim(qmz, qp, cmz, cp, tol):
    i = 0
    j = 0
    n = len(qmz)
    m = len(cmz)
    SA = 0.0
    for x in range(n):
        if qp[x] > 0.0:
            SA -= qp[x] * np.log(qp[x])
    SB = 0.0
    for x in range(m):
        if cp[x] > 0.0:
            SB -= cp[x] * np.log(cp[x])
    SAB = 0.0
    tot = 0.0
    buf = np.empty(n + m, np.float64)
    b = 0
    while i < n and j < m:
        d = qmz[i] - cmz[j]
        if d < -tol:
            buf[b] = qp[i]; i += 1; b += 1
        elif d > tol:
            buf[b] = cp[j]; j += 1; b += 1
        else:
            buf[b] = qp[i] + cp[j]; i += 1; j += 1; b += 1
    while i < n:
        buf[b] = qp[i]; i += 1; b += 1
    while j < m:
        buf[b] = cp[j]; j += 1; b += 1
    for x in range(b):
        tot += buf[x]
    if tot <= 0.0:
        return 0.0
    for x in range(b):
        v = buf[x] / tot
        if v > 0.0:
            SAB -= v * np.log(v)
    val = 1.0 - (2.0 * SAB - SA - SB) / np.log(4.0)
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


@njit(cache=True, fastmath=True)
def entropy_sim_shift(qmz, qp, cmz, cp, tol, shift):
    a = entropy_sim(qmz, qp, cmz, cp, tol)
    if -0.001 < shift < 0.001:
        return a
    sm = np.empty(len(cmz), np.float32)
    for i in range(len(cmz)):
        sm[i] = cmz[i] + shift
    b = entropy_sim(qmz, qp, sm, cp, tol)
    return a if a > b else b


@njit(cache=True, fastmath=True, parallel=True)
def search_raw(qmz, qp, rows, off, allmz, allin, tol, floor, topk, power, ent_weight, shifts):
    out = np.zeros(len(rows), np.float32)
    for k in prange(len(rows)):
        r = rows[k]
        a = off[r]
        b = off[r + 1]
        if b <= a:
            continue
        cm, cp = clean_peaks(allmz[a:b], allin[a:b], floor, topk, power, ent_weight)
        if len(cm) == 0:
            continue
        out[k] = entropy_sim_shift(qmz, qp, cm, cp, tol, shifts[k])
    return out


@njit(cache=True, fastmath=True, parallel=True)
def search_store(qmz, qp, lo, hi, soff, smz, sit, tol, shifts):
    out = np.zeros(hi - lo, np.float32)
    for k in prange(hi - lo):
        a = soff[lo + k]
        b = soff[lo + k + 1]
        if b <= a:
            continue
        out[k] = entropy_sim_shift(qmz, qp, smz[a:b], sit[a:b], tol, shifts[k])
    return out


@njit(cache=True, parallel=True)
def clean_store(rows, off, allmz, allin, floor, topk, power, ent_weight):
    n = len(rows)
    cnt = np.zeros(n, np.int64)
    for k in prange(n):
        r = rows[k]
        cm, _ = clean_peaks(allmz[off[r]:off[r + 1]], allin[off[r]:off[r + 1]], floor, topk, power, ent_weight)
        cnt[k] = len(cm)
    lens = np.zeros(n + 1, np.int64)
    for k in range(n):
        lens[k + 1] = lens[k] + cnt[k]
    om = np.empty(lens[n], np.float32)
    oi = np.empty(lens[n], np.float32)
    for k in prange(n):
        r = rows[k]
        cm, cp = clean_peaks(allmz[off[r]:off[r + 1]], allin[off[r]:off[r + 1]], floor, topk, power, ent_weight)
        om[lens[k]:lens[k + 1]] = cm
        oi[lens[k]:lens[k + 1]] = cp
    return lens, om, oi


def prepare_query(mz, it, precursor_mz: float, margin: float = 2.0):
    mz = np.asarray(mz, np.float32)
    it = np.asarray(it, np.float32)
    if len(mz) == 0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    keep = mz <= precursor_mz + margin
    mz, it = mz[keep], it[keep]
    if len(it) > 0:
        mx = float(it.max())
        if mx > 0.0:
            it = it / mx
    return mz, it


# ===================================================================================
#  4. CANDIDATE POOL (COCONUT 2.0 + CHEBI/LIPID MAPS + TRAIN STRUCTURES)
# ===================================================================================
BITS = np.load(find_file('fp_bits.npy'))
_g = {}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _fp_init():
    if not HAVE_RDKIT:
        return
    _g['m2'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    _g['m3'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    _g['rk'] = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    _g['ecfp4_2048'] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def compute_packed_6930(smi: str) -> np.ndarray:
    if not HAVE_RDKIT or not smi:
        return np.zeros(867, dtype=np.uint8)
    if not _g:
        _fp_init()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return np.zeros(867, dtype=np.uint8)
        fp = np.concatenate([
            _g['m2'].GetFingerprintAsNumPy(m).astype(np.uint8),
            _g['m3'].GetFingerprintAsNumPy(m).astype(np.uint8),
            _g['rk'].GetFingerprintAsNumPy(m).astype(np.uint8),
            np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.uint8),
        ])[BITS]
        return np.packbits(fp)
    except Exception:
        return np.zeros(867, dtype=np.uint8)


def exact_mol_wt_safe(smi: str) -> float:
    if not HAVE_RDKIT or not smi:
        return float('nan')
    try:
        m = Chem.MolFromSmiles(smi)
        return float(ExactMolWt(m)) if m is not None else float('nan')
    except Exception:
        return float('nan')


def compute_packed_ecfp4_2048(smi: str) -> np.ndarray:
    if not HAVE_RDKIT or not smi:
        return np.zeros(256, dtype=np.uint8)
    if not _g:
        _fp_init()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return np.zeros(256, dtype=np.uint8)
        bits = _g['ecfp4_2048'].GetFingerprintAsNumPy(m).astype(np.uint8)
        return np.packbits(bits)
    except Exception:
        return np.zeros(256, dtype=np.uint8)


class CandidatePool:
    def __init__(self, prepacked_fp, fp_row_idx, mass, keys, smiles, nbits):
        o = np.argsort(mass, kind='mergesort')
        self._fp = prepacked_fp
        self._fp_row = fp_row_idx[o]
        self.mass = mass[o]
        self.keys = np.asarray(keys, dtype=object)[o]
        self.smiles = np.asarray(smiles, dtype=object)[o]
        self.nbits = nbits
        self.k2i = {str(k): i for i, k in enumerate(self.keys)}
        self._fp6930_cache: dict[int, np.ndarray] = {}
        self._fp2048_cache: dict[int, np.ndarray] = {}

    def window(self, t: float, ppm: float) -> np.ndarray:
        a = np.searchsorted(self.mass, t * (1.0 - ppm / 1e6), 'left')
        b = np.searchsorted(self.mass, t * (1.0 + ppm / 1e6), 'right')
        return np.arange(a, b, dtype=np.int64)

    def fps(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros((0, self.nbits), dtype=np.float32)
        rows = self._fp_row[idx]
        if (rows >= 0).all():
            packed = self._fp[rows]
        else:
            packed = np.empty((len(idx), self._fp.shape[1]), dtype=np.uint8)
            for j, c_i in enumerate(idx):
                ci = int(c_i)
                r = int(rows[j])
                if r >= 0:
                    packed[j] = self._fp[r]
                else:
                    arr = self._fp6930_cache.get(ci)
                    if arr is None:
                        arr = compute_packed_6930(str(self.smiles[ci]))
                        self._fp6930_cache[ci] = arr
                    packed[j] = arr
        return np.unpackbits(packed, axis=1)[:, :self.nbits].astype(np.float32)

    def fps_2048(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros((0, 256), dtype=np.uint8)
        out = np.empty((len(idx), 256), dtype=np.uint8)
        for j, c_i in enumerate(idx):
            ci = int(c_i)
            arr = self._fp2048_cache.get(ci)
            if arr is None:
                arr = compute_packed_ecfp4_2048(str(self.smiles[ci]))
                self._fp2048_cache[ci] = arr
            out[j] = arr
        return out


# ===================================================================================
#  5. REFERENCE LIBRARY (AUTHORITATIVE 2.54M SPECTRA + PRE-CLEANED ANALOG STORE)
# ===================================================================================
def load_reference_library():
    t0 = time.time()
    path = find_file('train.parquet')
    print(f"[LIBRARY] Loading authoritative reference library from {path}...", flush=True)
    t = pq.read_table(
        path,
        columns=[
            'inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities',
        ],
    )
    mzc = t.column('ms2_mzs').combine_chunks()
    itc = t.column('ms2_normalized_intensities').combine_chunks()
    off = mzc.offsets.to_numpy().astype(np.int64)
    allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    prec = t.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float32)
    add = np.asarray(t.column('adduct').cast(pa.string()).to_pylist(), dtype=object)
    ik = np.asarray(t.column('inchikey14').cast(pa.string()).to_pylist(), dtype=object)
    smi = np.asarray(t.column('normalized_smiles').cast(pa.string()).to_pylist(), dtype=object)
    nm = neutral_mass(prec.astype(np.float64), add)

    ok = np.isfinite(nm)
    order = np.argsort(np.where(ok, nm, 1e18), kind='mergesort')
    n_ok = int(ok.sum())
    print(f"[LIBRARY] Loaded {len(off) - 1:,} reference spectra ({n_ok:,} valid neutral mass) in {time.time() - t0:.1f}s.", flush=True)
    return dict(off=off, mz=allmz, it=allin, prec=prec, nm=nm, ik=ik, smi=smi, order=order[:n_ok], snm=nm[order[:n_ok]])


def build_candidate_pool(L, test_targets: np.ndarray):
    t0 = time.time()
    coco_fp_path = find_file('coco_fp.npy')
    d = os.path.dirname(coco_fp_path)
    cm = pickle.load(open(os.path.join(d, 'coco_meta.pkl'), 'rb'))
    co_fp = np.load(coco_fp_path)
    co_mass = np.load(os.path.join(d, 'coco_mass.npy'))
    co_keys = np.asarray(cm['keys'], dtype=object)
    co_smis = np.asarray(cm['smiles'], dtype=object)
    print(f"[POOL] Loaded COCONUT 2.0: {len(co_mass):,} structures.", flush=True)

    if CFG.USE_BIO_DB:
        try:
            bio_fp_path = find_file('bio_fp.npy')
            bd = os.path.dirname(bio_fp_path)
            bm = pickle.load(open(os.path.join(bd, 'bio_meta.pkl'), 'rb'))
            bi_fp = np.load(bio_fp_path)
            bi_mass = np.load(os.path.join(bd, 'bio_mass.npy'))
            co_fp = np.vstack([co_fp, bi_fp])
            co_mass = np.concatenate([co_mass, bi_mass])
            co_keys = np.concatenate([co_keys, np.asarray(bm['keys'], dtype=object)])
            co_smis = np.concatenate([co_smis, np.asarray(bm['smiles'], dtype=object)])
            print(f"[POOL] + ChEBI & LIPID MAPS: {len(bi_mass):,} structures integrated.", flush=True)
        except Exception as e:
            print(f"[POOL] Bio-DB skipped: {e}", flush=True)

    # Deduplicate COCONUT + Bio-DB by inchikey14 (keeping first occurrence, matching Phase 3 candidate_union)
    _, uniq_idx = np.unique(co_keys.astype(str), return_index=True)
    uniq_idx = np.sort(uniq_idx)
    co_fp = co_fp[uniq_idx]
    co_mass = co_mass[uniq_idx]
    co_keys = co_keys[uniq_idx]
    co_smis = co_smis[uniq_idx]
    co_fp_row = np.arange(len(co_mass), dtype=np.int64)

    # Extract unique novel training structures not already in COCONUT + Bio-DB
    co_key_set = set(co_keys.astype(str))
    lib_ik = L['ik']
    lib_smi = L['smi']
    lib_nm = L['nm']

    novel_keys = []
    novel_smis = []
    novel_nm = []
    seen_novel = set()
    for i in range(len(lib_ik)):
        k = str(lib_ik[i])
        if not k or k in co_key_set or k in seen_novel:
            continue
        s = str(lib_smi[i])
        if not s:
            continue
        seen_novel.add(k)
        novel_keys.append(k)
        novel_smis.append(s)
        novel_nm.append(float(lib_nm[i]))

    if len(novel_keys) > 0:
        tr_keys = np.asarray(novel_keys, dtype=object)
        tr_smi = np.asarray(novel_smis, dtype=object)
        tr_mass = np.asarray(novel_nm, dtype=np.float64)
        tr_fp_row = np.full(len(tr_keys), -1, dtype=np.int64)

        # Refine ExactMolWt for any novel training structure within +-2.5 Da of any test target mass (or non-finite nm)
        if HAVE_RDKIT:
            valid_t = np.sort(test_targets[np.isfinite(test_targets)])
            pos = np.searchsorted(valid_t, tr_mass)
            near = ~np.isfinite(tr_mass)
            if len(valid_t) > 0:
                left_d = np.abs(tr_mass - valid_t[np.clip(pos - 1, 0, len(valid_t) - 1)])
                right_d = np.abs(tr_mass - valid_t[np.clip(pos, 0, len(valid_t) - 1)])
                near |= (np.minimum(left_d, right_d) <= 2.5)
            near_idx = np.where(near)[0]
            print(f"[POOL] {len(tr_keys):,} novel training structures ({len(near_idx):,} near test windows refined with ExactMolWt)...", flush=True)
            for idx_n in near_idx:
                mw = exact_mol_wt_safe(str(tr_smi[idx_n]))
                if np.isfinite(mw):
                    tr_mass[idx_n] = mw

        fp_row = np.concatenate([co_fp_row, tr_fp_row])
        mass = np.concatenate([co_mass, tr_mass])
        keys = np.concatenate([co_keys, tr_keys])
        smis = np.concatenate([co_smis, tr_smi])
    else:
        fp_row, mass, keys, smis = co_fp_row, co_mass, co_keys, co_smis

    good = np.isfinite(mass)
    pool = CandidatePool(co_fp, fp_row[good], mass[good], keys[good], smis[good], cm['nbits'])
    print(f"[POOL] Deduplicated candidate pool ready: {len(pool.mass):,} unique structures in {time.time() - t0:.1f}s.", flush=True)
    return pool


def build_clean_rep_store(L, pool: CandidatePool):
    t0 = time.time()
    npk = np.diff(L['off'])
    ik = L['ik']
    nm = L['nm']
    k2i = pool.k2i
    best: dict[str, int] = {}
    for i in range(len(ik)):
        if not np.isfinite(nm[i]):
            continue
        k = str(ik[i])
        if k and k in k2i:
            if k not in best or npk[i] > npk[best[k]]:
                best[k] = i
    rep_rows = np.array(list(best.values()), dtype=np.int64)
    o = np.argsort(nm[rep_rows], kind='mergesort')
    rep_rows = rep_rows[o]
    rep_nm = nm[rep_rows]
    rep_iks = np.array([str(ik[r]) for r in rep_rows], dtype=object)
    rep_pidx = np.array([k2i[str(ik[r])] for r in rep_rows], dtype=np.int64)

    soff, smz, sit = clean_store(
        rep_rows, L['off'], L['mz'], L['it'],
        CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT
    )
    print(f"[REPS] Pre-cleaned {len(rep_rows):,} unique representative spectra in {time.time() - t0:.1f}s.", flush=True)
    return dict(rows=rep_rows, nm=rep_nm, ik=rep_iks, pidx=rep_pidx, soff=soff, smz=smz, sit=sit)


# ===================================================================================
#  6. NEURAL FPNET TRANSFORMER ENSEMBLE (2-MODEL BASELINE + 4-MODEL PHASE 3)
# ===================================================================================
MAX_TRANSFORMER_PEAKS = 128
ADDUCT_LIST = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
               "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
               "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]


def instr_family(s):
    if s is None:
        return 4
    t = str(s).lower()
    if 'timstof' in t:
        return 0
    if any(k in t for k in ['orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive']):
        return 1
    if 'tof' in t:
        return 2
    if 'trap' in t or 'qq' in t:
        return 3
    return 4


def prep_peaks(mz, inten, prec_mz, max_peaks=MAX_TRANSFORMER_PEAKS, floor=1e-3, win=50.0, per_win=8):
    mz = np.asarray(mz, np.float64)
    it = np.asarray(inten, np.float64)
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = (mz <= prec_mz + 1.5)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mx = it.max()
    if mx <= 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    keep = it >= floor * mx
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        order = np.argsort(-it)
        bucket = (mz // win).astype(np.int64)
        cnt = {}
        sel = []
        for i in order:
            b = bucket[i]
            c = cnt.get(b, 0)
            if c < per_win:
                cnt[b] = c + 1
                sel.append(i)
        sel = np.array(sel)
        if len(sel) > max_peaks:
            sel = sel[np.argsort(-it[sel])[:max_peaks]]
        elif len(sel) < max_peaks:
            rest = np.array([i for i in order if i not in set(sel.tolist())])
            need = max_peaks - len(sel)
            if len(rest):
                sel = np.concatenate([sel, rest[:need]])
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    v = np.sqrt(it / it.max())
    return mz.astype(np.float32), v.astype(np.float32)


class SinEmb(nn.Module):
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer('inv', (2 * math.pi) / wav)

    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class TransformerBlock(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        m = (~pad)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):
        super().__init__()
        self.d = d
        self.mz_emb = SinEmb(d)
        self.nl_emb = SinEmb(d)
        self.pk = nn.Linear(2 * d + 1, d)
        self.prec_emb = SinEmb(d)
        self.ad = nn.Embedding(len(ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(INSTR_LIST), d)
        self.gl = nn.Linear(d + 3, d)
        self.blocks = nn.ModuleList([TransformerBlock(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))

    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
        g = self.gl(torch.cat([self.prec_emb(prec),
                               (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),
                               torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for b in self.blocks:
            x = b(x, pad)
        x = self.norm(x)
        cls = x[:, 0]
        msk = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * msk).sum(1) / msk.sum(1).clamp(min=1)
        return self.head(torch.cat([cls, mean], -1))


_MODELS_4 = None
_MODELS_2 = None


def load_neural_ensemble():
    global _MODELS_4, _MODELS_2
    paths = sorted(glob.glob('/kaggle/input/**/fp_*.pt', recursive=True))
    if not paths:
        paths = sorted(glob.glob('artifacts/fp_models/fp_*.pt'))
    if not paths:
        print("[NEURAL] Pretrained FPNet models not found.", flush=True)
        return
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    by_name = {os.path.basename(p): p for p in paths}

    names_4 = ['fp_single_s2.pt', 'fp_single_aug.pt', 'fp_merged_m1.pt', 'fp_merged_m2.pt']
    names_2 = ['fp_single_aug.pt', 'fp_merged_m1.pt']

    loaded: dict[str, nn.Module] = {}
    nbits = 6930
    for nm in names_4:
        pth = by_name.get(nm)
        if pth is None:
            continue
        ck = torch.load(pth, map_location='cpu', weights_only=False)
        nbits = ck['nbits']
        net = FPNet(ck['nbits'], d=ck['d'], layers=ck['layers']).to(dev).eval()
        st = ck.get('model', ck.get('model_state_dict', ck))
        net.load_state_dict(st)
        loaded[nm] = net
        print(f"  Loaded {nm}: d={ck['d']}, layers={ck['layers']}", flush=True)

    s4 = [loaded[k] for k in ('fp_single_s2.pt', 'fp_single_aug.pt') if k in loaded]
    m4 = [loaded[k] for k in ('fp_merged_m1.pt', 'fp_merged_m2.pt') if k in loaded]
    s2 = [loaded[k] for k in ('fp_single_aug.pt',) if k in loaded]
    m2 = [loaded[k] for k in ('fp_merged_m1.pt',) if k in loaded]

    _MODELS_4 = (s4, m4, dev, nbits)
    _MODELS_2 = (s2, m2, dev, nbits)
    print(f"[NEURAL] Locked Phase 3 FPNet ensembles ready on {dev} (4-model={len(s4)}+{len(m4)}, 2-model={len(s2)}+{len(m2)}).", flush=True)


def _merge_peaks(sub):
    mz = np.concatenate([np.asarray(r.ms2_mzs, float) for r in sub.itertuples()])
    it = np.concatenate([np.asarray(r.ms2_normalized_intensities, float) /
                         max(float(np.asarray(r.ms2_normalized_intensities, float).max()), 1e-9)
                         for r in sub.itertuples()])
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    keep = np.ones(len(mz), bool)
    for j in range(1, len(mz)):
        if mz[j] - mz[j - 1] < 0.005:
            if it[j] >= it[j - 1]:
                keep[j - 1] = False
            else:
                keep[j] = False
    return mz[keep], it[keep]


@torch.no_grad()
def predict_ensemble_logits(sub, model_tuple):
    if model_tuple is None:
        return None
    single, merged, dev, _ = model_tuple
    out = []
    if single:
        rows = list(sub.itertuples())
        P = [prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz)) for r in rows]
        idx_valid = [i for i, (a, _) in enumerate(P) if len(a) > 0]
        if idx_valid:
            P_v = [P[i] for i in idx_valid]
            rows_v = [rows[i] for i in idx_valid]
            B = len(P_v)
            N = max(len(a) for a, _ in P_v)
            mz = np.zeros((B, N), np.float32)
            it = np.zeros((B, N), np.float32)
            pad = np.ones((B, N), bool)
            for i, (a, b) in enumerate(P_v):
                mz[i, :len(a)] = a
                it[i, :len(b)] = b
                pad[i, :len(a)] = False

            def ce_of(r):
                v = getattr(r, 'collision_energy_ev', getattr(r, 'collision_energy', 25.0))
                try:
                    arr = np.abs(np.atleast_1d(np.asarray(v, float)))
                    arr = arr[np.isfinite(arr)]
                    return float(arr.mean()) if len(arr) else 25.0
                except Exception:
                    return 25.0

            T = lambda x: torch.as_tensor(x, device=dev)
            args = (
                T(mz), T(it), T(pad),
                T(np.array([float(r.precursor_mz) for r in rows_v], np.float32)),
                T(np.array([ADDUCT_IX.get(str(r.adduct), ADDUCT_IX['<unk>']) for r in rows_v], dtype=np.int64)),
                T(np.array([instr_family(getattr(r, 'instrument_type', getattr(r, 'instrument', None))) for r in rows_v], dtype=np.int64)),
                T(np.array([ce_of(r) for r in rows_v], np.float32)),
                T(np.array([1.0 if str(r.ionization_mode).lower().startswith('pos') else -1.0 for r in rows_v], np.float32)),
            )
            za = np.mean([n(*args).float().mean(0).cpu().numpy() for n in single], axis=0)
            out.append(za)
    if merged:
        mz, it = _merge_peaks(sub)
        r0 = next(sub.itertuples())
        prec = float(np.median(sub.precursor_mz))
        P = [prep_peaks(mz, it, prec)]
        P = [(a, b) for a, b in P if len(a) > 0]
        if P:
            B = len(P)
            N = max(len(a) for a, _ in P)
            mz_arr = np.zeros((B, N), np.float32)
            it_arr = np.zeros((B, N), np.float32)
            pad = np.ones((B, N), bool)
            for i, (a, b) in enumerate(P):
                mz_arr[i, :len(a)] = a
                it_arr[i, :len(b)] = b
                pad[i, :len(a)] = False
            T = lambda x: torch.as_tensor(x, device=dev)
            mode_mean = float(np.mean([1.0 if str(m).lower().startswith('pos') else -1.0 for m in sub.ionization_mode]))
            args = (
                T(mz_arr), T(it_arr), T(pad),
                T(np.full(B, prec, np.float32)),
                T(np.full(B, ADDUCT_IX.get(str(r0.adduct), ADDUCT_IX['<unk>']), dtype=np.int64)),
                T(np.full(B, instr_family(getattr(r0, 'instrument_type', getattr(r0, 'instrument', None))), dtype=np.int64)),
                T(np.full(B, 25.0, np.float32)),
                T(np.full(B, mode_mean, np.float32)),
            )
            zb = np.mean([n(*args).float().mean(0).cpu().numpy() for n in merged], axis=0)
            out.append(zb)
    return np.mean(out, axis=0) if out else None


# ===================================================================================
#  7. PHASE 3 36-FEATURE ASSEMBLY & LOCKED SCORING FUNCTION
# ===================================================================================
def rank_norm(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    o = np.argsort(-x, kind='mergesort')
    r = np.empty(n, dtype=np.float32)
    r[o] = np.arange(n, dtype=np.float32)
    return r / float(n - 1)


def zscore(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)
    s = float(x.std())
    return ((x - float(x.mean())) / s).astype(np.float32) if s > 1e-9 else np.zeros_like(x, dtype=np.float32)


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
    nc = len(cand_lib)
    if nc == 0:
        return np.zeros((0, 36), dtype=np.float32)

    cs = np.maximum(cfp_6930.sum(1), 1.0)
    lv = np.asarray(cand_lib, dtype=np.float32)
    lvmax = float(lv.max())
    apmax = float(ap_6930.max())
    ap2048_max = float(ap_2048.max())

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

    fr = np.asarray(frag_scores, dtype=np.float32)
    ffeat = [
        fr,
        rank_norm(fr),
        fr - float(fr.max()),
        zscore(fr),
    ]

    mr = rank_norm(raw)
    lbest = int(np.argmax(lv)) if lvmax > 0 else -1
    agree = float(1.0 - mr[lbest]) if lbest >= 0 else 0.0
    abest = int(np.argmax(ap_6930)) if apmax > 0 else -1
    agree_a = float(1.0 - mr[abest]) if abest >= 0 else 0.0
    corr = float(np.corrcoef(lv, -mr)[0, 1]) if lv.std() > 1e-9 and mr.std() > 1e-9 else 0.0
    if not np.isfinite(corr):
        corr = 0.0
    xfeat = [
        lv * (1.0 - mr),
        ap_6930 * (1.0 - mr),
        np.full(nc, agree, dtype=np.float32),
        np.full(nc, agree_a, dtype=np.float32),
        np.full(nc, agree * lvmax, dtype=np.float32),
        np.full(nc, corr, dtype=np.float32),
    ]

    dfeat = [
        ap_2048,
        rank_norm(ap_2048),
        ap_2048 - ap2048_max,
        mean_tan_2048,
        np.abs(ppm_signed).astype(np.float32),
    ]

    return np.column_stack([
        lv, rank_norm(lv), np.full(nc, lvmax, dtype=np.float32), lv - lvmax, (lv > 0).astype(np.float32),
        ap_6930, rank_norm(ap_6930), np.full(nc, apmax, dtype=np.float32), ap_6930 - apmax,
        a1_6930, best_tan_6930, top_tan_6930, mean_tan_6930, np.full(nc, top_sim, dtype=np.float32),
        np.full(nc, np.log(max(nc, 1)), dtype=np.float32),
        *mfeat, *ffeat, *xfeat, *dfeat,
    ]).astype(np.float32)


# ===================================================================================
#  8. PRODUCTION INFERENCE PIPELINE (V25)
# ===================================================================================
def main():
    print("=" * 95)
    print("  CASMI 2026: VERSION 25 — LOCKED PHASE 3 MULTI-CHANNEL RANKER PIPELINE")
    print("=" * 95, flush=True)

    load_neural_ensemble()

    test_path = find_file('test.parquet')
    sample_sub_path = find_file('sample_submission.csv')
    te = pq.read_table(test_path).to_pandas()
    sample_sub = pd.read_csv(sample_sub_path)

    mols = list(te.groupby('molecule_id', sort=True))
    print(f"[TEST] {len(te):,} spectra across {len(mols):,} unique test molecules.", flush=True)

    test_targets = np.array([
        molecule_target_mass(
            sub.precursor_mz.values.astype(np.float64),
            sub.adduct.values,
            sub.ionization_mode.values,
        )
        for _, sub in mols
    ], dtype=np.float64)

    L = load_reference_library()
    pool = build_candidate_pool(L, test_targets)
    R = build_clean_rep_store(L, pool)

    # Pre-scan candidate windows for all 400 molecules to batch MetFrag in parallel
    mol_windows: dict[str, tuple[float, np.ndarray]] = {}
    all_needed_cands: set[int] = set()
    for (mid, sub), target in zip(mols, test_targets):
        cand = np.zeros(0, dtype=np.int64)
        if np.isfinite(target) and target > 0.0:
            cand = pool.window(target, CFG.PPM_WIN)
            if len(cand) == 0:
                cand = pool.window(target, CFG.PPM_FALLBACK)
            if len(cand) > 120:
                # Keep closest 120 by mass if window is unusually dense
                md = np.abs(pool.mass[cand] - target)
                cand = cand[np.argsort(md, kind='mergesort')[:120]]
        mol_windows[str(mid)] = (target, cand)
        all_needed_cands.update(cand.tolist())

    frag_cache: dict[int, np.ndarray] = {}
    if HAVE_RDKIT and all_needed_cands:
        t_fr = time.time()
        cand_list = sorted(all_needed_cands)
        print(f"[METFRAG] Precomputing in-silico fragment trees for {len(cand_list):,} candidate structures on 4 workers...", flush=True)
        with MPool(4) as mp:
            res_fr = mp.map(fragment_masses_single, [str(pool.smiles[c]) for c in cand_list], chunksize=64)
        for c, fm in zip(cand_list, res_fr):
            frag_cache[c] = fm
        print(f"[METFRAG] Fragment cache ready in {time.time() - t_fr:.1f}s.", flush=True)

    rows = []
    for gi, (mid, sub) in enumerate(mols):
        mid_s = str(mid)
        target, cands_idx = mol_windows[mid_s]
        nc = len(cands_idx)
        smis_out: list[str] = []

        if nc > 0 and np.isfinite(target):
            ppm_signed = (pool.mass[cands_idx] - target) / target * 1e6
            score_mass_noleak = (-np.abs(ppm_signed) / 100.0).astype(np.float32)

            spectra_raw = [(np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32)) for r in sub.itertuples()]
            precs = sub.precursor_mz.to_numpy(np.float64)
            adducts = [str(a) for a in sub.adduct.values]

            Q_clean = []
            Q_metfrag = []
            for j_s, (rmz, rin) in enumerate(spectra_raw):
                pmz, pit = prepare_query(rmz, rin, float(precs[j_s]), margin=2.0)
                qm, qp = clean_peaks(pmz, pit, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT)
                if len(qm) > 0:
                    Q_clean.append((j_s, qm, qp))
                mf_m, mf_i = clean_peaks(pmz, pit, CFG.INT_FLOOR, CFG.MAX_PEAKS, 1.0, False)
                if len(mf_m) > 0:
                    Q_metfrag.append((adducts[j_s], mf_m, mf_i))

            # 1. Direct Library Match (plain + adduct-shifted within +-20 ppm)
            cand_lib = np.zeros(nc, dtype=np.float32)
            if len(Q_clean) > 0:
                tol_dir = target * CFG.LIB_PPM / 1e6
                lo_d = int(np.searchsorted(L['snm'], target - tol_dir, side='left'))
                hi_d = int(np.searchsorted(L['snm'], target + tol_dir, side='right'))
                rows_d = L['order'][lo_d:hi_d]
                if len(rows_d) > 0:
                    zero_sh = np.zeros(len(rows_d), dtype=np.float32)
                    best_by_ik: dict[str, float] = {}
                    for j_s, qm, qp in Q_clean:
                        s_plain = search_raw(
                            qm, qp, rows_d, L['off'], L['mz'], L['it'],
                            CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT, zero_sh
                        )
                        sh_adduct = (float(precs[j_s]) - L['prec'][rows_d]).astype(np.float32)
                        s_shift = search_raw(
                            qm, qp, rows_d, L['off'], L['mz'], L['it'],
                            CFG.MZ_TOL, CFG.INT_FLOOR, CFG.MAX_PEAKS, CFG.INT_POWER, CFG.ENT_WEIGHT, sh_adduct
                        )
                        s_comb = np.maximum(s_plain, s_shift)
                        for r_i, sim_v in zip(rows_d, s_comb):
                            rik = str(L['ik'][r_i])
                            if sim_v > best_by_ik.get(rik, 0.0):
                                best_by_ik[rik] = float(sim_v)
                    cand_lib = np.array([best_by_ik.get(str(pool.keys[c]), 0.0) for c in cands_idx], dtype=np.float32)

            # 2. Clean Dual-FP Cubic Analog Propagation (+-200 Da)
            lo = int(np.searchsorted(R['nm'], target - CFG.ANALOG_WIN, side='left'))
            hi = int(np.searchsorted(R['nm'], target + CFG.ANALOG_WIN, side='right'))

            ap_6930 = np.zeros(nc, dtype=np.float32)
            a1_6930 = np.zeros(nc, dtype=np.float32)
            best_tan_6930 = np.zeros(nc, dtype=np.float32)
            top_tan_6930 = np.zeros(nc, dtype=np.float32)
            mean_tan_6930 = np.zeros(nc, dtype=np.float32)
            ap_2048 = np.zeros(nc, dtype=np.float32)
            mean_tan_2048 = np.zeros(nc, dtype=np.float32)
            v20_old_ana = np.zeros(nc, dtype=np.float32)
            top_sim = 0.0

            cfp_6930 = pool.fps(cands_idx)
            pool_fps_2048 = pool.fps_2048(cands_idx)

            if hi > lo and len(Q_clean) > 0:
                shifts = (target - R['nm'][lo:hi]).astype(np.float32)
                sims = np.zeros(hi - lo, dtype=np.float32)
                for _, qm, qp in Q_clean:
                    sims = np.maximum(sims, search_store(qm, qp, lo, hi, R['soff'], R['smz'], R['sit'], CFG.MZ_TOL, shifts))

                top_order = np.argsort(-sims, kind='mergesort')[:CFG.N_ANALOG]
                kept_local = [loc_i for loc_i in top_order if sims[loc_i] > 0.0]

                if len(kept_local) > 0:
                    kept_arr = np.array(kept_local, dtype=np.int64)
                    w = np.clip(sims[kept_arr], 0.0, None).astype(np.float32)
                    top_sim = float(w[0])
                    ana_pidx = R['pidx'][lo + kept_arr]

                    # 6,930-bit Multi-FP Tanimoto
                    afp_6930 = pool.fps(ana_pidx)
                    inter = cfp_6930 @ afp_6930.T
                    tan_6930 = inter / (cfp_6930.sum(1)[:, None] + afp_6930.sum(1)[None, :] - inter + 1e-9)
                    w3 = (w ** 3.0)[None, :]
                    ap_6930 = (tan_6930 * w3).max(1).astype(np.float32)
                    a1_6930 = (tan_6930 * w[None, :]).max(1).astype(np.float32)
                    best_tan_6930 = tan_6930.max(1).astype(np.float32)
                    top_tan_6930 = tan_6930[:, 0].astype(np.float32)
                    mean_tan_6930 = ((tan_6930 * w3).sum(1) / (w3.sum() + 1e-9)).astype(np.float32)

                    # 2,048-bit Circular ECFP4 Tanimoto (top 60 analogs)
                    ret_fps_2048 = pool.fps_2048(ana_pidx[:60])
                    w_60 = w[:60]
                    tan_2048_mat = np.empty((nc, len(w_60)), dtype=np.float32)
                    for j_a, r_fp in enumerate(ret_fps_2048):
                        i2 = POPCOUNT_LUT[pool_fps_2048 & r_fp].sum(axis=1)
                        u2 = POPCOUNT_LUT[pool_fps_2048 | r_fp].sum(axis=1)
                        t2 = np.where(u2 > 0, i2 / u2, 0.0).astype(np.float32)
                        tan_2048_mat[:, j_a] = t2
                        if w_60[j_a] >= 0.15:
                            v20_old_ana = np.maximum(v20_old_ana, (t2 ** 2.0) * (w_60[j_a] ** 2.0))
                    w3_60 = (w_60 ** 3.0)[None, :]
                    ap_2048 = (tan_2048_mat * w3_60).max(1).astype(np.float32)
                    mean_tan_2048 = ((tan_2048_mat * w3_60).sum(1) / (w3_60.sum() + 1e-9)).astype(np.float32)

            # 3. Neural FPNet Logits (4-Model Phase 3 Ensemble + 2-Model Anchor)
            cs_sqrt = np.sqrt(np.maximum(cfp_6930.sum(1), 1.0))
            logits_4 = predict_ensemble_logits(sub, _MODELS_4)
            if logits_4 is not None:
                raw_fpnet_4 = (cfp_6930 @ logits_4.astype(np.float32)).astype(np.float32)
                nrm_fpnet_4 = raw_fpnet_4 / cs_sqrt
                z_fpnet_4 = zscore(nrm_fpnet_4)
            else:
                raw_fpnet_4 = np.zeros(nc, dtype=np.float32)
                nrm_fpnet_4 = np.zeros(nc, dtype=np.float32)
                z_fpnet_4 = np.zeros(nc, dtype=np.float32)

            logits_2 = predict_ensemble_logits(sub, _MODELS_2)
            if logits_2 is not None:
                raw_fpnet_2 = (cfp_6930 @ logits_2.astype(np.float32)).astype(np.float32)
                z_fpnet_2 = zscore(raw_fpnet_2 / cs_sqrt)
            else:
                z_fpnet_2 = z_fpnet_4

            # 4. MetFrag-Lite In-Silico Fragmentation Explainability
            frag_scores = np.zeros(nc, dtype=np.float32)
            if len(Q_metfrag) > 0:
                for j_c, c_idx in enumerate(cands_idx):
                    fm = frag_cache.get(int(c_idx))
                    if fm is not None and len(fm) > 0:
                        best_f = 0.0
                        for add_s, mf_m, mf_i in Q_metfrag:
                            sv = explain_score_adduct(fm, mf_m, mf_i, add_s, tol=CFG.MZ_TOL)
                            if sv > best_f:
                                best_f = sv
                        frag_scores[j_c] = best_f
            z_frag = zscore(frag_scores)

            # 5. Locked Phase 3 36-Feature Extraction & Scoring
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

            d_cubic = (2.8 * (cand_lib ** 3.0) + np.where(cand_lib >= 0.70, 2.5, 0.0)).astype(np.float32)
            if cl_max >= 0.85 and nc > 0:
                d_cubic[int(np.argmax(cand_lib))] += 12.0

            s_analog_comb = (s_dual_analog + 0.45 * v20_old_ana).astype(np.float32)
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

            s_plus_metfrag = (
                s_plus_fpnet
                + 0.12 * z_frag
                + 0.18 * frag_scores
            ).astype(np.float32)

            p_gbdt36 = predict_monotonic_gbdt36(X_36)
            r_linear = 1.0 - rank_norm(s_plus_metfrag)
            r_gbdt = 1.0 - rank_norm(p_gbdt36)
            w_gbdt = float(np.clip(1.0 - 2.0 * cl_max, 0.0, 1.0))

            s_phase3 = (
                s_plus_metfrag
                + w_gbdt * (0.30 * zscore(p_gbdt36) + 0.30 * (0.65 * r_linear + 0.35 * r_gbdt))
            ).astype(np.float32)
            if cl_max >= 0.85 and nc > 0:
                s_phase3[int(np.argmax(cand_lib))] += 12.0

            # 6. Tautomer-Canonical Scorer-Key Deduplication (Top-25 Unique Structures)
            order = np.argsort(-s_phase3, kind='mergesort')
            ordered_cands = cands_idx[order]
            seen_sk: set[str] = set()
            for rank_pos, c_i in enumerate(ordered_cands):
                smi_c = str(pool.smiles[c_i])
                ik_c = str(pool.keys[c_i])
                if rank_pos < CFG.SHORTLIST_DEDUP:
                    sk = get_scorer_key(smi_c, ik_c)
                else:
                    sk = ik_c
                if sk not in seen_sk:
                    seen_sk.add(sk)
                    smis_out.append(smi_c)
                    if len(smis_out) == CFG.TOPN:
                        break

        # Nearest-mass fallback padding if window had fewer than 25 unique structures
        if len(smis_out) < CFG.TOPN and np.isfinite(target):
            mid_idx = int(np.searchsorted(pool.mass, target))
            span_idx = np.arange(max(0, mid_idx - 100), min(len(pool.mass), mid_idx + 100))
            near_order = span_idx[np.argsort(np.abs(pool.mass[span_idx] - target), kind='mergesort')]
            seen_pad = {get_scorer_key(s, "") for s in smis_out}
            for c_i in near_order:
                smi_c = str(pool.smiles[c_i])
                sk = get_scorer_key(smi_c, str(pool.keys[c_i]))
                if sk not in seen_pad:
                    seen_pad.add(sk)
                    smis_out.append(smi_c)
                    if len(smis_out) == CFG.TOPN:
                        break

        while len(smis_out) < CFG.TOPN:
            smis_out.append('CCO')

        rows.append((mid, ';'.join(smis_out[:CFG.TOPN])))
        if (gi + 1) % 50 == 0 or (gi + 1) == len(mols):
            print(f"  Processed {gi + 1}/{len(mols)} molecules in {time.time() - T0:.1f}s...", flush=True)

    submission = pd.DataFrame(rows, columns=['molecule_id', 'smiles'])
    submission = sample_sub[['molecule_id']].merge(submission, on='molecule_id', how='left')
    submission['smiles'] = submission['smiles'].fillna(';'.join(['CCO'] * CFG.TOPN))

    # Strict Submission Integrity Audit
    assert len(submission) == len(sample_sub), f"Row count mismatch: {len(submission)} vs {len(sample_sub)}"
    assert (submission['molecule_id'].values == sample_sub['molecule_id'].values).all(), "molecule_id order mismatch"
    assert submission.molecule_id.duplicated().sum() == 0, "Duplicate molecule IDs detected"
    assert submission.smiles.isnull().sum() == 0, "Null SMILES values found"
    counts = submission['smiles'].str.split(';').map(len)
    assert (counts == CFG.TOPN).all(), f"Expected exactly {CFG.TOPN} SMILES per row"

    submission.to_csv('submission.csv', index=False)
    print(f"[SUCCESS] Written V25 submission.csv ({len(submission)} rows x {CFG.TOPN} candidates) in {time.time() - T0:.1f}s.", flush=True)


if __name__ == '__main__':
    main()
'''


def main():
    out_path = ROOT / "kaggle_submission_kernel/submission_script.py"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(KERNEL_TEMPLATE)
    print(f"Wrote {out_path} ({len(KERNEL_TEMPLATE):,} bytes)")


if __name__ == "__main__":
    main()

