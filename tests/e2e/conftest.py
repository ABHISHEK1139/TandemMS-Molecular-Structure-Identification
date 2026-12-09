"""Shared fixtures, interface contract wrappers, and test utilities for E2E tests."""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

# Ensure project root and scripts are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

KAGGLE_KERNEL_DIR = PROJECT_ROOT / "kaggle_submission_kernel"
if str(KAGGLE_KERNEL_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_KERNEL_DIR))

# Core imports
from artifacts.ref_casmi26 import metric
from src.core import adducts

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False

from build_sota_submission_kernel import (
    CLEAN_7_ADDUCTS,
    get_sovereign_cell19_source,
    get_sovereign_cell23_source,
)

# ── Clean 7-Adduct Dictionaries & Constants ────────────────────────────────────
THEORETICAL_7_ADDUCTS: Dict[str, float] = {
    '[M+H]+': 1.00727645223,
    '[M-H]-': -1.00727645223,
    '[M+Na]+': 22.98922070200,
    '[M+NH4]+': 18.03382555335,
    '[M+K]+': 38.96315790640,
    '[M+CH2O2-H]-': 44.99820285137,
    '[M+Cl]-': 34.96940126200,
}

FORBIDDEN_NETWORK_MODULES = {
    'requests', 'urllib', 'http', 'socket', 'aiohttp', 'httpx', 'ftplib', 'paramiko'
}


# ── CE Scalar Conversion ───────────────────────────────────────────────────────
def _as_ce_scalar(ce: Any) -> float:
    """Safely extract float scalar from float, int, list, tuple, or numpy ndarray."""
    if isinstance(ce, (list, tuple, np.ndarray)):
        return float(ce[0]) if len(ce) > 0 else 0.0
    try:
        return float(ce)
    except (ValueError, TypeError):
        return 0.0


# ── Tautomer Canonical InChIKey-14 ─────────────────────────────────────────────
_GLOBAL_ENUMERATOR = None


def _get_enumerator():
    global _GLOBAL_ENUMERATOR
    if _GLOBAL_ENUMERATOR is None:
        if HAVE_RDKIT:
            _GLOBAL_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
    return _GLOBAL_ENUMERATOR


def official_key14(smiles: str) -> str:
    """Return the tautomer-canonical InChIKey-14 for a SMILES string, or empty string on failure."""
    if not smiles or not isinstance(smiles, str) or not HAVE_RDKIT:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        enum = _get_enumerator()
        can_mol = enum.Canonicalize(mol) if enum else mol
        key = Chem.MolToInchiKey(can_mol)
        return key[:14] if key else ""
    except Exception:
        try:
            mol = Chem.MolFromSmiles(smiles)
            key = Chem.MolToInchiKey(mol) if mol else ""
            return key[:14] if key else ""
        except Exception:
            return ""


# ── Tautomer Deduplication ─────────────────────────────────────────────────────
def dedup_smiles(cand_list: List[str], max_cands: int = 25) -> List[str]:
    """Production deduplication loop: preserves Rank 1 unconditionally and deduplicates Ranks 2-25."""
    if not cand_list:
        return []
    final_cands = [cand_list[0]]
    seen_keys = set()
    k0 = official_key14(cand_list[0])
    if k0:
        seen_keys.add(k0)
    for s in cand_list[1:]:
        k = official_key14(s)
        if k and k in seen_keys:
            continue
        if k:
            seen_keys.add(k)
        final_cands.append(s)
        if len(final_cands) >= max_cands:
            break
    return final_cands


# ── Mock Candidate Pool ────────────────────────────────────────────────────────
class MockCandidatePool:
    """In-memory candidate pool with searchsorted mass windowing matching production geometry."""

    def __init__(self, masses: Sequence[float], smiles: Optional[Sequence[str]] = None):
        order = np.argsort(masses)
        self.mass = np.array(masses, dtype=np.float64)[order]
        self.smiles = [smiles[i] for i in order] if smiles is not None else [f"C_{i}" for i in order]

    def window(self, t: float, ppm: float) -> np.ndarray:
        if not np.isfinite(t) or t <= 0:
            return np.array([], dtype=np.int64)
        a = np.searchsorted(self.mass, t * (1.0 - ppm / 1e6), 'left')
        b = np.searchsorted(self.mass, t * (1.0 + ppm / 1e6), 'right')
        return np.arange(a, b, dtype=np.int64)


# ── Fast Cosine Similarity ────────────────────────────────────────────────────
def calc_cosine(qmz, qit, rmz, rit, tol: float = 0.01) -> Tuple[float, int]:
    """Calculate spectral cosine similarity matching production matching engine."""
    if len(qmz) == 0 or len(rmz) == 0:
        return 0.0, 0
    qmz = np.asarray(qmz, dtype=np.float64)
    qit = np.asarray(qit, dtype=np.float64)
    rmz = np.asarray(rmz, dtype=np.float64)
    rit = np.asarray(rit, dtype=np.float64)
    if len(qit) == 0 or len(rit) == 0 or np.sum(qit) <= 0 or np.sum(rit) <= 0:
        return 0.0, 0
    matched_peaks = 0
    dot_prod = 0.0
    r_matched = np.zeros(len(rmz), dtype=bool)
    for qi, qm in enumerate(qmz):
        diffs = np.abs(rmz - qm)
        best_j = -1
        min_d = tol + 1e-9
        for rj, d in enumerate(diffs):
            if not r_matched[rj] and d <= tol and d < min_d:
                min_d = d
                best_j = rj
        if best_j >= 0:
            r_matched[best_j] = True
            matched_peaks += 1
            dot_prod += float(qit[qi] * rit[best_j])
    q_norm = np.linalg.norm(qit) + 1e-12
    r_norm = np.linalg.norm(rit) + 1e-12
    cos = dot_prod / (q_norm * r_norm)
    return float(cos), matched_peaks


# ── Isolated Sovereign Overlay Harness ─────────────────────────────────────────
def run_cell23_overlay(
    tau_gold: float,
    lib_tau: float,
    k_peaks: int,
    precursor_centering: bool,
    multi_ce: bool,
    tautomer_dedup: bool,
    work_dir: Path,
    inp_dir: Path,
    custom_globals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the generated Cell 23 overlay code in an isolated environment."""
    src = get_sovereign_cell23_source(
        tau_gold=tau_gold,
        lib_tau=lib_tau,
        k_peaks=k_peaks,
        precursor_centering=precursor_centering,
        multi_ce=multi_ce,
        tautomer_dedup=tautomer_dedup,
    )

    exec_globals: Dict[str, Any] = {"__name__": "__main__"}
    if custom_globals:
        exec_globals.update(custom_globals)

    exec(src, exec_globals)
    overlay_fn = exec_globals.get("_apex_extlib_overlay")
    assert overlay_fn is not None, "Function _apex_extlib_overlay not defined in generated source!"

    overlay_fn(work=str(work_dir), inp=str(inp_dir))

    res_sub_path = work_dir / "submission.csv"
    res_audit_path = work_dir / "apex_extlib_audit.json"

    res_df = pd.read_csv(res_sub_path, dtype=str, keep_default_na=False) if res_sub_path.exists() else None
    audit_data = json.loads(res_audit_path.read_text(encoding="utf-8")) if res_audit_path.exists() else None

    return {"sub_df": res_df, "audit": audit_data}


def create_synthetic_environment(
    tmp_path: Path,
    queries_data: List[Dict[str, Any]],
    submissions_data: List[Dict[str, str]],
    ref_spectra: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    """Set up temporary input and working directory structure for Cell 23."""
    work_dir = tmp_path / "working"
    inp_dir = tmp_path / "input"
    work_dir.mkdir(parents=True, exist_ok=True)
    inp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write submission.csv
    sub_df = pd.DataFrame(submissions_data)
    sub_df.to_csv(work_dir / "submission.csv", index=False)

    # 2. Write test.parquet
    test_rows = []
    for q in queries_data:
        test_rows.append({
            "molecule_id": q["molecule_id"],
            "precursor_mz": q["precursor_mz"],
            "ms2_mzs": np.array(q["ms2_mzs"], dtype=np.float64),
            "ms2_normalized_intensities": np.array(q["ms2_intensities"], dtype=np.float64),
            "ionization_mode": q.get("ionization_mode", "positive"),
        })
    pd.DataFrame(test_rows).to_parquet(inp_dir / "test.parquet")

    # 3. Write external reference library (Takumu Hata Source A format)
    meta_rows = []
    mz_list = []
    in_list = []
    for ref in ref_spectra:
        meta_rows.append({
            "ionization_mode": ref.get("ionization_mode", "pos"),
            "precursor_mz": ref["precursor_mz"],
            "normalized_smiles": ref["smiles"],
            "exact_mass": ref.get("exact_mass", ref["precursor_mz"] - 1.007276),
        })
        mzs = np.array(ref["ms2_mzs"], dtype=np.float64)
        ints = np.array(ref["ms2_intensities"], dtype=np.float64)
        mz_list.append(mzs)
        in_list.append(ints)

    max_len = max((len(m) for m in mz_list), default=10)
    padded_mz = np.zeros((len(mz_list), max_len), dtype=np.float64)
    padded_in = np.zeros((len(in_list), max_len), dtype=np.float64)
    for idx, (m, it) in enumerate(zip(mz_list, in_list)):
        padded_mz[idx, :len(m)] = m
        padded_in[idx, :len(it)] = it

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_parquet(inp_dir / "ext_meta.parquet")
    np.save(inp_dir / "ext_mz.npy", padded_mz)
    np.save(inp_dir / "ext_in.npy", padded_in)

    return work_dir, inp_dir
