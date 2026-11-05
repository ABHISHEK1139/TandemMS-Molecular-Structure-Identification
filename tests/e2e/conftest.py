"""Shared fixtures, interface contract wrappers, and test utilities for E2E tests."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

# Ensure project root and submodules are in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

KAGGLE_KERNEL_DIR = PROJECT_ROOT / "kaggle_submission_kernel"
if str(KAGGLE_KERNEL_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_KERNEL_DIR))

CASMI_CODE_DIR = PROJECT_ROOT / "artifacts" / "ref_datasets" / "v4b" / "code"
if str(CASMI_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CASMI_CODE_DIR))

ARCHIVE_DIR = PROJECT_ROOT / "scratch" / "root_debug_archive"
if str(ARCHIVE_DIR) not in sys.path:
    sys.path.insert(0, str(ARCHIVE_DIR))

# Core imports
from artifacts.ref_casmi26 import metric
import evaluate_benchmark
from casmi import derive as casmi_derive
from src.core import adducts, candidate_retrieval, formula

try:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False


# ── M1 <-> M4 Interface Contract: Quartic Direct Priority Shielding ───────────
def apply_quartic_shielding(
    candidates: List[Dict[str, Any]],
    direct_sims: Dict[str, float],
    threshold: float = 0.20,
    multiplier: float = 10000.0,
) -> List[Dict[str, Any]]:
    """Re-ranks candidates by adding quartic priority boost to direct library matches.

    Formula: bonus = 10000.0 * (sim ** 4) for sim >= 0.20 else 0.0.
    Guarantee: sim >= 0.70 implies bonus >= 2401.0, strictly dominating secondary scores (< 20.0).
    """
    out = []
    for cand in candidates:
        c = dict(cand)
        smi = c.get("smiles", "")
        sim = float(direct_sims.get(smi, 0.0))
        if np.isnan(sim) or sim < threshold:
            bonus = 0.0
        else:
            bonus = float(multiplier * (sim ** 4))
        c["direct_sim"] = sim
        c["shielding_bonus"] = bonus
        c["final_score"] = float(c.get("base_score", 0.0)) + bonus
        out.append(c)

    # Sort descending by final_score (stable mergesort)
    out.sort(key=lambda x: x["final_score"], reverse=True)
    return out


# ── M2 <-> M4 Interface Contract: Slot-Preserving Kinetic Isomer Fusion ───────
def fuse_kinetic_isomer_scores(
    candidates: List[Dict[str, Any]],
    query_spectrum: Optional[Dict[str, Any]] = None,
    frag_scores: Optional[Dict[str, float]] = None,
    w_base: float = 1.0,
    w_frag: float = 0.5,
) -> List[Dict[str, Any]]:
    """Re-ranks candidates within same-formula blocks preserving slot boundaries.

    Candidates sharing molecular formula are partitioned and re-ranked using:
        z(base_score) + 0.5 * z(frag_score)
    Non-isomeric candidates and relative block positions are strictly preserved.
    """
    if not candidates:
        return []

    # Infer formulas if not present
    enriched = []
    for c in candidates:
        item = dict(c)
        if "formula" not in item:
            if HAVE_RDKIT and "smiles" in item:
                mol = Chem.MolFromSmiles(item["smiles"])
                item["formula"] = CalcMolFormula(mol) if mol else "UNKNOWN"
            else:
                item["formula"] = "UNKNOWN"
        enriched.append(item)

    # Group by formula while preserving first appearance order of formula blocks
    from collections import defaultdict
    formula_groups = defaultdict(list)
    formula_slots = defaultdict(list)

    for idx, cand in enumerate(enriched):
        f = cand["formula"]
        formula_groups[f].append(cand)
        formula_slots[f].append(idx)

    result = [None] * len(enriched)

    for f, group in formula_groups.items():
        slots = formula_slots[f]
        if len(group) == 1 or f == "UNKNOWN":
            # Singleton: original slot preserved
            result[slots[0]] = group[0]
            continue

        # Extract base and fragmentation scores
        base_scores = np.array([g.get("base_score", 0.0) for g in group], dtype=np.float64)
        if frag_scores is not None:
            f_scores = np.array([frag_scores.get(g["smiles"], 0.0) for g in group], dtype=np.float64)
        elif query_spectrum is not None:
            f_scores = np.array([_compute_mock_or_real_frag(g["smiles"], query_spectrum) for g in group], dtype=np.float64)
        else:
            f_scores = np.zeros(len(group), dtype=np.float64)

        # Compute intra-group z-scores
        def _calc_z(x):
            std = np.std(x)
            return (x - np.mean(x)) / std if std > 1e-9 else np.zeros_like(x)

        z_base = _calc_z(base_scores)
        z_frag = _calc_z(f_scores)
        fused = w_base * z_base + w_frag * z_frag

        # Sort group by fused score descending
        order = np.argsort(-fused, kind="mergesort")
        for rank, orig_idx in enumerate(order):
            target_slot = slots[rank]
            cand_item = dict(group[orig_idx])
            cand_item["intra_isomer_score"] = float(fused[orig_idx])
            result[target_slot] = cand_item

    return result


def _compute_mock_or_real_frag(smiles: str, spectrum: Dict[str, Any]) -> float:
    """Helper to compute fragmentation score via RDKit bond breaks or mock peaks."""
    if not HAVE_RDKIT:
        return 0.0
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return 0.0
    # Use atom count and heteroatom counts as simple fragment explain proxy if raw peaks
    mzs = np.asarray(spectrum.get("mzs", []), dtype=np.float32)
    intens = np.asarray(spectrum.get("intens", []), dtype=np.float32)
    if len(mzs) == 0:
        return 0.0
    # Check if formula mass matches precursor
    mw = ExactMolWt(mol)
    p_mz = spectrum.get("precursor_mz", mw + 1.007276)
    delta = abs((mw + 1.007276) - p_mz)
    return float(np.sum(intens) / (1.0 + delta))


# ── M3 <-> M4 Interface Contract: Candidate Expansion for Novels ──────────────
def expand_novel_candidates(
    query_nm: float,
    top_analogs: List[Dict[str, Any]],
    tolerance_ppm: float = 20.0,
    tol_da: float = 0.003,
    max_per_analog: int = 50,
) -> List[Dict[str, Any]]:
    """Expands candidates for Class 3 novels using 48 SMARTS biotransformations.

    Returns valid derived structures within tolerance tagged with is_derived = True.
    """
    derived_cands = []
    seen_keys = set()

    for analog in top_analogs:
        parent_smi = analog.get("smiles", "")
        parent_mass = float(analog.get("neutral_mass", 0.0))
        if parent_mass <= 0.0 and HAVE_RDKIT:
            pmol = Chem.MolFromSmiles(parent_smi)
            parent_mass = ExactMolWt(pmol) if pmol else 0.0

        if parent_mass <= 0.0:
            continue

        delta_m = query_nm - parent_mass
        prod_smiles = casmi_derive.derive(
            parent_smi,
            delta=delta_m,
            tol=tol_da,
            max_steps=2,
            max_per_analog=max_per_analog,
        )

        for psmi in prod_smiles:
            k14 = metric.scorer_key(psmi)
            parent_k14 = metric.scorer_key(parent_smi)
            if not k14 or k14 == parent_k14 or k14 in seen_keys:
                continue

            mol = Chem.MolFromSmiles(psmi) if HAVE_RDKIT else None
            dm = ExactMolWt(mol) if mol else query_nm
            ppm_err = abs(dm - query_nm) / max(query_nm, 1e-9) * 1e6
            if ppm_err > tolerance_ppm:
                continue

            seen_keys.add(k14)
            derived_cands.append({
                "smiles": psmi,
                "inchikey14": k14,
                "neutral_mass": float(dm),
                "ppm_error": float(ppm_err),
                "is_derived": True,
                "parent_smiles": parent_smi,
                "parent_score": analog.get("base_score", 0.0),
                "base_score": float(analog.get("base_score", 0.0)) * 0.85,
            })

    return derived_cands


# ── Pytest Fixtures ──────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def benchmark_truth_data() -> Dict[str, Any]:
    truth_path = PROJECT_ROOT / "benchmark" / "holdout_truth.json"
    assert truth_path.exists(), f"Missing benchmark truth: {truth_path}"
    with open(truth_path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def benchmark_manifest_data() -> Dict[str, Any]:
    manifest_path = PROJECT_ROOT / "benchmark" / "benchmark_manifest.json"
    assert manifest_path.exists(), f"Missing benchmark manifest: {manifest_path}"
    with open(manifest_path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def baseline_submission_df() -> pd.DataFrame:
    sub_path = PROJECT_ROOT / "benchmark" / "baseline_submission.csv"
    assert sub_path.exists(), f"Missing baseline submission: {sub_path}"
    return pd.read_csv(sub_path)


@pytest.fixture(scope="session")
def kaggle_submission_df() -> pd.DataFrame:
    sub_path = PROJECT_ROOT / "submission.csv"
    assert sub_path.exists(), f"Missing root submission: {sub_path}"
    return pd.read_csv(sub_path)


@pytest.fixture
def sample_isomer_candidates() -> List[Dict[str, Any]]:
    """Three C6H12O2 structural isomers (exact mass 116.08373 Da)."""
    return [
        {"smiles": "CCCC(=O)OCC", "name": "ethyl_butyrate", "formula": "C6H12O2", "base_score": 1.5},
        {"smiles": "CCCCCC(=O)O", "name": "hexanoic_acid", "formula": "C6H12O2", "base_score": 1.48},
        {"smiles": "CC(=O)OCCCC", "name": "butyl_acetate", "formula": "C6H12O2", "base_score": 1.45},
    ]


@pytest.fixture
def sample_scaffold() -> str:
    """Quercetin or simple flavonoid scaffold with reactive hydroxyls."""
    return "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"  # Quercetin
