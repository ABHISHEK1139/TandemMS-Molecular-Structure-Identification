"""Tier 2: Boundary & Corner Cases E2E Tests (>= 5 tests per feature for R1-R5, Total = 30 tests).

Tests edge cases, extreme inputs, tolerance boundaries, malformed data, and fault tolerance.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from artifacts.ref_casmi26 import metric
import evaluate_benchmark
from casmi import derive as casmi_derive
from src.core import adducts, candidate_retrieval, formula

try:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False

from .conftest import (
    PROJECT_ROOT,
    apply_quartic_shielding,
    fuse_kinetic_isomer_scores,
    expand_novel_candidates,
)
import submission_script


# ==============================================================================
# Feature 1: Quartic Shielding Boundary & Corner Cases (R1)
# ==============================================================================

def test_t2_f1_boundary_exact_threshold_0_20():
    """Verify exact threshold transition at sim = 0.20: 0.20 gives bonus 16.0, 0.19999 gives 0.0."""
    candidates = [{"smiles": "CCO", "base_score": 0.0}]

    # Exactly 0.20
    res_at = apply_quartic_shielding(candidates, {"CCO": 0.20})
    assert res_at[0]["shielding_bonus"] == pytest.approx(16.0, rel=1e-5)

    # Just below 0.20 (0.19999)
    res_below = apply_quartic_shielding(candidates, {"CCO": 0.19999})
    assert res_below[0]["shielding_bonus"] == 0.0


def test_t2_f1_boundary_sim_1_0_maximum():
    """Verify maximum possible similarity sim = 1.00 yields exactly bonus 10000.0."""
    candidates = [{"smiles": "CCO", "base_score": 5.0}]
    res = apply_quartic_shielding(candidates, {"CCO": 1.00})
    assert res[0]["shielding_bonus"] == pytest.approx(10000.0, rel=1e-5)
    assert res[0]["final_score"] == pytest.approx(10005.0, rel=1e-5)


def test_t2_f1_boundary_sim_0_0_and_negative_and_nan():
    """Verify non-finite, negative, and zero similarity values degrade safely to 0.0 bonus."""
    candidates = [
        {"smiles": "C1", "base_score": 1.0},
        {"smiles": "C2", "base_score": 2.0},
        {"smiles": "C3", "base_score": 3.0},
    ]
    direct_sims = {"C1": 0.0, "C2": -0.5, "C3": float("nan")}
    res = apply_quartic_shielding(candidates, direct_sims)

    for c in res:
        assert c["shielding_bonus"] == 0.0
        assert np.isfinite(c["final_score"])
    # Rank order preserves original base_score descending (C3, C2, C1)
    assert [c["smiles"] for c in res] == ["C3", "C2", "C1"]


def test_t2_f1_boundary_multiple_reference_hits_tie_breaking():
    """Verify two reference hits are strictly ordered by similarity regardless of secondary scores."""
    candidates = [
        {"smiles": "Hit_A", "base_score": 0.0},   # sim = 0.85 -> bonus 5220.06
        {"smiles": "Hit_B", "base_score": 15.0},  # sim = 0.80 -> bonus 4096.00 + 15 = 4111.00
    ]
    direct_sims = {"Hit_A": 0.85, "Hit_B": 0.80}
    res = apply_quartic_shielding(candidates, direct_sims)

    assert res[0]["smiles"] == "Hit_A", "Higher reference similarity should outrank lower similarity"
    assert res[0]["final_score"] > res[1]["final_score"]


def test_t2_f1_boundary_no_reference_hits_fallback():
    """Verify when all similarities are < 0.20, final scores equal base scores with zero distortion."""
    candidates = [
        {"smiles": "C_high", "base_score": 10.0},
        {"smiles": "C_mid", "base_score": 5.0},
        {"smiles": "C_low", "base_score": 1.0},
    ]
    direct_sims = {"C_high": 0.15, "C_mid": 0.18, "C_low": 0.05}
    res = apply_quartic_shielding(candidates, direct_sims)

    for c in res:
        assert c["shielding_bonus"] == 0.0
        assert c["final_score"] == c["base_score"]
    assert [c["smiles"] for c in res] == ["C_high", "C_mid", "C_low"]


def test_t2_f1_boundary_large_pool_stability():
    """Verify shielding runs stably on 500 candidates without numerical overflow or dropping items."""
    n_cands = 500
    candidates = [{"smiles": f"mol_{i}", "base_score": float(i % 10)} for i in range(n_cands)]
    direct_sims = {f"mol_{i}": 0.85 if i == 42 else (0.10 if i % 2 == 0 else 0.0) for i in range(n_cands)}

    res = apply_quartic_shielding(candidates, direct_sims)
    assert len(res) == n_cands
    assert res[0]["smiles"] == "mol_42"
    assert res[0]["final_score"] >= 5220.0
    assert all(np.isfinite(c["final_score"]) for c in res)


# ==============================================================================
# Feature 2: Kinetic Isomer Discrimination Boundary & Corner Cases (R2)
# ==============================================================================

def test_t2_f2_boundary_empty_peak_list():
    """Verify explain_score returns 0.0 on empty peak list or empty fragment array without crashing."""
    frags = np.array([43.0, 57.0], dtype=np.float32)
    empty_peaks = np.empty(0, dtype=np.float32)

    score_empty_peaks = submission_script.explain_score(frags, empty_peaks, empty_peaks, mode=1.0)
    assert score_empty_peaks == 0.0

    score_empty_frags = submission_script.explain_score(np.empty(0, dtype=np.float32), np.array([50.0]), np.array([1.0]), mode=1.0)
    assert score_empty_frags == 0.0


def test_t2_f2_boundary_peak_tolerance_exact_edge():
    """Verify tolerance boundary: peak within tol=0.01 matches, peak at 0.015 does not match."""
    frags = np.array([100.0], dtype=np.float32)
    # Positive mode with h_shifts=(0,): ion = 100.0 + 1.007276 = 101.007276
    target_mz = 100.0 + 1.007276

    # Peak at delta = 0.008 (inside tol=0.01)
    peak_inside = np.array([target_mz + 0.008], dtype=np.float32)
    s_in = submission_script.explain_score(frags, peak_inside, np.array([1.0]), mode=1.0, tol=0.01, h_shifts=(0,))
    assert s_in == 1.0

    # Peak at delta = 0.015 (outside tol=0.01)
    peak_outside = np.array([target_mz + 0.015], dtype=np.float32)
    s_out = submission_script.explain_score(frags, peak_outside, np.array([1.0]), mode=1.0, tol=0.01, h_shifts=(0,))
    assert s_out == 0.0


def test_t2_f2_boundary_single_atom_or_tiny_molecule():
    """Verify fragment_masses handles minimal molecules (methane, methanol) without error."""
    frags_methane = submission_script.fragment_masses("C")
    assert isinstance(frags_methane, np.ndarray)

    frags_methanol = submission_script.fragment_masses("CO")
    assert isinstance(frags_methanol, np.ndarray)
    assert len(frags_methanol) > 0


def test_t2_f2_boundary_singleton_formula_slot_preservation():
    """Verify singleton formula candidates preserve their exact slot without modification."""
    candidates = [
        {"smiles": "A", "formula": "F1", "base_score": 1.0},
        {"smiles": "B", "formula": "F2", "base_score": 2.0},  # Singleton F2
        {"smiles": "C", "formula": "F1", "base_score": 0.5},
    ]
    fused = fuse_kinetic_isomer_scores(candidates, frag_scores={"A": 0.1, "B": 0.9, "C": 0.8})
    assert fused[1]["smiles"] == "B"
    assert fused[1]["base_score"] == 2.0


def test_t2_f2_boundary_identical_frag_scores_preserves_order():
    """Verify when all isomers have identical fragmentation score, initial rank order is preserved."""
    candidates = [
        {"smiles": "Iso_1", "formula": "F_same", "base_score": 10.0},
        {"smiles": "Iso_2", "formula": "F_same", "base_score": 5.0},
        {"smiles": "Iso_3", "formula": "F_same", "base_score": 1.0},
    ]
    # Identical frag scores (e.g. 0.0 for all)
    frag_scores = {"Iso_1": 0.0, "Iso_2": 0.0, "Iso_3": 0.0}
    fused = fuse_kinetic_isomer_scores(candidates, frag_scores=frag_scores)

    assert [c["smiles"] for c in fused] == ["Iso_1", "Iso_2", "Iso_3"]


def test_t2_f2_boundary_hydrogen_shift_extremes():
    """Verify h_shifts parameter handles even-electron and radical ion variations correctly."""
    frags = np.array([200.0], dtype=np.float32)
    # Peak with radical ion loss: frag + PROTON - 2*H
    target_mz = 200.0 + 1.007276 - 2 * 1.007825
    peak_mz = np.array([target_mz], dtype=np.float32)

    # With h_shifts=(-2, -1, 0, 1, 2) it must be matched
    s_shifts = submission_script.explain_score(frags, peak_mz, np.array([1.0]), mode=1.0, tol=0.01, h_shifts=(-2, -1, 0, 1, 2))
    assert s_shifts == 1.0

    # With h_shifts=(0,) it must NOT be matched
    s_no_shift = submission_script.explain_score(frags, peak_mz, np.array([1.0]), mode=1.0, tol=0.01, h_shifts=(0,))
    assert s_no_shift == 0.0


# ==============================================================================
# Feature 3: Candidate Expansion Boundary & Corner Cases (R3)
# ==============================================================================

def test_t2_f3_boundary_zero_delta_isomerization():
    """Verify delta ~ 0 with allow_isomerisation=True handles neutral add/remove combinations."""
    scaffold = "c1ccc(O)cc1"  # Phenol
    # Delta 0.0 with allow_isomerisation=False should return empty list
    prods_no_iso = casmi_derive.derive(scaffold, delta=0.0, tol=0.003, allow_isomerisation=False)
    assert len(prods_no_iso) == 0

    # Delta 0.0 with allow_isomerisation=True should search neutral combos
    combos = casmi_derive.matching_transforms(0.0, tol=0.003, max_steps=2)
    assert isinstance(combos, list)


def test_t2_f3_boundary_unreactive_scaffold():
    """Verify an unreactive perfluorinated scaffold returns empty list cleanly without exception."""
    scaffold = "FC(F)(F)C(F)(F)C(F)(F)F"  # Perfluoropropane, no reactive C-H or O-H
    derived = casmi_derive.derive(scaffold, delta=15.9949, tol=0.003, max_steps=1)
    assert len(derived) == 0, f"Expected 0 derivatives for inert perfluorinated alkane, got {len(derived)}"


def test_t2_f3_boundary_extreme_mass_delta_no_matches():
    """Verify extreme mass delta (+999 Da) finds no transformations and returns empty list."""
    scaffold = "c1ccccc1"
    matches = casmi_derive.matching_transforms(999.0, tol=0.003, max_steps=2)
    assert len(matches) == 0

    derived = casmi_derive.derive(scaffold, delta=999.0, tol=0.003)
    assert len(derived) == 0


def test_t2_f3_boundary_recursion_budget_exhaustion(sample_scaffold):
    """Verify complex polyhydroxy polycyclic molecule respects max_per_analog and budget limits."""
    # Quercetin has 5 reactive hydroxyl groups and 7 aromatic C-H sites
    derived = casmi_derive.derive(sample_scaffold, delta=14.01565, tol=0.003, max_steps=2, max_per_analog=10)
    assert len(derived) <= 10, f"Exceeded max_per_analog cap: got {len(derived)}"


def test_t2_f3_boundary_invalid_smiles_input():
    """Verify derive handles empty, malformed, or invalid SMILES without crashing."""
    assert casmi_derive.derive("", delta=15.9949) == []
    assert casmi_derive.derive("INVALID_SMILES_STRING_123", delta=15.9949) == []


def test_t2_f3_boundary_tolerance_window_exact_edge():
    """Verify delta at 2.9 mDa matches (tol=0.003) while delta at 3.5 mDa does not."""
    target_mass = casmi_derive._delta_mass(dict(O=1))  # 15.994914
    # delta at +0.0025 Da off target
    matches_close = casmi_derive.matching_transforms(target_mass + 0.0025, tol=0.003, max_steps=1)
    assert len(matches_close) > 0, "Failed to match within tol=0.003"

    # delta at +0.0050 Da off target
    matches_far = casmi_derive.matching_transforms(target_mass + 0.0050, tol=0.003, max_steps=1)
    assert len(matches_far) == 0, "Incorrectly matched outside tol=0.003"


# ==============================================================================
# Feature 4: Offline Benchmark Gate Boundary & Corner Cases (R4)
# ==============================================================================

def test_t2_f4_boundary_missing_molecule_ids(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify evaluate_benchmark gracefully handles submission missing some holdout molecules."""
    # Write submission with only 10 molecules
    subset_ids = list(benchmark_truth_data.keys())[:10]
    sub_df = pd.DataFrame({
        "molecule_id": subset_ids,
        "smiles": ["CCO"] * len(subset_ids)
    })
    sub_path = tmp_path / "partial_sub.csv"
    sub_df.to_csv(sub_path, index=False)

    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    # Exactly 10 evaluated, remaining 140 not in results
    assert len(results) == 10


def test_t2_f4_boundary_unrecognized_extra_molecules(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify evaluate_benchmark ignores unknown molecule IDs without error."""
    sub_df = pd.DataFrame({
        "molecule_id": ["UNKNOWN_MOL_999", "UNKNOWN_MOL_888"],
        "smiles": ["CCO", "CCN"]
    })
    sub_path = tmp_path / "unknown_sub.csv"
    sub_df.to_csv(sub_path, index=False)

    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    assert len(results) == 0


def test_t2_f4_boundary_empty_smiles_string(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify molecule with empty smiles string yields rr_25 = 0.0 without crash."""
    mid = list(benchmark_truth_data.keys())[0]
    sub_df = pd.DataFrame({
        "molecule_id": [mid],
        "smiles": [""]
    })
    sub_path = tmp_path / "empty_smi_sub.csv"
    sub_df.to_csv(sub_path, index=False)

    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    assert len(results) == 1
    assert results[0]["rr_25"] == 0.0
    assert results[0]["rank"] is None


def test_t2_f4_boundary_truncated_candidates_list(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify molecule with only 3 candidates (less than TOPN=25) evaluates rank accurately."""
    mid = "BENCH_D1_HMXYYLCN"
    truth_smi = benchmark_truth_data[mid]["smiles"]
    # True candidate placed at rank 2 of 3 candidates
    sub_df = pd.DataFrame({
        "molecule_id": [mid],
        "smiles": [f"CCO;{truth_smi};CCN"]
    })
    sub_path = tmp_path / "trunc_sub.csv"
    sub_df.to_csv(sub_path, index=False)

    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    assert len(results) == 1
    assert results[0]["rank"] == 2
    assert results[0]["rr_25"] == 0.5


def test_t2_f4_boundary_all_wrong_candidates(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify submission with completely disjoint candidates yields overall MRR = 0.0000."""
    sub_df = pd.DataFrame({
        "molecule_id": list(benchmark_truth_data.keys()),
        "smiles": ["CCCC#N;C1CCCCC1"] * 150
    })
    sub_path = tmp_path / "all_wrong_sub.csv"
    sub_df.to_csv(sub_path, index=False)

    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    all_rr = [r["rr_25"] for r in results]
    assert np.mean(all_rr) == 0.0


def test_t2_f4_boundary_oracle_submission_perfect_mrr(benchmark_truth_data, benchmark_manifest_data, tmp_path):
    """Verify synthetic oracle submission with true SMILES at Rank 1 scores exactly 1.0000 MRR on all tiers."""
    rows = []
    for mid, t in benchmark_truth_data.items():
        rows.append({"molecule_id": mid, "smiles": t["smiles"]})
    oracle_df = pd.DataFrame(rows)
    oracle_path = tmp_path / "oracle_sub.csv"
    oracle_df.to_csv(oracle_path, index=False)

    results, tier_results = evaluate_benchmark.evaluate(oracle_path, benchmark_truth_data, benchmark_manifest_data)
    for tier in ["D1", "D2", "D3"]:
        t_rr = [r["rr_25"] for r in tier_results[tier]]
        assert np.mean(t_rr) == 1.0, f"Tier {tier} oracle failed to achieve 1.0 MRR"
    assert np.mean([r["rr_25"] for r in results]) == 1.0


# ==============================================================================
# Feature 5: Kaggle Submission Format Boundary & Corner Cases (R5)
# ==============================================================================

def test_t2_f5_boundary_validator_rejects_missing_column(kaggle_submission_df):
    """Verify metric.validate_submission raises AssertionError when required columns are missing."""
    bad_df = kaggle_submission_df.rename(columns={"smiles": "predictions"})
    with pytest.raises(AssertionError, match="columns must be molecule_id,smiles"):
        metric.validate_submission(bad_df, kaggle_submission_df)


def test_t2_f5_boundary_validator_rejects_row_count_mismatch(kaggle_submission_df):
    """Verify metric.validate_submission raises AssertionError on row count mismatch."""
    truncated = kaggle_submission_df.iloc[:399]
    with pytest.raises(AssertionError, match="row count"):
        metric.validate_submission(truncated, kaggle_submission_df)


def test_t2_f5_boundary_validator_rejects_duplicate_molecule_id(kaggle_submission_df):
    """Verify metric.validate_submission raises AssertionError on duplicate molecule_id."""
    dup_df = kaggle_submission_df.copy()
    dup_df.iloc[1, 0] = dup_df.iloc[0, 0]
    with pytest.raises(AssertionError, match="duplicated molecule_id"):
        metric.validate_submission(dup_df, kaggle_submission_df)


def test_t2_f5_boundary_validator_rejects_empty_token(kaggle_submission_df):
    """Verify metric.validate_submission raises AssertionError on empty token (double semicolon)."""
    bad_token_df = kaggle_submission_df.copy()
    bad_token_df.iloc[0, 1] = "CCO;;CCN"
    with pytest.raises(AssertionError, match="empty SMILES token"):
        metric.validate_submission(bad_token_df, kaggle_submission_df)


def test_t2_f5_boundary_validator_rejects_candidate_overflow_26(kaggle_submission_df):
    """Verify metric.validate_submission raises AssertionError if any row contains 26 candidates."""
    overflow_df = kaggle_submission_df.copy()
    # 26 semicolon-separated tokens
    overflow_df.iloc[0, 1] = ";".join(["CCO"] * 26)
    with pytest.raises(AssertionError, match="more than 25 candidates"):
        metric.validate_submission(overflow_df, kaggle_submission_df)


def test_t2_f5_boundary_dedupe_by_scorer_key_preserves_order():
    """Verify dedupe_by_scorer_key preserves first occurrence order and removes duplicate tautomers."""
    # Acetone (CC(=O)C) and its enol tautomer (CC(O)=C) have the same tautomer-canonical InChIKey14
    smi_keto = "CC(=O)C"
    smi_enol = "CC(O)=C"
    smi_other = "CCO"

    deduped = metric.dedupe_by_scorer_key([smi_keto, smi_enol, smi_other])
    assert len(deduped) == 2, f"Expected 2 unique candidates after tautomer dedup, got {len(deduped)}"
    assert deduped[0] == smi_keto, "Failed to preserve first candidate"
    assert deduped[1] == smi_other, "Failed to preserve third candidate"
