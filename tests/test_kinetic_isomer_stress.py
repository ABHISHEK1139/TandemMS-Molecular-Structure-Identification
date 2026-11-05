"""Adversarial Stress Test Suite & Oracles for src/core/kinetic_isomer.py.

Constructed by challenger_m2_1_gen2 for Milestone 2 Iteration 2:
1. Mathematical Invariance:
   - Exhaustive verification across all group sizes N in [2, 100].
   - Adversarial secondary model outputs (ICEBERG=0.999 on decoys, 0.001 on authentic match).
   - Verifies that a shielded candidate (score >= 2000.0, shield_bonus > 0, is_shielded=True)
     can NEVER be displaced from slot 0.
2. Numeric Type Stress:
   - Injects np.float32, np.float64, np.int64, float, and int across base scores and secondary scores.
   - Verifies proper re-ranking of unshielded candidates without type errors or silent dropping.
3. Malicious & Edge Inputs:
   - NaN, inf, -inf, None in scores and secondary maps.
   - Missing formula with automatic RDKit isomer deduction.
   - Invalid SMILES strings and malformed candidate dictionaries.
   - Empty candidate lists and None inputs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src.core.kinetic_isomer import (
    compute_group_z_scores,
    extract_formula_groups,
    fuse_kinetic_isomer_scores,
    rerank_same_formula_multi,
    select_isomer_prediction_candidates,
)


# ==============================================================================
# Suite 1: Mathematical Invariance Across Group Sizes N in [2, 100]
# ==============================================================================


@pytest.mark.parametrize("N", list(range(2, 101)))
def test_mathematical_invariance_sweep_n_2_to_100(N: int):
    """Verify that for any group size N in [2, 100], no adversarial secondary model
    output can ever displace a shielded candidate from slot 0.
    """
    cands_base = [
        {"smiles": f"M_{i}", "formula": "C6H12O2", "score": 100.0 - i * 0.5}
        for i in range(N)
    ]

    # Test distinct shielding modalities
    shield_cases = [
        ("score_2000", {"score": 2000.0}),
        ("score_10000", {"score": 10000.0}),
        ("shield_bonus", {"score": 1.0, "shield_bonus": 500.0}),
        ("is_shielded", {"score": 0.5, "is_shielded": True}),
        ("direct_sim", {"score": 1.0, "direct_sim": 0.85}),
    ]

    # Adversarial secondary scores: models maximally favor decoys (0.999) over match (0.001)
    ice = {f"M_{i}": (0.001 if i == 0 else 0.999) for i in range(N)}
    gl = {f"M_{i}": (0.000 if i == 0 else 1.000) for i in range(N)}

    for case_name, mods in shield_cases:
        cands = [dict(c) for c in cands_base]
        cands[0].update(mods)

        # 1. Standard pipeline fusion with top_n >= N
        res = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice,
            gl_scores=gl,
            top_n=max(60, N),
            w_base=1.0,
        )
        assert res[0]["smiles"] == "M_0", (
            f"DISPLACEMENT FAILURE: N={N}, case={case_name}, "
            f"winner={res[0]['smiles']} (expected M_0)"
        )

        # 2. Extreme adversarial weights: w_base=0.0001, lams=(100.0, 100.0)
        res_ext = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice,
            gl_scores=gl,
            top_n=max(60, N),
            w_base=0.0001,
            lams=(100.0, 100.0),
        )
        assert res_ext[0]["smiles"] == "M_0", (
            f"DISPLACEMENT FAILURE under extreme weights: N={N}, case={case_name}, "
            f"winner={res_ext[0]['smiles']} (expected M_0)"
        )

        # 3. Direct kernel rerank_same_formula_multi call
        smis = [c["smiles"] for c in cands]
        scores = [float(c["score"]) for c in cands]
        forms = [c["formula"] for c in cands]
        sh_mask = [i == 0 for i in range(N)]
        order = rerank_same_formula_multi(
            smiles=smis,
            keys=None,
            scores=scores,
            formulas=forms,
            score_dicts=[ice, gl],
            lams=[1.0, 1.0],
            w_base=0.0,
            top_n=max(60, N),
            shield_mask=sh_mask,
        )
        assert order[0] == 0, (
            f"DISPLACEMENT FAILURE in rerank_multi: N={N}, case={case_name}, "
            f"winner slot={order[0]} (expected 0)"
        )


def test_interleaved_mixed_formulas_shielding_invariance():
    """Verify that shielded candidate preservation holds when interleaved with other formulas."""
    cands = [
        {"smiles": "F1_A", "formula": "C1", "score": 100.0},
        {"smiles": "F2_REF", "formula": "C2", "score": 2500.0, "is_shielded": True},
        {"smiles": "F2_D1", "formula": "C2", "score": 90.0},
        {"smiles": "F2_D2", "formula": "C2", "score": 80.0},
        {"smiles": "F2_D3", "formula": "C2", "score": 70.0},
        {"smiles": "F3_A", "formula": "C3", "score": 60.0},
    ]

    ice = {"F2_REF": 0.001, "F2_D1": 0.999, "F2_D2": 0.950, "F2_D3": 0.900}
    gl = {"F2_REF": 0.001, "F2_D1": 0.999, "F2_D2": 0.950, "F2_D3": 0.900}

    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice, gl_scores=gl, w_base=0.0)

    assert res[0]["smiles"] == "F1_A"
    assert res[1]["smiles"] == "F2_REF", "Shielded candidate in mixed cluster displaced"
    assert res[5]["smiles"] == "F3_A"
    assert {res[2]["smiles"], res[3]["smiles"], res[4]["smiles"]} == {"F2_D1", "F2_D2", "F2_D3"}


# ==============================================================================
# Suite 2: Numeric Type Stress (np.float32, np.float64, np.int64, float)
# ==============================================================================


@pytest.mark.parametrize("base_type", [np.float32, np.float64, np.int64, float, int])
@pytest.mark.parametrize("score_type", [np.float32, np.float64, np.int64, float])
def test_numeric_type_pairwise_reranking(base_type: Any, score_type: Any):
    """Verify proper re-ranking of unshielded candidates across all combinations
    of NumPy scalar types and Python standard numeric types without type errors.
    """
    cands = [
        {"smiles": "LOW_SEC", "formula": "F", "score": base_type(10)},
        {"smiles": "HIGH_SEC", "formula": "F", "score": base_type(10)},
    ]
    if score_type in (np.int64, int):
        ice = {"LOW_SEC": score_type(1), "HIGH_SEC": score_type(9)}
        gl = {"LOW_SEC": score_type(2), "HIGH_SEC": score_type(8)}
    else:
        ice = {"LOW_SEC": score_type(0.1), "HIGH_SEC": score_type(0.9)}
        gl = {"LOW_SEC": score_type(0.2), "HIGH_SEC": score_type(0.8)}

    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice, gl_scores=gl, w_base=1.0)

    assert len(res) == 2
    assert res[0]["smiles"] == "HIGH_SEC"
    assert res[1]["smiles"] == "LOW_SEC"


def test_numeric_type_multi_candidate_inversion_oracle():
    """Verify that a 5-candidate unshielded group can be completely inverted
    using np.float32 and np.float64 secondary scores without silent dropping.
    """
    cands = [
        {"smiles": f"C_{i}", "formula": "F", "score": np.float32(100.0 - i)}
        for i in range(5)
    ]
    # Invert ordering with secondary models
    ice = {f"C_{i}": np.float64(0.1 * i) for i in range(5)}
    gl = {f"C_{i}": np.float32(0.2 * i) for i in range(5)}

    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice, gl_scores=gl, w_base=0.0)

    actual_order = [c["smiles"] for c in res]
    expected_order = ["C_4", "C_3", "C_2", "C_1", "C_0"]
    assert actual_order == expected_order, f"Oracle mismatch: {actual_order} != {expected_order}"


def test_numpy_scalars_in_compute_group_z_scores():
    """Verify that compute_group_z_scores standardizes NumPy scalar types correctly."""
    vals = [np.float32(1.0), np.float64(2.0), np.int64(3.0)]
    z = compute_group_z_scores(vals)
    assert len(z) == 3
    assert math.isclose(z[0], -1.0, abs_tol=1e-6)
    assert math.isclose(z[1], 0.0, abs_tol=1e-6)
    assert math.isclose(z[2], 1.0, abs_tol=1e-6)


# ==============================================================================
# Suite 3: Malicious & Edge Inputs (NaN, inf, None, missing formula, invalid SMILES)
# ==============================================================================


def test_malicious_nan_scores():
    """Verify NaN scores in candidate base score or secondary models do not crash."""
    cands = [
        {"smiles": "A", "formula": "F", "score": float("nan")},
        {"smiles": "B", "formula": "F", "score": 10.0},
        {"smiles": "C", "formula": "F", "score": 5.0},
    ]
    ice = {"A": float("nan"), "B": 0.9, "C": 0.1}
    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice)
    assert len(res) == 3
    assert all(math.isfinite(c["score"]) or math.isnan(c["score"]) for c in res)


def test_malicious_inf_scores():
    """Verify +inf and -inf in candidate scores and secondary models do not crash."""
    cands = [
        {"smiles": "A", "formula": "F", "score": float("inf")},
        {"smiles": "B", "formula": "F", "score": float("-inf")},
        {"smiles": "C", "formula": "F", "score": 5.0},
    ]
    ice = {"A": float("inf"), "B": float("-inf"), "C": 0.5}
    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice)
    assert len(res) == 3


def test_malicious_none_scores_and_candidates():
    """Verify explicit None in candidate list or scores falls back gracefully."""
    # None candidates list
    assert fuse_kinetic_isomer_scores(None) == []

    # None scores inside candidate dict
    cands = [
        {"smiles": "A", "formula": "F", "score": None, "final_score": None, "base_score": 10.0},
        {"smiles": "B", "formula": "F", "score": None, "final_score": None, "base_score": 5.0},
    ]
    ice = {"A": None, "B": 0.8}
    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice)
    assert len(res) == 2


def test_missing_formula_rdkit_isomer_resolution():
    """Verify that candidates lacking 'formula' key have formulas automatically
    inferred via RDKit, enabling correct isomer grouping and re-ranking.
    """
    cands = [
        {"smiles": "CCO", "score": 10.0},     # Ethanol (C2H6O)
        {"smiles": "COC", "score": 9.0},      # Dimethyl ether (C2H6O)
        {"smiles": "CCCC", "score": 8.0},     # Butane (C4H10)
    ]
    ice = {"CCO": 0.1, "COC": 0.9, "CCCC": 0.5}

    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice, w_base=0.0)

    assert len(res) == 3
    # COC and CCO are isomers: COC promoted to slot 0 because ice_score is 0.9 > 0.1
    assert res[0]["smiles"] == "COC"
    assert res[1]["smiles"] == "CCO"
    # Butane is not an isomer: strictly preserved at slot 2
    assert res[2]["smiles"] == "CCCC"
    assert res[0]["formula"] == "C2H6O"
    assert res[1]["formula"] == "C2H6O"
    assert res[2]["formula"] == "C4H10"


def test_invalid_smiles_graceful_handling():
    """Verify that invalid SMILES strings fall back to UNKNOWN formula and do not crash."""
    cands = [
        {"smiles": "NOT_A_VALID_SMILES_1", "score": 10.0},
        {"smiles": "NOT_A_VALID_SMILES_2", "score": 5.0},
    ]
    ice = {"NOT_A_VALID_SMILES_1": 0.1, "NOT_A_VALID_SMILES_2": 0.9}

    res = fuse_kinetic_isomer_scores(cands, ice_scores=ice)

    assert len(res) == 2
    # Because formulas could not be parsed, they are treated as distinct singletons
    assert res[0]["smiles"] == "NOT_A_VALID_SMILES_1"
    assert res[1]["smiles"] == "NOT_A_VALID_SMILES_2"


def test_empty_candidate_lists():
    """Verify all kinetic isomer functions handle empty inputs cleanly."""
    assert fuse_kinetic_isomer_scores([]) == []
    assert select_isomer_prediction_candidates([]) == []
    assert extract_formula_groups([]) == {}
    assert compute_group_z_scores([]) == []
    assert rerank_same_formula_multi([], None, [], [], []) == []
