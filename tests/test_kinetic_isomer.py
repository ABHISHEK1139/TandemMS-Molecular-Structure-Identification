"""Comprehensive Unit Test Suite for Kinetic Isomer Discrimination and Slot-Preserving Fusion.

Covers Milestone 2 requirements:
- Sample standard deviation z-score standardization (ddof=1, pandas semantics)
- Formula grouping and candidate pre-filtering (filtering singletons and candidates beyond top_n)
- Multi-model kinetic intensity fusion:
    fused = w_base * z(ranker) + lam_ice * z(ice) + lam_gl * z(gl)
- Strict slot preservation: isobaric candidates swap only within their original rank slots;
  non-isomeric slots and overall candidate set membership are invariant
- Discretization on a tie_eps = 1e-9 grid for stable, deterministic tie-breaking
- Absolute preservation of quartic direct priority shielded Class 1 reference matches
- Input immutability and graceful fallback under missing or non-finite inputs
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.core.kinetic_isomer import (
    compute_group_z_scores,
    compute_sample_z_scores,
    extract_formula_groups,
    filter_ice_candidates,
    fuse_kinetic_isomer_scores,
    ice_candidates,
    rerank_multi,
    rerank_multi_isomers,
    rerank_same_formula_multi,
    select_isomer_prediction_candidates,
    z_score_sample,
)
from src.core.shielding import apply_quartic_shielding


# ==============================================================================
# Group 1: Sample Z-Score Standardization (ddof=1, pandas semantics)
# ==============================================================================


def test_zscore_ddof1_exact_values():
    """T1: Exact values for standard vector [10.0, 20.0, 30.0].

    Mean = 20.0, Var = ((10-20)^2 + (20-20)^2 + (30-20)^2) / (3 - 1) = 200 / 2 = 100.
    Std = 10.0 (ddof=1).
    z = [-1.0, 0.0, +1.0].
    """
    vals = [10.0, 20.0, 30.0]
    z = compute_group_z_scores(vals)
    assert len(z) == 3
    assert math.isclose(z[0], -1.0, abs_tol=1e-12)
    assert math.isclose(z[1], 0.0, abs_tol=1e-12)
    assert math.isclose(z[2], 1.0, abs_tol=1e-12)

    # Test aliases
    assert compute_sample_z_scores(vals) == z
    assert z_score_sample(vals, ddof=1) == z


def test_zscore_two_elements_symmetry():
    """T2: Exact values and symmetry for 2 elements [1.0, 3.0].

    Mean = 2.0, Var = ((1-2)^2 + (3-2)^2) / 1 = 2.0.
    Std = sqrt(2).
    z = [-1 / sqrt(2), +1 / sqrt(2)] ~= [-0.70710678, +0.70710678].
    """
    vals = [1.0, 3.0]
    z = compute_group_z_scores(vals)
    expected = 1.0 / math.sqrt(2.0)
    assert len(z) == 2
    assert math.isclose(z[0], -expected, abs_tol=1e-9)
    assert math.isclose(z[1], expected, abs_tol=1e-9)
    assert math.isclose(z[0] + z[1], 0.0, abs_tol=1e-12)


def test_zscore_singleton_and_empty():
    """T3: Singletons and empty inputs safely return 0.0 without division error."""
    assert compute_group_z_scores([]) == []
    assert compute_group_z_scores([10.0]) == [0.0]
    assert compute_group_z_scores([None]) == [0.0]
    assert compute_group_z_scores([float("nan")]) == [0.0]


def test_zscore_zero_variance():
    """T4: Identical elements (zero variance) safely evaluate to 0.0."""
    vals = [5.0, 5.0, 5.0, 5.0]
    z = compute_group_z_scores(vals)
    assert z == [0.0, 0.0, 0.0, 0.0]


def test_zscore_non_finite_and_missing():
    """T5: Missing, NaN, and infinite values are masked and assigned 0.0."""
    vals = [10.0, None, 30.0, float("nan"), float("inf"), float("-inf")]
    z = compute_group_z_scores(vals)
    # Valid entries are only 10.0 and 30.0 (n = 2)
    expected_scale = 1.0 / math.sqrt(2.0)
    assert math.isclose(z[0], -expected_scale, abs_tol=1e-9)
    assert z[1] == 0.0
    assert math.isclose(z[2], expected_scale, abs_tol=1e-9)
    assert z[3] == 0.0
    assert z[4] == 0.0
    assert z[5] == 0.0


def test_zscore_scale_and_location_invariance():
    """T6: Scale and location affine invariance: z(a * x + b) == z(x)."""
    vals = [2.5, 7.1, 14.8, 22.0]
    z1 = compute_group_z_scores(vals)
    a, b = 3.5, -12.4
    vals_transformed = [a * x + b for x in vals]
    z2 = compute_group_z_scores(vals_transformed)

    for v1, v2 in zip(z1, z2):
        assert math.isclose(v1, v2, abs_tol=1e-9)


# ==============================================================================
# Group 2: Candidate Filtering & Formula Grouping
# ==============================================================================


def test_candidate_selection_ice_candidates():
    """T7: Pre-filtering drops singletons, trims past top_n, and deduplicates."""
    candidates = [
        {"smiles": "C1", "formula": "C6H12O2"},
        {"smiles": "C2", "formula": "C7H14O2"},  # singleton
        {"smiles": "C3", "formula": "C6H12O2"},
        {"smiles": "C1", "formula": "C6H12O2"},  # duplicate SMILES
        {"smiles": "C4", "formula": "C8H16O2"},  # multi outside top_n=4
        {"smiles": "C5", "formula": "C8H16O2"},  # multi outside top_n=4
    ]
    # At top_n=4, C6H12O2 has count 3, C7H14O2 has count 1.
    # C4 and C5 are at indices 4 and 5 (beyond top_n=4).
    selected = select_isomer_prediction_candidates(candidates, top_n=4)
    assert selected == ["C1", "C3"]

    # Verify aliases
    assert filter_ice_candidates(candidates, top_n=4) == ["C1", "C3"]
    assert ice_candidates(candidates, top_n=4) == ["C1", "C3"]

    # Test sequence of strings + formulas input signature
    smis = ["S1", "S2", "S3", "S4"]
    forms = ["F1", "F2", "F1", "F3"]
    sel_str = select_isomer_prediction_candidates(smis, formulas=forms, top_n=4)
    assert sel_str == ["S1", "S3"]


def test_formula_grouping_basic_and_boundary():
    """T8: extract_formula_groups groups indices and respects top_n boundary."""
    formulas = ["C6H12O2", "C7H14O2", "C6H12O2", "C8H16O2", "C6H12O2", "C8H16O2"]
    # Up to top_n=4: formulas[:4] = ["C6H12O2", "C7H14O2", "C6H12O2", "C8H16O2"]
    # C6H12O2 has indices [0, 2] (len >= 2)
    # C7H14O2 has [1] (len < 2, omitted)
    # C8H16O2 has [3] (index 5 is outside top_n=4, so len=1, omitted)
    groups = extract_formula_groups(formulas, top_n=4, min_size=2)
    assert groups == {"C6H12O2": [0, 2]}

    # Up to top_n=6: C8H16O2 now includes index 5, so len=2
    groups_full = extract_formula_groups(formulas, top_n=6, min_size=2)
    assert groups_full == {"C6H12O2": [0, 2, 4], "C8H16O2": [3, 5]}


# ==============================================================================
# Group 3: Strict Slot Preservation Mechanics
# ==============================================================================


def test_slot_preservation_single_group():
    """T9: Single isomer group interleaved with distinct molecules preserves non-group slots."""
    # Group C6H12O2 is at indices [1, 4, 7]
    smiles = ["M0", "I1", "M2", "M3", "I4", "M5", "M6", "I7", "M8"]
    formulas = ["F_A", "C6H12O2", "F_B", "F_C", "C6H12O2", "F_D", "F_E", "C6H12O2", "F_F"]
    scores = [10.0, 5.0, 9.0, 8.0, 4.0, 7.0, 6.0, 3.0, 2.0]

    # Forward model strongly favors I7 (score 0.95), then I4 (0.80), then I1 (0.10)
    score_dict = {"I1": 0.10, "I4": 0.80, "I7": 0.95}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[score_dict],
        lams=[1.0],
        w_base=0.1,  # forward score dominates
        top_n=10,
        min_covered=2,
    )

    # Slots 0, 2, 3, 5, 6, 8 must be strictly identical (identity mapping)
    for slot in [0, 2, 3, 5, 6, 8]:
        assert order[slot] == slot, f"Non-group slot {slot} was moved to {order[slot]}"

    # Slots 1, 4, 7 must be occupied by permutation of {1, 4, 7}
    group_slots = {order[1], order[4], order[7]}
    assert group_slots == {1, 4, 7}

    # Since I7 has highest forward score, it should be promoted to slot 1
    assert order[1] == 7
    assert order[4] == 4
    assert order[7] == 1


def test_slot_preservation_multiple_interleaved_groups():
    """T10: Two distinct formula groups swap only within their respective slot sets."""
    # Group A at slots [0, 3, 6], Group B at slots [1, 4, 8], Singletons at [2, 5, 7]
    smiles = ["A0", "B1", "S2", "A3", "B4", "S5", "A6", "S7", "B8"]
    formulas = ["FA", "FB", "FS1", "FA", "FB", "FS2", "FA", "FS3", "FB"]
    scores = [9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0]

    # Group A: A6 is best forward scorer
    # Group B: B8 is best forward scorer
    forward_scores = {"A0": 0.1, "A3": 0.5, "A6": 0.9, "B1": 0.2, "B4": 0.3, "B8": 0.8}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[forward_scores],
        lams=[2.0],
        w_base=0.1,
        top_n=10,
        min_covered=2,
    )

    # Singletons must not move
    assert order[2] == 2
    assert order[5] == 5
    assert order[7] == 7

    # Group A slots: {0, 3, 6} strictly permuted within {0, 3, 6}
    assert {order[0], order[3], order[6]} == {0, 3, 6}
    # A6 promoted to slot 0
    assert order[0] == 6

    # Group B slots: {1, 4, 8} strictly permuted within {1, 4, 8}
    assert {order[1], order[4], order[8]} == {1, 4, 8}
    # B8 promoted to slot 1
    assert order[1] == 8


def test_sub_top60_invariance():
    """T11: Candidates at or beyond top_n are never moved, even if isobaric."""
    smiles = ["I0", "I1", "I2", "I3"]
    formulas = ["C6H12O2", "C6H12O2", "C6H12O2", "C6H12O2"]
    scores = [4.0, 3.0, 2.0, 1.0]
    # Set top_n = 2: only I0 and I1 are eligible for re-ranking; I2 and I3 cannot move
    forward_scores = {"I0": 0.1, "I1": 0.9, "I2": 0.95, "I3": 0.99}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[forward_scores],
        lams=[1.0],
        w_base=0.1,
        top_n=2,
        min_covered=2,
    )

    # I0 and I1 can swap within slots 0 and 1
    assert order[0] == 1
    assert order[1] == 0
    # I2 and I3 are beyond top_n=2 and MUST remain at index 2 and 3
    assert order[2] == 2
    assert order[3] == 3


def test_membership_conservation():
    """T12: Candidate multiset is strictly conserved (no duplication, omission, or alteration)."""
    smiles = [f"M_{i}" for i in range(20)]
    formulas = ["F1", "F2", "F1", "F3", "F2", "F1"] + ["FX"] * 14
    scores = [float(20 - i) for i in range(20)]
    sc = {f"M_{i}": (0.8 if i % 2 == 1 else 0.2) for i in range(20)}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[sc],
        lams=[0.5],
        top_n=10,
    )

    # Check permutation validity
    assert len(order) == 20
    assert sorted(order) == list(range(20))

    # Verify aliases produce identical permutation
    assert rerank_multi(smiles, None, scores, formulas, [sc], [0.5], top_n=10) == order
    assert rerank_multi_isomers(smiles, None, scores, formulas, [sc], [0.5], top_n=10) == order


# ==============================================================================
# Group 4: Multi-Model Fusion, Tie Breaking & Graceful Fallback
# ==============================================================================


def test_multi_model_fusion_weights():
    """T13: Multi-model fusion: z(ranker) + 0.5 * z(ice) + 0.5 * z(gl)."""
    # 3 candidates with formula F
    smiles = ["C1", "C2", "C3"]
    keys = ["K1", "K2", "K3"]
    formulas = ["F", "F", "F"]
    scores = [3.0, 2.0, 1.0]

    # ICE favors C2; GLACIER strongly favors C3
    ice_scores = {"C1": 0.10, "C2": 0.90, "C3": 0.50}
    gl_scores = {"C1": 0.20, "C2": 0.30, "C3": 0.95}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=keys,
        scores=scores,
        formulas=formulas,
        score_dicts=[ice_scores, gl_scores],
        lams=[0.5, 0.5],
        w_base=1.0,
        top_n=10,
        min_covered=2,
    )

    # Base z: [1.0, 0.0, -1.0]
    # ICE z: [-0.9449, +0.9449, 0.0] approx
    # GL z: [-0.8528, -0.5970, +1.4498] approx
    # C3 has: -1.0 + 0.5 * (0.0) + 0.5 * (1.4498) = -0.275
    # C2 has: 0.0 + 0.5 * (0.9449) + 0.5 * (-0.5970) = +0.174
    # C1 has: +1.0 + 0.5 * (-0.9449) + 0.5 * (-0.8528) = +0.101
    # Thus C2 wins, followed by C1, then C3
    assert order == [1, 0, 2]


def test_tie_breaking_eps_stability():
    """T14: Exact opposite signals discretize on tie_eps=1e-9 grid to preserve original rank."""
    smiles = ["C1", "C2"]
    formulas = ["F", "F"]
    scores = [2.0, 1.0]

    # Base z: [+1/sqrt(2), -1/sqrt(2)]
    # ICE z: [-1/sqrt(2), +1/sqrt(2)]
    # GL z:  [-1/sqrt(2), +1/sqrt(2)]
    # With lams=[0.5, 0.5]:
    # fused[0] = +1/sqrt(2) - 0.5/sqrt(2) - 0.5/sqrt(2) = 0.0
    # fused[1] = -1/sqrt(2) + 0.5/sqrt(2) + 0.5/sqrt(2) = 0.0
    # Binary float roundoff might produce +/- 1.1e-16.
    # tie_eps=1e-9 collapses both to exact 0.
    # Tie broken by original index (0 before 1).
    ice_scores = {"C1": 0.1, "C2": 0.9}
    gl_scores = {"C1": 0.2, "C2": 0.8}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[ice_scores, gl_scores],
        lams=[0.5, 0.5],
        w_base=1.0,
        top_n=10,
        min_covered=2,
        tie_eps=1e-9,
    )

    assert order == [0, 1]


def test_min_covered_threshold_respected():
    """T15: Formula group is bypassed when fewer than min_covered members are scored."""
    smiles = ["C1", "C2", "C3"]
    formulas = ["F", "F", "F"]
    scores = [3.0, 2.0, 1.0]
    # Only 1 candidate covered (below min_covered = 2)
    score_dict = {"C3": 0.99}

    order = rerank_same_formula_multi(
        smiles=smiles,
        keys=None,
        scores=scores,
        formulas=formulas,
        score_dicts=[score_dict],
        lams=[0.5],
        top_n=10,
        min_covered=2,
    )

    # Order remains untouched
    assert order == [0, 1, 2]


def test_graceful_degradation_missing_forward_models():
    """T16: Missing, empty, or None score dictionaries return identity permutation safely."""
    smiles = ["C1", "C2", "C3"]
    formulas = ["F", "F", "F"]
    scores = [3.0, 2.0, 1.0]

    assert rerank_same_formula_multi(smiles, None, scores, formulas, score_dicts=[]) == [0, 1, 2]
    assert rerank_same_formula_multi(smiles, None, scores, formulas, score_dicts=[{}]) == [0, 1, 2]
    assert rerank_same_formula_multi(smiles, None, scores, formulas, score_dicts=[None]) == [0, 1, 2]


# ==============================================================================
# Group 5: Shielded Class 1 Absolute Preservation & Downstream Contracts
# ==============================================================================


def test_class1_quartic_shielding_invariance():
    """T17: Direct reference match shielded by quartic priority bonus is NEVER overtaken.

    Class 1 direct reference match receives quartic bonus +10000 * sim^4 >= 2401.0.
    Even when forward models maximally favor an isomer decoy, the shielded match
    remains strictly at Rank 1.
    """
    candidates = [
        {"smiles": "REF_KNOWN", "inchikey14": "KEY_REF", "formula": "C6H12O2", "score": 1.5},
        {"smiles": "ISOMER_DECOY", "inchikey14": "KEY_DECOY", "formula": "C6H12O2", "score": 1.4},
    ]
    # Apply quartic shielding from M1
    direct_sims = {"KEY_REF": 0.85, "KEY_DECOY": 0.05}
    shielded = apply_quartic_shielding(candidates, direct_sims=direct_sims)
    # REF_KNOWN received bonus 10000 * (0.85^4) = 5220.06; total score ~ 5221.56
    assert shielded[0]["smiles"] == "REF_KNOWN"
    assert shielded[0]["score"] > 5000.0

    # Adversarial forward predictions: both models strongly favor ISOMER_DECOY
    ice_scores = {"REF_KNOWN": 0.01, "ISOMER_DECOY": 0.99}
    gl_scores = {"REF_KNOWN": 0.02, "ISOMER_DECOY": 0.98}

    fused = fuse_kinetic_isomer_scores(
        shielded,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
    )

    # Class 1 reference match MUST strictly remain at Rank 0 (Top-1)!
    assert fused[0]["smiles"] == "REF_KNOWN"
    assert fused[1]["smiles"] == "ISOMER_DECOY"


def test_non_isomeric_rank1_shielded():
    """T18: A candidate at Rank 1 with distinct formula is never displaced by lower isomer group."""
    candidates = [
        {"smiles": "DISTINCT_TOP", "formula": "C10H20O2", "score": 10.0},
        {"smiles": "ISO_A", "formula": "C6H12O2", "score": 5.0},
        {"smiles": "ISO_B", "formula": "C6H12O2", "score": 5.0},
    ]
    # Forward scores favor ISO_B over ISO_A to break the tie
    forward = {"ISO_A": 0.1, "ISO_B": 0.9}

    fused = fuse_kinetic_isomer_scores(
        candidates,
        score_dicts=[forward],
        lams=[1.0],
    )

    # DISTINCT_TOP remains at Rank 0
    assert fused[0]["smiles"] == "DISTINCT_TOP"
    # ISO_B promoted over ISO_A at slot 1
    assert fused[1]["smiles"] == "ISO_B"
    assert fused[2]["smiles"] == "ISO_A"


def test_fuse_kinetic_isomer_scores_contract_and_backward_compatibility():
    """T19: fuse_kinetic_isomer_scores adheres to M2 <-> M4 contract and backward compatibility."""
    candidates = [
        {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "score": 2.0},
        {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "score": 2.0},
    ]

    # Test backward compatibility with frag_scores (as used in e2e tests)
    frag_scores = {"CCCC(=O)OCC": 0.2, "CC(=O)OCCCC": 0.9}
    fused_legacy = fuse_kinetic_isomer_scores(
        candidates,
        frag_scores=frag_scores,
        w_base=1.0,
        w_frag=0.5,
    )

    assert len(fused_legacy) == 2
    assert fused_legacy[0]["smiles"] == "CC(=O)OCCCC"
    assert fused_legacy[0]["kinetic_fused"] is True
    assert fused_legacy[0]["frag_score"] == 0.9

    # Test multi-model ice + gl signature
    ice_sc = {"CCCC(=O)OCC": 0.3, "CC(=O)OCCCC": 0.85}
    gl_sc = {"CCCC(=O)OCC": 0.25, "CC(=O)OCCCC": 0.90}
    fused_multi = fuse_kinetic_isomer_scores(
        candidates,
        ice_scores=ice_sc,
        gl_scores=gl_sc,
    )
    assert fused_multi[0]["smiles"] == "CC(=O)OCCCC"
    assert fused_multi[0]["ice_score"] == 0.85
    assert fused_multi[0]["gl_score"] == 0.90


def test_input_immutability():
    """T20: Original input candidate list and candidate dicts are not mutated."""
    candidates = [
        {"smiles": "C1", "formula": "F", "score": 2.0},
        {"smiles": "C2", "formula": "F", "score": 1.0},
    ]
    cand_0_copy = dict(candidates[0])
    cand_1_copy = dict(candidates[1])

    fused = fuse_kinetic_isomer_scores(
        candidates,
        ice_scores={"C1": 0.1, "C2": 0.9},
        gl_scores={"C1": 0.2, "C2": 0.8},
    )

    # Input list was not modified in-place
    assert candidates[0] == cand_0_copy
    assert candidates[1] == cand_1_copy
    assert "kinetic_fused" not in candidates[0]
    # Returned list is new
    assert fused is not candidates
    assert fused[0] is not candidates[0]


# ==============================================================================
# Group 6: M2 Iteration 2 Remediation Tests
# ==============================================================================


def test_class1_quartic_shielding_n3_preservation():
    """T21: Shielded Class 1 match with N=3 isobaric candidates strictly preserves Rank 1."""
    candidates = [
        {"smiles": "REF_KNOWN", "formula": "C6H12O2", "score": 5221.5},
        {"smiles": "DECOY_1", "formula": "C6H12O2", "score": 1.5},
        {"smiles": "DECOY_2", "formula": "C6H12O2", "score": 1.4},
    ]
    # Forward models strongly favor decoys over authentic match
    ice_scores = {"REF_KNOWN": 0.01, "DECOY_1": 0.99, "DECOY_2": 0.95}
    gl_scores = {"REF_KNOWN": 0.01, "DECOY_1": 0.98, "DECOY_2": 0.96}

    fused = fuse_kinetic_isomer_scores(
        candidates,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
    )

    # Authentic match MUST be locked to slot 0
    assert fused[0]["smiles"] == "REF_KNOWN"
    assert fused[0]["score"] == 5221.5
    # Decoys are re-ranked within remaining slots (DECOY_1 beats DECOY_2)
    assert fused[1]["smiles"] == "DECOY_1"
    assert fused[2]["smiles"] == "DECOY_2"


def test_class1_quartic_shielding_n50_preservation():
    """T22: Shielded Class 1 match in realistic N=50 isobaric pool strictly preserves Rank 1."""
    N = 50
    candidates = [
        {"smiles": f"M_{i}", "formula": "C6H12O2", "score": 5220.0 if i == 0 else (1.5 - i * 0.01)}
        for i in range(N)
    ]
    ice_scores = {f"M_{i}": 0.01 if i == 0 else (0.8 + 0.001 * i) for i in range(N)}
    gl_scores = {f"M_{i}": 0.01 if i == 0 else (0.8 + 0.001 * i) for i in range(N)}

    fused = fuse_kinetic_isomer_scores(
        candidates,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
    )

    assert fused[0]["smiles"] == "M_0"
    assert fused[0]["score"] == 5220.0


def test_numpy_numeric_types_accepted():
    """T23: NumPy float32/float64/integer scores are accepted and properly standardized."""
    vals = [np.float32(10.0), np.float64(20.0), np.float32(30.0)]
    z = compute_group_z_scores(vals)
    assert len(z) == 3
    assert math.isclose(z[0], -1.0, abs_tol=1e-6)
    assert math.isclose(z[1], 0.0, abs_tol=1e-6)
    assert math.isclose(z[2], 1.0, abs_tol=1e-6)

    # In fusion pipeline
    cands = [
        {"smiles": "A", "formula": "F", "score": 2.0},
        {"smiles": "B", "formula": "F", "score": 2.0},
    ]
    ice = {"A": np.float32(0.1), "B": np.float32(0.9)}
    fused = fuse_kinetic_isomer_scores(cands, ice_scores=ice)
    assert fused[0]["smiles"] == "B"
    assert fused[1]["smiles"] == "A"


def test_mismatched_score_dicts_and_lams_raises_value_error():
    """T24: Mismatched lengths between score_dicts and lams raises ValueError."""
    smiles = ["A", "B"]
    scores = [2.0, 1.0]
    formulas = ["F", "F"]

    with pytest.raises(ValueError, match="Mismatch"):
        rerank_same_formula_multi(
            smiles=smiles,
            keys=None,
            scores=scores,
            formulas=formulas,
            score_dicts=[{"A": 0.1, "B": 0.9}, {"A": 0.2, "B": 0.8}],
            lams=[0.5],
        )

    with pytest.raises(ValueError, match="Mismatch"):
        fuse_kinetic_isomer_scores(
            [{"smiles": "A", "score": 1.0}],
            score_dicts=[{"A": 0.5}, {"A": 0.8}],
            lams=[0.5],
        )


def test_explicit_none_and_edge_case_inputs():
    """T25: Explicit None for candidates, scores, or query does not crash."""
    # None candidates safely returns empty list
    assert fuse_kinetic_isomer_scores(None) == []

    # Candidate with explicit None score fields safely falls back
    cands = [
        {"smiles": "A", "formula": "F", "score": None, "final_score": None, "base_score": 1.5},
        {"smiles": "B", "formula": "F", "score": None, "final_score": None, "base_score": 1.0},
    ]
    fused = fuse_kinetic_isomer_scores(cands, ice_scores={"A": 0.5, "B": 0.5})
    assert len(fused) == 2


def test_asymmetric_single_model_lambda_indexing():
    """T26: Providing only gl_scores with lams=[0.8] correctly uses lams[0]."""
    cands = [
        {"smiles": "A", "formula": "F", "score": 2.0},
        {"smiles": "B", "formula": "F", "score": 1.0},
    ]
    gl = {"A": 0.1, "B": 0.9}
    # With lams=[2.0], gl weight dominates base score
    fused = fuse_kinetic_isomer_scores(
        cands,
        ice_scores=None,
        gl_scores=gl,
        lams=[2.0],
        w_base=1.0,
    )
    assert fused[0]["smiles"] == "B"


def test_select_isomer_candidates_dicts_with_formulas():
    """T27: select_isomer_prediction_candidates handles dict sequence with separate formulas."""
    cands = [{"smiles": "S1"}, {"smiles": "S2"}, {"smiles": "S3"}]
    forms = ["F1", "F1", "F2"]
    sel = select_isomer_prediction_candidates(cands, formulas=forms, top_n=10)
    assert sel == ["S1", "S2"]


def test_huge_floats_variance_overflow_handled():
    """T28: Inputs with extreme magnitude (>= 1e160) do not raise OverflowError."""
    vals = [1e160, 2e160, 3e160]
    z = compute_group_z_scores(vals)
    assert len(z) == 3
    assert math.isclose(z[0], -1.0, abs_tol=1e-6)
    assert math.isclose(z[1], 0.0, abs_tol=1e-6)
    assert math.isclose(z[2], 1.0, abs_tol=1e-6)
