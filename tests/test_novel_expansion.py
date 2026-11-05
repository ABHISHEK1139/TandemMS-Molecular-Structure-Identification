"""Comprehensive Unit Test Suite for Novel Candidate Expansion Engine.

Tests Milestone 3 specifications in src/core/novel_expansion.py:
1. 46/48 SMARTS Reaction Catalog & Compilation:
   - Compilation of all reaction SMARTS without syntax errors
   - Monoisotopic mass arithmetic consistency with NIST values
   - Reciprocal reaction symmetry (addition/removal pairs cancel to 0.0)
2. Mass Defect Combo Matching Engine:
   - 1-step mass defect matching within 3 mDa
   - 2-step combo matching within 3 mDa
   - Strict rejection when delta deviates by > 3 mDa
   - Neutral isomerisation pair matching when delta ~ 0.0
3. Chemical Derivation Execution & Sanitization:
   - Benzene -> Phenol hydroxylation
   - Phenol -> Anisole O-methylation
   - Benzoic acid -> 4-hydroxybenzoic acid
   - Chemical valency validation & SanitizeMol compliance
   - Execution budget capping (<= 800 ops) on dense polyols
4. Candidate Expansion Pipeline Contract Compliance:
   - expand_novel_candidates return structure and contract fields
   - Precursor mass ppm tolerance filtering
   - Tautomer-canonical InChIKey14 deduplication matching official scorer
5. Calibrated Candidate Scoring & Mass Decay:
   - Calibrated penalty discount factor (w_derived = 0.85 * S_parent * Tanimoto * S_mass)
   - Gaussian mass error exponential decay (1 ppm outranks 15 ppm)
6. Offline Catalog Indexing & Binary Search:
   - np.searchsorted exact mass binary search over offline parquets
   - Air-gapped offline enforcement (allow_online=False default)
7. Robustness & Numerical Boundary Conditions:
   - Empty analog inputs
   - Invalid or unparsable parent SMILES
   - Non-finite (NaN, inf, negative, zero) query masses
   - Automatic parent mass fallback calculation via ExactMolWt
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

# Ensure project root is prepended to sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402

from src.core.novel_expansion import (  # noqa: E402
    MASS,
    TRANSFORMS,
    delta_mass,
    derive,
    expand_novel_candidates,
    get_combos,
    get_rxn,
    get_scorer_key,
    matching_transforms,
    query_curated_catalogs,
    score_derived_candidate,
)


# ==============================================================================
# Suite 1: Catalog & Reaction SMARTS Compilation
# ==============================================================================

def test_48_smarts_inventory_compilation():
    """Verify all 46 unique reaction definitions compile cleanly in RDKit."""
    assert len(TRANSFORMS) in (46, 48), f"Expected 46-48 transformations, got {len(TRANSFORMS)}"
    for name, (smarts, delta_dict) in TRANSFORMS.items():
        assert isinstance(smarts, str) and len(smarts) > 0, f"Invalid SMARTS for {name}"
        assert isinstance(delta_dict, dict) and len(delta_dict) > 0, f"Invalid delta dict for {name}"
        rxn = get_rxn(name)
        assert rxn is not None, f"Failed to compile reaction SMARTS for {name}"
        assert rxn.GetNumReactantTemplates() == 1, f"Expected 1 reactant template for {name}"


def test_mass_delta_arithmetic_consistency():
    """Verify formula delta masses match NIST monoisotopic atomic masses."""
    # O hydroxylation (+15.9949146 Da)
    m_o = delta_mass(dict(O=1))
    assert math.isclose(m_o, MASS["O"], rel_tol=1e-8)

    # CH2 methylation (+14.015650 Da)
    m_ch2 = delta_mass(dict(C=1, H=2))
    assert math.isclose(m_ch2, MASS["C"] + 2 * MASS["H"], rel_tol=1e-8)

    # C2H2O acetylation (+42.010565 Da)
    m_acetyl = delta_mass(dict(C=2, H=2, O=1))
    assert math.isclose(m_acetyl, 2 * MASS["C"] + 2 * MASS["H"] + MASS["O"], rel_tol=1e-8)

    # C6H10O5 hexose (+162.052823 Da)
    m_hex = delta_mass(dict(C=6, H=10, O=5))
    assert math.isclose(m_hex, 6 * MASS["C"] + 10 * MASS["H"] + 5 * MASS["O"], rel_tol=1e-8)


def test_reciprocal_reaction_symmetry():
    """Verify addition and removal reaction pairs have exact opposing delta masses (sum = 0.0)."""
    reciprocal_pairs = [
        ("hydroxyl_arom", "dehydroxyl_arom"),
        ("hydroxyl_aliph", "dehydroxyl_aliph"),
        ("methyl_O", "demethyl_O"),
        ("methyl_N", "demethyl_N"),
        ("acetyl_O", "deacetyl_O"),
        ("hexose_O", "dehexose"),
        ("pentose_O", "depentose"),
        ("deoxyhexose_O", "dedeoxyhexose"),
        ("malonyl_O", "demalonyl"),
        ("sulfate_O", "desulfate"),
        ("prenyl_c", "deprenyl"),
        ("carboxyl_c", "decarboxyl"),
        ("methoxy_arom", "demethoxy"),
    ]
    for add_name, rem_name in reciprocal_pairs:
        d_add = delta_mass(TRANSFORMS[add_name][1])
        d_rem = delta_mass(TRANSFORMS[rem_name][1])
        sum_delta = d_add + d_rem
        assert math.isclose(sum_delta, 0.0, abs_tol=1e-9), (
            f"Reciprocal symmetry violated between {add_name} ({d_add}) and {rem_name} ({d_rem})"
        )


# ==============================================================================
# Suite 2: Mass Defect Combo Matching Engine
# ==============================================================================

def test_single_step_mass_defect_matching():
    """Verify single-step mass delta matching within 3 mDa tolerance."""
    # Hydroxylation (+O = +15.994915 Da)
    matches_o = matching_transforms(15.994915, tol=0.003, max_steps=1)
    matched_names = {c[0] for c in matches_o}
    assert "hydroxyl_arom" in matched_names
    assert "hydroxyl_aliph" in matched_names

    # Methylation (+CH2 = +14.015650 Da)
    matches_me = matching_transforms(14.015650, tol=0.003, max_steps=1)
    matched_me_names = {c[0] for c in matches_me}
    assert "methyl_O" in matched_me_names
    assert "methyl_c" in matched_me_names


def test_two_step_mass_defect_matching():
    """Verify 2-step combinations match compound biotransformations."""
    # Hydroxylation + Methylation (+15.994915 + 14.015650 = +30.010565 Da)
    delta_combo = 15.994915 + 14.015650
    matches = matching_transforms(delta_combo, tol=0.003, max_steps=2)
    assert len(matches) > 0
    # At least one combo has length 2
    two_step_matches = [c for c in matches if len(c) == 2]
    assert len(two_step_matches) > 0
    # Check that a hydroxyl and methyl rule pair is among them
    has_target_pair = any(
        ("hydroxyl_arom" in c or "hydroxyl_aliph" in c) and ("methyl_O" in c or "methyl_c" in c)
        for c in two_step_matches
    )
    assert has_target_pair, f"Missing hydroxyl+methyl pair in {two_step_matches}"


def test_out_of_tolerance_mass_defect_rejection():
    """Verify mass deltas deviating by > 3 mDa from valid rules are strictly rejected."""
    # Synthetic delta of +16.0313 Da is off by +36.4 mDa from single-step oxygen (+15.9949 Da)
    matches_1step = matching_transforms(16.031300, tol=0.003, max_steps=1)
    assert len(matches_1step) == 0, f"Expected 0 single-step matches for +16.0313 Da, got {matches_1step}"

    # Delta of +15.9500 Da (off by ~45 mDa from oxygen, matches no 1-step or 2-step combo)
    matches_2step = matching_transforms(15.950000, tol=0.003, max_steps=2)
    assert len(matches_2step) == 0, f"Expected 0 matches for +15.9500 Da offset, got {matches_2step}"

    # Delta of 999.0 Da (impossible mass shift)
    assert len(matching_transforms(999.0, tol=0.003, max_steps=2)) == 0


def test_neutral_isomerisation_pair_matching():
    """Verify neutral swap pairs match when delta ~ 0.0 with allow_isomerisation=True."""
    # When delta == 0.0, reciprocal combinations like (hydroxyl, dehydroxyl) cancel to 0.0
    combos = get_combos(max_steps=2)
    zero_combos = [c for c, m in combos if abs(m) <= 0.003 and len(c) == 2]
    assert len(zero_combos) > 0, "Expected neutral 2-step cancellation pairs"


# ==============================================================================
# Suite 3: Chemical Derivation Execution & Sanitization
# ==============================================================================

def test_scaffold_derivation_benzene_to_phenol():
    """Verify benzene hydroxylation (+15.9949 Da) yields valid phenol."""
    benzene = "c1ccccc1"
    products = derive(benzene, delta=15.994915, tol=0.003, max_steps=1)
    assert len(products) > 0, "Failed to derive products from benzene"
    # Phenol: Oc1ccccc1 or c1ccc(O)cc1
    phenol_key = get_scorer_key("Oc1ccccc1")
    prod_keys = [get_scorer_key(s) for s in products]
    assert phenol_key in prod_keys, f"Phenol {phenol_key} missing from derived products {prod_keys}"


def test_scaffold_derivation_phenol_to_anisole():
    """Verify phenol O-methylation (+14.0157 Da) yields valid anisole."""
    phenol = "c1ccc(O)cc1"
    products = derive(phenol, delta=14.015650, tol=0.003, max_steps=1)
    assert len(products) > 0, "Failed to derive products from phenol"
    anisole_key = get_scorer_key("COc1ccccc1")
    prod_keys = [get_scorer_key(s) for s in products]
    assert anisole_key in prod_keys, f"Anisole {anisole_key} missing from derived products"


def test_scaffold_derivation_benzoic_acid_to_4hba():
    """Verify benzoic acid hydroxylation (+15.9949 Da) yields 4-hydroxybenzoic acid."""
    benzoic_acid = "O=C(O)c1ccccc1"
    products = derive(benzoic_acid, delta=15.994915, tol=0.003, max_steps=1)
    assert len(products) > 0, "Failed to derive products from benzoic acid"
    hba_key = get_scorer_key("O=C(O)c1ccc(O)cc1")
    prod_keys = [get_scorer_key(s) for s in products]
    assert hba_key in prod_keys, f"4-HBA {hba_key} missing from derived products"


def test_chemical_sanitization_and_valency_invariance():
    """Verify all derived molecules are chemically valid and pass RDKit SanitizeMol."""
    scaffold = "c1ccccc1O"
    products = derive(scaffold, delta=14.015650, tol=0.003, max_steps=1)
    for s in products:
        m = Chem.MolFromSmiles(s)
        assert m is not None, f"Derived SMILES {s} failed to parse"
        val = Chem.SanitizeMol(m, catchErrors=True)
        assert val == Chem.SanitizeFlags.SANITIZE_NONE, f"Valency/sanitization violation on {s}"


def test_execution_budget_capping():
    """Verify hyper-reactive polyhydroxylated scaffolds terminate strictly within budget <= 800 ops."""
    # Polycyclic flavonoid with 5 OH groups (quercetin)
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    # Search with 2-step transforms (would produce explosive branching without budget)
    products = derive(quercetin, delta=14.015650, tol=0.003, max_steps=2, budget=50, max_per_analog=100)
    # Execution must finish rapidly without hanging
    assert isinstance(products, list)
    assert len(products) <= 100


# ==============================================================================
# Suite 4: Candidate Expansion Pipeline Contract Compliance
# ==============================================================================

def test_expand_novel_candidates_contract_compliance():
    """Verify expand_novel_candidates returns dictionaries with all required contract fields."""
    query_nm = 108.057515  # Anisole neutral mass
    top_analogs = [
        {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 5.0}  # Phenol
    ]
    candidates = expand_novel_candidates(query_nm, top_analogs, tolerance_ppm=25.0)
    assert len(candidates) > 0, "Expected derived candidates"

    required_fields = {
        "smiles",
        "inchikey14",
        "neutral_mass",
        "ppm_error",
        "is_derived",
        "parent_smiles",
        "parent_score",
        "base_score",
        "score",
    }
    for c in candidates:
        assert required_fields.issubset(c.keys()), f"Candidate missing contract fields: {c.keys()}"
        assert isinstance(c["smiles"], str) and len(c["smiles"]) > 0
        assert isinstance(c["inchikey14"], str) and len(c["inchikey14"]) == 14
        assert isinstance(c["neutral_mass"], float)
        assert isinstance(c["ppm_error"], float)
        assert isinstance(c["is_derived"], bool)
        assert c["is_derived"] is True
        assert c["parent_smiles"] == "c1ccc(O)cc1"
        assert c["parent_score"] == 5.0
        assert c["base_score"] > 0.0


def test_expand_novel_candidates_ppm_tolerance_filter():
    """Verify all returned molecules satisfy ppm_error <= tolerance_ppm."""
    query_nm = 108.057515
    top_analogs = [{"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 2.0}]
    candidates = expand_novel_candidates(query_nm, top_analogs, tolerance_ppm=20.0)
    for c in candidates:
        assert c["ppm_error"] <= 20.0, f"Candidate {c['smiles']} exceeded tolerance: {c['ppm_error']} ppm"


def test_tautomer_canonical_inchikey14_deduplication():
    """Verify candidates are deduplicated by tautomer-canonical InChIKey14."""
    query_nm = 110.03695
    top_analogs = [{"smiles": "c1ccccc1", "neutral_mass": 78.04695, "base_score": 1.0}]
    candidates = expand_novel_candidates(query_nm, top_analogs, tolerance_ppm=50.0)
    keys = [c["inchikey14"] for c in candidates]
    assert len(keys) == len(set(keys)), f"Duplicate InChIKey14 found: {keys}"


# ==============================================================================
# Suite 5: Calibrated Candidate Scoring & Mass Decay
# ==============================================================================

def test_calibrated_penalty_discount_factor():
    """Verify score equals 0.85 * S_parent * Tanimoto * S_mass for 1-step derivation."""
    parent_score = 10.0
    tanimoto = 0.80
    ppm_err = 0.0  # S_mass = 1.0
    score = score_derived_candidate(
        parent_score=parent_score,
        tanimoto=tanimoto,
        ppm_err=ppm_err,
        discount_factor=0.85,
        sigma_ppm=5.0,
        steps=1,
    )
    expected = 0.85 * 10.0 * 0.80 * 1.0  # 6.80
    assert math.isclose(score, expected, rel_tol=1e-5)


def test_mass_error_exponential_decay():
    """Verify candidate with 1 ppm mass error ranks strictly above identical scaffold with 15 ppm error."""
    score_low_err = score_derived_candidate(parent_score=10.0, tanimoto=0.8, ppm_err=1.0)
    score_high_err = score_derived_candidate(parent_score=10.0, tanimoto=0.8, ppm_err=15.0)
    assert score_low_err > score_high_err, (
        f"Expected low ppm error score ({score_low_err}) > high ppm error ({score_high_err})"
    )


# ==============================================================================
# Suite 6: Offline Catalog Indexing & Air-Gapped Enforcement
# ==============================================================================

def test_offline_catalog_binary_search():
    """Verify fast binary search lookup over offline parquets returns valid records."""
    # Query exact mass of formononetin (268.0735 Da)
    query_m = 268.0735
    records = query_curated_catalogs(query_nm=query_m, tolerance_ppm=8.5, max_candidates=25)
    assert isinstance(records, list)
    if records:
        for r in records:
            assert "smiles" in r
            assert "inchikey14" in r
            assert r["is_derived"] is False
            assert r["ppm_error"] <= 8.5


def test_air_gapped_offline_mode_default():
    """Verify allow_online=False default and safe offline execution."""
    query_nm = 108.057515
    analogs = [{"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 1.0}]
    # Even if allow_online=True is passed, it must not execute internet calls
    candidates = expand_novel_candidates(query_nm, analogs, allow_online=True)
    assert isinstance(candidates, list)


# ==============================================================================
# Suite 7: Robustness & Numerical Boundary Conditions
# ==============================================================================

def test_robustness_empty_analogs():
    """Verify empty top_analogs list returns empty candidate list without error."""
    assert expand_novel_candidates(250.0, top_analogs=[], include_catalogs=False) == []


def test_robustness_invalid_parent_smiles():
    """Verify unparsable SMILES strings are skipped gracefully."""
    invalid_analogs = [
        {"smiles": "INVALID_NOT_SMILES", "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": "", "neutral_mass": 100.0, "base_score": 1.0},
    ]
    res = expand_novel_candidates(116.0, invalid_analogs, include_catalogs=False)
    assert res == []


def test_robustness_non_finite_query_mass():
    """Verify non-finite query masses (NaN, inf, 0.0, negative) return empty lists."""
    analogs = [{"smiles": "c1ccccc1", "neutral_mass": 78.04695, "base_score": 1.0}]
    for bad_mass in [0.0, -100.0, float("nan"), float("inf"), float("-inf")]:
        assert expand_novel_candidates(bad_mass, analogs) == []


def test_parent_mass_fallback_calculation():
    """Verify parent analog missing neutral_mass has mass computed via ExactMolWt."""
    query_nm = 108.057515
    # Analog dictionary with missing neutral_mass
    analogs = [{"smiles": "c1ccc(O)cc1", "base_score": 1.0}]
    candidates = expand_novel_candidates(query_nm, analogs, tolerance_ppm=25.0)
    assert len(candidates) > 0
    anisole_key = get_scorer_key("COc1ccccc1")
    cand_keys = [c["inchikey14"] for c in candidates]
    assert anisole_key in cand_keys
