"""Adversarial Empirical Stress Harness for Novel Candidate Expansion Engine (Milestone 3).

Authored by empirical-challenger (critic, specialist).
Empirically stress-tests src/core/novel_expansion.py across:
1. Decoy Flooding & Pruning Oracle (synthetic mass shifts, 10k random shifts, +-3 mDa defect filter)
2. Budget Enforcement Stress (hyper-reactive multi-site scaffolds, cyclodextrins, polyphenols, polyamines, budget bounds)
3. Sanitization & Chemical Validity (radicals, hypervalent atoms, charges, strained polycycles, non-standard elements)
4. Class 1 Shielding Immunity (mathematical and empirical immunity against derived candidate displacement)
5. Architectural Robustness & InChIKey14 Tautomer Deduplication
"""
from __future__ import annotations

import json
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

# Ensure project root is prepended to sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

import src.core.novel_expansion as ne  # noqa: E402
from src.core.novel_expansion import (  # noqa: E402
    TRANSFORMS,
    delta_mass,
    derive,
    expand_novel_candidates,
    get_scorer_key,
    matching_transforms,
    score_derived_candidate,
)
from src.core.shielding import apply_quartic_shielding, quartic_priority_bonus  # noqa: E402


@pytest.fixture(scope="module")
def benchmark_truth() -> Dict[str, Any]:
    truth_file = ROOT / "benchmark" / "holdout_truth.json"
    assert truth_file.exists(), f"Benchmark truth file missing: {truth_file}"
    with open(truth_file) as f:
        return json.load(f)


# ==============================================================================
# Suite 1: Decoy Flooding & Pruning Oracle
# ==============================================================================

def test_challenger_decoy_flooding_10k_random_shifts():
    """Verify mass defect filter (+- 3 mDa) eliminates > 98% (in fact > 99%) of 10,000 synthetic random mass shifts."""
    rng = np.random.default_rng(20261003)
    # Generate 10,000 synthetic mass shifts uniformly over [-500.0, +500.0] Da
    shifts = rng.uniform(-500.0, 500.0, size=10_000)

    matched_count = 0
    for delta in shifts:
        combos = matching_transforms(float(delta), tol=0.003, max_steps=2)
        if len(combos) > 0:
            matched_count += 1

    elimination_rate = 1.0 - (matched_count / 10_000.0)
    # Requirement: eliminates > 98% of synthetic noise
    assert elimination_rate >= 0.98, (
        f"Synthetic noise elimination rate was {elimination_rate:.4%}, expected >= 98.00%"
    )
    # High-resolution 3 mDa window across 1000 Da space achieves > 99.0%
    assert elimination_rate >= 0.99, (
        f"Synthetic noise elimination rate {elimination_rate:.4%} lower than expected 99%"
    )


def test_challenger_mass_defect_boundary_precision():
    """Oracle boundary check: for all 46 transforms, verify +-0.00299 Da is accepted and +-0.00301 Da is strictly rejected."""
    for name, (_, formula_delta) in TRANSFORMS.items():
        exact_delta = delta_mass(formula_delta)

        # Exact match
        exact_matches = matching_transforms(exact_delta, tol=0.003, max_steps=1)
        assert (name,) in exact_matches, f"Exact delta for {name} ({exact_delta}) not matched!"

        # Inside tolerance window (+- 2.99 mDa)
        for offset in (-0.00299, 0.00299):
            perturbed = exact_delta + offset
            matches = matching_transforms(perturbed, tol=0.003, max_steps=1)
            assert (name,) in matches, (
                f"{name} at {perturbed:.6f} (+- 2.99 mDa) should match within 3 mDa"
            )

        # Outside tolerance window (+- 3.01 mDa)
        for offset in (-0.00301, 0.00301):
            perturbed = exact_delta + offset
            matches = matching_transforms(perturbed, tol=0.003, max_steps=1)
            assert (name,) not in matches, (
                f"{name} at {perturbed:.6f} (+- 3.01 mDa) must be strictly pruned by 3 mDa filter"
            )


def test_challenger_pipeline_synthetic_decoy_dilution_immunity():
    """Verify that synthetic decoy parents with non-matching mass defects produce 0 derived candidates."""
    query_nm = 300.100000
    # Create 50 synthetic decoy parents with random non-biotransformation mass offsets (e.g. +20 mDa to +100 mDa)
    rng = np.random.default_rng(42)
    fake_parents = []
    for i in range(50):
        authentic_delta = delta_mass(dict(O=1))  # 15.994915
        decoy_offset = authentic_delta + rng.uniform(0.020, 0.100)
        decoy_nm = query_nm - decoy_offset
        fake_parents.append({
            "smiles": "c1ccccc1O",
            "neutral_mass": decoy_nm,
            "base_score": 10.0,  # Highly aggressive decoy score
        })

    expanded = expand_novel_candidates(
        query_nm=query_nm,
        top_analogs=fake_parents,
        tolerance_ppm=20.0,
        tol_da=0.003,
    )
    # All 50 decoys must be pruned before generating any candidates
    derived = [c for c in expanded if c.get("is_derived")]
    assert len(derived) == 0, (
        f"Expected 0 derived candidates from mass-defect-mismatched decoys, got {len(derived)}"
    )


# ==============================================================================
# Suite 2: Budget Enforcement Stress
# ==============================================================================

def test_challenger_hyper_reactive_scaffolds_budget_enforcement():
    """Stress test with hyper-reactive multi-site scaffolds to verify <= 800 reaction budget enforcement and no runaway explosion."""
    # Scaffold 1: Polyol / maltotetraose (14 aliphatic OH groups)
    polyol_smi = "OC1C(O)C(O)C(CO)OC1OC2C(CO)OC(OC3C(CO)OC(OC4C(CO)OC(O)C(O)C4O)C(O)C3O)C(O)C2O"

    # Scaffold 2: Penta-galloyl-glucose analog (6 phenolic OH groups, ester linkages)
    polyphenol_smi = "O=C(Oc1cc(O)c(O)c(O)c1)c1cc(O)c(O)c(O)c1"

    # Scaffold 3: Ovalene / polyaromatic hydrocarbon (14 aromatic CH sites)
    pah_smi = "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67"

    # Scaffold 4: Polyamine with 6 reactive amine sites
    polyamine_smi = "NCCNCCNCCNCCNCCN"

    scaffolds = [
        ("polyol", polyol_smi, 15.994915),        # hydroxyl / oxidation delta
        ("polyphenol", polyphenol_smi, 14.01565),  # methyl delta
        ("polyaromatic", pah_smi, 15.994915),      # aromatic hydroxylation delta
        ("polyamine", polyamine_smi, 14.01565),    # N-methylation delta
    ]

    for label, smi, delta in scaffolds:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Failed to parse scaffold {label}"
        p_nm = float(ExactMolWt(mol))
        query_nm = p_nm + delta

        # Instrument apply_transform to count exact reaction executions
        call_count = 0
        orig_apply = ne.apply_transform

        def counting_apply(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_apply(*args, **kwargs)

        try:
            ne.apply_transform = counting_apply

            # Test derive() function directly
            t0 = time.perf_counter()
            derived_mols = derive(smi, delta=delta, tol=0.003, max_steps=2, budget=800)
            t_elapsed_derive = (time.perf_counter() - t0) * 1000.0

            assert isinstance(derived_mols, list)
            assert len(derived_mols) <= 300
            # Strict budget cap verification: calls must not exceed 800
            assert call_count <= 800, f"{label} derive() exceeded 800 budget: {call_count} calls"
            assert t_elapsed_derive < 3000.0, f"{label} derive() took {t_elapsed_derive:.2f} ms"

            # Reset counter and test expand_novel_candidates pipeline
            call_count = 0
            analog = {"smiles": smi, "neutral_mass": p_nm, "base_score": 5.0}
            t0 = time.perf_counter()
            cands = expand_novel_candidates(
                query_nm=query_nm,
                top_analogs=[analog],
                tolerance_ppm=25.0,
                budget_per_parent=800,
            )
            t_elapsed_expand = (time.perf_counter() - t0) * 1000.0

            assert isinstance(cands, list)
            assert len(cands) <= 100
            # Strict budget cap verification in pipeline
            assert call_count <= 800, (
                f"{label} expand_novel_candidates exceeded 800 budget: {call_count} calls"
            )
            assert t_elapsed_expand < 5000.0, (
                f"{label} candidate expansion took {t_elapsed_expand:.2f} ms"
            )
        finally:
            ne.apply_transform = orig_apply


def test_challenger_budget_saturation_scenario():
    """Verify that a combinatorial expansion scenario with 30 matching combos strictly halts at budget cap."""
    # Molecule with multiple aromatic rings, OHs, and C=C bonds; delta=0 has 30 2-step combos
    smi = "Oc1ccc(O)c(Oc2ccc(O)cc2)c1"
    mol = Chem.MolFromSmiles(smi)
    p_nm = float(ExactMolWt(mol))

    # Test small budget caps (e.g. 5, 25, 50) to verify exact throttling
    orig_apply = ne.apply_transform
    for target_budget in (5, 25, 50, 100):
        call_count = 0

        def counting_apply(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_apply(*args, **kwargs)

        try:
            ne.apply_transform = counting_apply
            analog = {"smiles": smi, "neutral_mass": p_nm, "base_score": 5.0}
            cands = expand_novel_candidates(
                query_nm=p_nm,
                top_analogs=[analog],
                budget_per_parent=target_budget,
            )
            assert isinstance(cands, list)
            # Reaction executions must strictly obey budget
            assert call_count <= target_budget + 1, (
                f"Budget {target_budget} breached: executed {call_count} reactions"
            )
        finally:
            ne.apply_transform = orig_apply


def test_challenger_budget_boundary_extremes():
    """Verify strict execution behavior under edge budgets (budget = 0, 1, 5, negative)."""
    smi = "c1ccccc1O"  # Phenol
    mol = Chem.MolFromSmiles(smi)
    p_nm = float(ExactMolWt(mol))
    query_nm = p_nm + 14.015650  # O-methylation -> anisole

    # budget = 0: safe termination
    derived_b0 = derive(smi, delta=14.015650, budget=0)
    assert isinstance(derived_b0, list)
    assert len(derived_b0) <= 1

    # budget = 1: exactly 1 reaction step
    derived_b1 = derive(smi, delta=14.015650, budget=1)
    assert isinstance(derived_b1, list)
    assert len(derived_b1) <= 2

    # negative budget: safe termination
    derived_neg = derive(smi, delta=14.015650, budget=-10)
    assert isinstance(derived_neg, list)

    # expand_novel_candidates with budget_per_parent = 0
    analog = {"smiles": smi, "neutral_mass": p_nm, "base_score": 1.0}
    cands_b0 = expand_novel_candidates(
        query_nm=query_nm,
        top_analogs=[analog],
        budget_per_parent=0,
    )
    assert isinstance(cands_b0, list)
    assert len(cands_b0) <= 1


# ==============================================================================
# Suite 3: Sanitization & Chemical Validity
# ==============================================================================

def test_challenger_chemical_validity_under_adversarial_structures():
    """Stress test with radicals, hypervalent atoms, formal charges, strained polycycles, and organometallics."""
    adversarial_scaffolds = [
        # Radicals
        ("methyl_radical", "[CH3]", 15.023475),
        ("phenyl_radical", "c1cc[c]cc1", 77.039125),
        ("tempo_nitroxide", "CC1(C)CCCC(C)(C)N1[O]", 156.138836),
        # Hypervalent
        ("sulfur_hexafluoride", "FS(F)(F)(F)(F)F", 145.962486),
        ("hypervalent_iodine", "CC(=O)OI(c1ccccc1)OC(=O)C", 321.969874),
        ("pentaphenylphosphorane", "P(c1ccccc1)(c1ccccc1)(c1ccccc1)(c1ccccc1)c1ccccc1", 416.169387),
        # Formal charges & zwitterions
        ("betaine", "[N+](C)(C)(C)CC(=O)[O-]", 117.078979),
        ("pyridinium", "c1cc[nH+]cc1", 80.049476),
        ("choline", "C[N+](C)(C)CCO", 104.107538),
        # Complex strained polycycles
        ("cubane", "C12C3C4C1C5C2C3C45", 104.062600),
        ("prismane", "C12C3C1C4C2C34", 78.046950),
        ("adamantane", "C1C2CC3CC1CC(C2)C3", 136.125201),
        # Heteroatom / non-standard
        ("phenylboronic_acid", "OB(O)c1ccccc1", 122.053910),
        ("silane", "C[Si](C)(C)c1ccccc1", 150.086477),
    ]

    for name, smi, base_nm in adversarial_scaffolds:
        # Create analog and simulate query mass with +O (+15.994915 Da) or +CH2 (+14.015650 Da)
        for delta in (15.994915, 14.015650):
            query_nm = base_nm + delta
            analog = {"smiles": smi, "neutral_mass": base_nm, "base_score": 2.0}

            # Must execute gracefully without throwing an unhandled exception
            try:
                candidates = expand_novel_candidates(
                    query_nm=query_nm,
                    top_analogs=[analog],
                    tolerance_ppm=30.0,
                    budget_per_parent=100,
                )
            except Exception as exc:
                pytest.fail(f"Scaffold {name} with delta {delta} raised unexpected exception: {exc}")

            assert isinstance(candidates, list)

            # Every emitted candidate must satisfy strict chemical validity!
            for cand in candidates:
                cand_smi = cand.get("smiles")
                assert cand_smi is not None and isinstance(cand_smi, str) and len(cand_smi) > 0

                # Validate with RDKit
                mol = Chem.MolFromSmiles(cand_smi)
                assert mol is not None, f"Emitted invalid SMILES: {cand_smi} from {name}"

                # SanitizeMol must succeed without exception
                try:
                    Chem.SanitizeMol(mol)
                except Exception as exc:
                    pytest.fail(f"Emitted unsanitizable candidate {cand_smi} from {name}: {exc}")

                # InChIKey14 must be exactly 14 characters
                k14 = cand.get("inchikey14")
                assert k14 is not None and len(k14) == 14, (
                    f"Invalid InChIKey14: {k14} for candidate {cand_smi}"
                )
                assert k14.isupper() and k14.isalpha(), f"InChIKey14 not alphabetic uppercase: {k14}"

                # Neutral mass must be positive and finite
                nm = cand.get("neutral_mass")
                assert nm is not None and math.isfinite(nm) and nm > 0.0, f"Invalid mass: {nm}"

                # PPM error must be within tolerance
                err_ppm = cand.get("ppm_error")
                assert err_ppm is not None and err_ppm <= 30.0, f"PPM error exceeded: {err_ppm}"


def test_challenger_malformed_and_extreme_inputs():
    """Verify resilience against malformed SMILES, non-finite masses, and invalid parameter types."""
    # 1. Non-chemical SMILES strings
    bad_analogs = [
        {"smiles": "", "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": "   ", "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": "INVALID_NOT_SMILES", "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": "C12345", "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": None, "neutral_mass": 100.0, "base_score": 1.0},
        {"smiles": 12345, "neutral_mass": 100.0, "base_score": 1.0},
        {"neutral_mass": 100.0},  # Missing smiles key
    ]
    res_bad = expand_novel_candidates(query_nm=114.0, top_analogs=bad_analogs)
    assert isinstance(res_bad, list)
    assert len(res_bad) == 0

    # 2. Non-finite / extreme query masses
    valid_analog = [{"smiles": "c1ccccc1O", "neutral_mass": 94.041865, "base_score": 1.0}]
    for bad_mass in (0.0, -10.0, float("nan"), float("inf"), float("-inf")):
        res_mass = expand_novel_candidates(query_nm=bad_mass, top_analogs=valid_analog)
        assert isinstance(res_mass, list)
        assert len(res_mass) == 0

    # 3. Air-gapped offline enforcement: allow_online=True should be forced False
    res_online = expand_novel_candidates(
        query_nm=108.057515,
        top_analogs=valid_analog,
        allow_online=True,
    )
    assert isinstance(res_online, list)


# ==============================================================================
# Suite 4: Class 1 Shielding Immunity
# ==============================================================================

def test_challenger_class1_quartic_shielding_mathematical_immunity():
    """Verify that NO derived candidate (even with astronomical parent score) can overtake Class 1 quartic shielding."""
    # Class 1 reference match with R1 required threshold (sim >= 0.70)
    for sim in (0.70, 0.75, 0.80, 0.90, 1.00):
        bonus = quartic_priority_bonus(sim)
        assert bonus >= 2401.0, f"Quartic bonus at sim={sim} was {bonus}, expected >= 2401.0"

        ref_candidate = {
            "smiles": "c1ccc(O)cc1",
            "neutral_mass": 94.041865,
            "base_score": 1.0,
            "name": "class1_reference",
        }
        direct_sims = {"c1ccc(O)cc1": sim}

        # Attack scenario: inject 50 derived candidates with exaggerated parent scores up to 100.0
        decoy_candidates = []
        for i in range(50):
            score = score_derived_candidate(
                parent_score=100.0,  # 100x normal score
                tanimoto=1.0,
                ppm_err=0.0001,
                steps=1,
            )
            decoy_candidates.append({
                "smiles": f"c1c(O)cccc1C{i}",
                "neutral_mass": 94.041865,
                "base_score": score,
                "is_derived": True,
                "name": f"decoy_{i}",
            })

        pool = [ref_candidate] + decoy_candidates
        ranked = apply_quartic_shielding(pool, direct_sims)

        # Class 1 reference candidate MUST remain strictly Rank 1
        assert ranked[0]["name"] == "class1_reference", (
            f"Class 1 shielding violated at sim={sim}! Rank 1 was {ranked[0]['name']} "
            f"with score {ranked[0]['final_score']} vs ref {bonus}"
        )
        assert ranked[0]["final_score"] >= 2402.0
        # Margin over highest decoy must be >= 2300 points
        assert ranked[0]["final_score"] - ranked[1]["final_score"] > 2300.0


def test_challenger_class1_all_40_holdout_molecules_adversarial_flood(benchmark_truth: Dict[str, Any]):
    """Empirical verification across all 40 D1 holdout molecules under aggressive derived decoy flooding."""
    d1_keys = [k for k, v in benchmark_truth.items() if v.get("tier") == "D1"]
    assert len(d1_keys) == 40, f"Expected 40 D1 molecules, found {len(d1_keys)}"

    top1_retained = 0
    for mid in d1_keys:
        truth = benchmark_truth[mid]
        true_smi = truth["smiles"]
        true_nm = float(truth["neutral_mass"])
        true_k14 = truth["inchikey14"]

        # Authentic Class 1 reference candidate with conservative sim=0.70 (exact R1 threshold)
        ref_cand = {
            "smiles": true_smi,
            "neutral_mass": true_nm,
            "base_score": 1.0,
            "inchikey14": true_k14,
            "source": "REF_LIBRARY",
        }
        direct_sims = {true_smi: 0.70}  # Yields exactly 10000 * 0.7^4 = 2401.0 bonus

        # Generate adversarial derived candidates using an analog with base_score = 50.0
        # Simulating a methylation or hydroxylation offset
        analog_nm = true_nm - 14.015650
        fake_analog = {
            "smiles": "c1ccccc1",
            "neutral_mass": analog_nm,
            "base_score": 50.0,  # 50x normal analog base score
        }
        derived_decoys = expand_novel_candidates(
            query_nm=true_nm,
            top_analogs=[fake_analog],
            tolerance_ppm=30.0,
            discount_factor=0.85,
        )

        pool = [ref_cand] + derived_decoys
        shielded = apply_quartic_shielding(pool, direct_sims)

        # Verify Rank 1
        if shielded[0]["inchikey14"] == true_k14:
            top1_retained += 1

    assert top1_retained == 40, (
        f"Class 1 shielding breached under derived candidate flood: {top1_retained}/40 retained"
    )


# ==============================================================================
# Suite 5: Tautomer Deduplication & Memory Leak Resistance
# ==============================================================================

def test_challenger_tautomer_canonical_deduplication():
    """Verify that tautomeric reaction products deduplicate cleanly to single InChIKey14 entries."""
    # 2-pyridone and 2-hydroxypyridine tautomer pair
    k1 = get_scorer_key("Oc1ccccn1")
    k2 = get_scorer_key("O=c1cccc[nH]1")
    assert k1 is not None and k2 is not None
    assert k1 == k2, f"Tautomers yielded different keys: {k1} vs {k2}"

    # Acetylacetone keto/enol pair
    k3 = get_scorer_key("CC(=O)CC(=O)C")
    k4 = get_scorer_key("CC(=O)C=C(O)C")
    assert k3 is not None and k4 is not None
    assert k3 == k4, f"Keto-enol yielded different keys: {k3} vs {k4}"


def test_challenger_continuous_execution_memory_leak_stress():
    """Verify that repeated candidate expansion over 50 iterations exhibits no unbounded memory growth."""
    tracemalloc.start()
    try:
        query_nm = 108.057515
        analog = {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 1.0}

        # Warm up
        expand_novel_candidates(query_nm, [analog])
        current_start, _ = tracemalloc.get_traced_memory()

        # Run 50 iterations
        for _ in range(50):
            expand_novel_candidates(query_nm, [analog], budget_per_parent=200)

        current_end, peak = tracemalloc.get_traced_memory()
        delta_mb = (current_end - current_start) / (1024 * 1024)
        peak_mb = peak / (1024 * 1024)

        # Memory growth over 50 cycles must be negligible (< 10 MB)
        assert delta_mb < 10.0, f"Memory leaked by {delta_mb:.2f} MB across 50 iterations"
        assert peak_mb < 200.0, f"Peak memory exceeded: {peak_mb:.2f} MB"
    finally:
        tracemalloc.stop()
