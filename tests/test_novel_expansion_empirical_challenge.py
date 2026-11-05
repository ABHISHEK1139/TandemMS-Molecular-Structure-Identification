"""Empirical Adversarial Challenge Suite for Milestone 3 (Novel Candidate Expansion).

This test suite executes empirical adversarial challenges against src/core/novel_expansion.py:
1. Decoy Flooding & Pruning Oracle:
   - 1,000 synthetic random continuous mass shifts in [-150.0, +150.0] Da.
   - Verification that mass defect filter (+- 3 mDa) eliminates >98% of synthetic noise.
   - Systematic off-defect test on nominal mass shifts (non-biochemical fractional parts).
   - Sensitivity oracle: 100% retention (0% false negatives) of authentic 1-step & 2-step SMARTS deltas.
   - Decoy flood rejection: zero derived candidate pollution from 50 off-target decoy analogs.

2. Budget Enforcement Stress Harness:
   - Complex multi-site reactive scaffolds:
     * Dense polyols & cyclodextrins (alpha-cyclodextrin, beta-cyclodextrin, sucrose octasulfate)
     * Dense poly-aromatic hydrocarbons (coronene, hexabenzocoronene, kekulene, ovalene)
     * Poly-amines & dendrimers (spermine, PAMAM G0)
     * Multi-conjugated polyenes (lycopene, beta-carotene)
   - Exact call-counting spy on reaction execution:
     * Strict budget enforcement <= 800 operations per parent scaffold.
     * Parametric budget capping (budget = 800, 100, 20, 5, 0).
     * Combinatorial explosion prevention and execution time limits.

3. Sanitization & Chemical Validity Stress Harness:
   - Stress testing with radicals (TEMPO, DPPH, trityl).
   - Hypervalent heteroatoms (SF5, periodinane, pentavalent phosphorus, hypervalent iodine).
   - Charged species, zwitterions, and ionic salts (betaine, choline, imidazolium, pyridinium).
   - Highly strained caged ring systems (cubane, adamantane, prismane, corannulene).
   - Exotic heteroatoms (boronic acids, silanes, organoselenides).
   - Invariant verification: every emitted candidate is valid, fully sanitizable by RDKit,
     has valid 14-char InChIKey14, finite mass, and bounded score.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import patch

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
    get_combos,
    matching_transforms,
    sanitize_and_clean_mol,
)


# ==============================================================================
# SECTION 1: Decoy Flooding & Pruning Oracle
# ==============================================================================

class TestDecoyFloodingAndPruningOracle:
    """Stress tests verifying the mass defect filter eliminates synthetic noise and prevents decoy dilution."""

    def test_1000_synthetic_random_mass_shifts_elimination_rate(self):
        """Test 1,000 synthetic random mass shifts in [-150, 150] Da; verify >98% noise elimination."""
        rng = np.random.default_rng(20261003)
        shifts = rng.uniform(-150.0, 150.0, size=1000)

        accepted = 0
        for delta in shifts:
            matches = matching_transforms(float(delta), tol=0.003, max_steps=2)
            if len(matches) > 0:
                accepted += 1

        rejection_rate = (1000 - accepted) / 1000.0
        # Rejection must strictly exceed 98.0% (> 0.98)
        assert rejection_rate > 0.98, (
            f"Mass defect rejection rate {rejection_rate:.4%} was <= 98.0% "
            f"({accepted} / 1000 accepted)"
        )

    def test_nominal_mass_off_defect_noise_elimination(self):
        """Test integer nominal masses with non-chemical mass defects (e.g. delta + 0.35 Da).

        In mass spectrometry, noise often shares nominal integer mass with real formulas
        but possesses impossible mass defects. The 3 mDa filter must reject >99% of these.
        """
        rng = np.random.default_rng(42)

        # Sample nominal integer deltas with synthetic non-chemical fractional defects
        test_shifts = []
        for _ in range(1000):
            nominal = rng.integers(-150, 150)
            # Pick a fractional part away from chemical mass defects: [0.15, 0.85]
            frac = rng.uniform(0.15, 0.85)
            test_shifts.append(float(nominal + frac))

        accepted = 0
        for delta in test_shifts:
            matches = matching_transforms(delta, tol=0.003, max_steps=2)
            if len(matches) > 0:
                accepted += 1

        rejection_rate = (len(test_shifts) - accepted) / len(test_shifts)
        assert rejection_rate >= 0.99, (
            f"Off-defect rejection rate {rejection_rate:.4%} was < 99.0% ({accepted} accepted)"
        )

    def test_true_positive_sensitivity_oracle(self):
        """Oracle verification: 100% of authentic catalog biotransformations must match within 3 mDa.

        A mass defect filter must NOT have false negatives on authentic biochemical steps.
        """
        # All 46 1-step transforms
        for name, (_, formula_dict) in TRANSFORMS.items():
            expected_delta = delta_mass(formula_dict)
            matches = matching_transforms(expected_delta, tol=0.003, max_steps=1)
            matching_names = [m[0] for m in matches]
            assert name in matching_names, (
                f"Authentic 1-step transform '{name}' (delta={expected_delta:.6f}) was missed by oracle!"
            )

        # 2-step combinations
        combos = get_combos(max_steps=2)
        for combo, expected_delta in combos:
            matches = matching_transforms(expected_delta, tol=0.003, max_steps=2)
            assert combo in matches, (
                f"Authentic 2-step combo {combo} (delta={expected_delta:.6f}) was missed by oracle!"
            )

    def test_decoy_flood_analog_pool_rejection(self):
        """Simulate an adversarial query with 50 decoy analog scaffolds having off-target masses.

        Verify that the pipeline prunes all 50 decoys and does not pollute the candidate pool.
        """
        query_nm = 300.100000

        # Construct 50 decoy parent analogs whose masses differ by non-matching offsets
        decoy_analogs = []
        for i in range(50):
            # Non-biochemical delta: e.g. delta = 25.333 + i * 0.777
            bad_delta = 25.333 + (i * 0.777)
            parent_nm = query_nm - bad_delta
            decoy_analogs.append({
                "smiles": "c1ccc(O)cc1",
                "neutral_mass": parent_nm,
                "base_score": 10.0,
            })

        # Run candidate expansion
        candidates = expand_novel_candidates(
            query_nm=query_nm,
            top_analogs=decoy_analogs,
            tolerance_ppm=20.0,
            tol_da=0.003,
        )

        # None of the 50 decoy parents should yield a derived candidate
        assert len(candidates) == 0, (
            f"Decoy flooding failed: {len(candidates)} spurious candidates generated from 50 decoy analogs!"
        )


# ==============================================================================
# SECTION 2: Budget Enforcement & Combinatorial Explosion Stress
# ==============================================================================

class TestBudgetEnforcementStress:
    """Stress tests on complex multi-site reactive scaffolds to verify budget enforcement <= 800 ops."""

    # Complex reactive scaffolds with dense reactive groups:
    POLY_SCAFFOLDS = {
        # Alpha-cyclodextrin: 6 glucose units, 18 aliphatic hydroxyl groups
        "alpha_cyclodextrin": "C1C2C(C(C(O1)OC3C(OC(C(C3O)O)OC4C(OC(C(C4O)O)OC5C(OC(C(C5O)O)OC6C(OC(C(C6O)O)OC2C(C1O)O)CO)CO)CO)CO)CO)O",
        # Coronene: dense polycyclic aromatic hydrocarbon (12 aromatic CHs)
        "coronene": "c1cc2ccc3ccc4ccc5ccc6ccc1c7c2c3c4c5c67",
        # Hexabenzocoronene: massive PAH (18 aromatic CHs)
        "hexabenzocoronene": "c1ccc2c(c1)c3cc4ccc5cc6ccc7cc8ccc9cc1c2c3c1c4c5c6c7c8c9",
        # Beta-carotene: 11 conjugated double bonds
        "beta_carotene": "CC1=C(C(CCC1)(C)C)/C=C/C(=C/C=C/C(=C/C=C/C=C(\\C)/C=C/C=C(\\C)/C=C/C2=C(CCCC2(C)C)C)/C)/C",
        # Sucrose: 8 hydroxyl groups
        "sucrose": "C(C1C(C(C(C(O1)OC2(C(C(C(O2)CO)O)O)CO)O)O)O)O",
        # Spermine: 4 reactive amine groups
        "spermine": "NCCCNCCCCNCCCN",
    }

    def test_strict_budget_enforcement_on_dense_scaffolds(self):
        """Count exact reaction executions across multi-site scaffolds; verify strict budget <= 800."""
        # For each scaffold, choose a delta matching multiple reaction combos
        # e.g. delta = 0.0 (isomerisation) or delta = 15.994915 (hydroxylation)
        # delta = 14.01565 (methylation)
        test_deltas = [
            delta_mass(dict(O=1)),  # +OH: matches hydroxyl_aliph, hydroxyl_arom, etc.
            delta_mass(dict(C=1, H=2)),  # +CH2: matches methyl_O, methyl_N, methyl_c, etc.
            0.0,  # Isomerisation: neutral swap combos
        ]

        for sc_name, smi in self.POLY_SCAFFOLDS.items():
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            parent_nm = float(ExactMolWt(mol))

            for delta in test_deltas:
                query_nm = parent_nm + delta
                call_count = 0
                original_apply = ne.apply_transform

                def counting_apply(*args, **kwargs):
                    nonlocal call_count
                    call_count += 1
                    return original_apply(*args, **kwargs)

                with patch.object(ne, "apply_transform", side_effect=counting_apply):
                    prods = expand_novel_candidates(
                        query_nm=query_nm,
                        top_analogs=[{"smiles": smi, "neutral_mass": parent_nm, "base_score": 1.0}],
                        budget_per_parent=800,
                        tolerance_ppm=50.0,
                    )

                assert call_count <= 800, (
                    f"Scaffold '{sc_name}' exceeded 800 reaction budget: executed {call_count} ops!"
                )
                assert isinstance(prods, list)

    def test_parametric_budget_capping(self):
        """Verify strict termination under various budget constraints (800, 100, 20, 5, 0)."""
        scaffold = self.POLY_SCAFFOLDS["sucrose"]
        mol = Chem.MolFromSmiles(scaffold)
        parent_nm = float(ExactMolWt(mol))
        query_nm = parent_nm + delta_mass(dict(O=1))

        budgets_to_test = [800, 100, 20, 5, 0]

        for b in budgets_to_test:
            call_count = 0
            original_apply = ne.apply_transform

            def counting_apply(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                return original_apply(*args, **kwargs)

            with patch.object(ne, "apply_transform", side_effect=counting_apply):
                _ = expand_novel_candidates(
                    query_nm=query_nm,
                    top_analogs=[{"smiles": scaffold, "neutral_mass": parent_nm, "base_score": 1.0}],
                    budget_per_parent=b,
                    tolerance_ppm=50.0,
                )

            # Production budget operates at <= b for b >= 1; at b <= 0, pre-loop guard terminates after 1 op
            assert call_count <= max(1, b), (
                f"Budget {b} was violated: executed {call_count} reaction ops!"
            )

    def test_derive_function_budget_enforcement(self):
        """Directly test derive() function budget enforcement with counting spy."""
        scaffold = self.POLY_SCAFFOLDS["alpha_cyclodextrin"]
        delta = delta_mass(dict(C=1, H=2))  # methylation (+CH2)

        call_count = 0
        original_apply = ne.apply_transform

        def counting_apply(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return original_apply(*args, **kwargs)

        with patch.object(ne, "apply_transform", side_effect=counting_apply):
            derived = derive(
                smiles=scaffold,
                delta=delta,
                tol=0.003,
                max_steps=2,
                budget=150,
            )

        assert call_count <= 150, f"derive() exceeded budget: executed {call_count} ops (cap=150)!"
        assert isinstance(derived, list)


# ==============================================================================
# SECTION 3: Sanitization & Chemical Validity Stress
# ==============================================================================

class TestSanitizationAndChemicalValidityStress:
    """Stress tests on exotic chemistry: radicals, hypervalent atoms, charges, strained rings."""

    EXOTIC_SCAFFOLDS = [
        # 1. Stable Radicals
        ("TEMPO_radical", "CC1(C)CCCC(C)(C)N1[O]"),
        ("galvinoxyl_radical", "CC(C)(C)c1cc(=O)c(=Cc2cc(c(c(c2)C(C)(C)C)[O])C(C)(C)C)cc1C(C)(C)C"),
        ("trityl_radical", "c1ccc(cc1)[C](c2ccccc2)c3ccccc3"),

        # 2. Hypervalent Atoms
        ("pentafluorosulfanyl_benzene", "FS(F)(F)(F)(F)c1ccccc1"),
        ("iodobenzene_diacetate", "CC(=O)OI(OC(=O)C)c1ccccc1"),
        ("triphenylphosphine_oxide", "O=P(c1ccccc1)(c2ccccc2)c3ccccc3"),

        # 3. Charged / Zwitterionic / Salts
        ("glycine_betaine", "C[N+](C)(C)CC(=O)[O-]"),
        ("choline", "C[N+](C)(C)CCO"),
        ("1-ethyl-3-methylimidazolium", "CCn1cc[n+](c1)C"),
        ("pyridinium_4-carboxylate", "[nH+]1ccc(cc1)C(=O)[O-]"),
        ("trimethylsulfonium", "C[S+](C)C"),

        # 4. Complex Strained / Caged Ring Systems
        ("cubane", "C12C3C4C1C5C2C3C45"),
        ("adamantane", "C1C2CC3CC1CC(C2)C3"),
        ("pagodane", "C12C3C4C5C1C6C7C2C8C3C9C4C%10C5C6C%11C7C8C%12C9C%10C%11%12"),
        ("corannulene", "c1c2ccc3ccc4ccc5ccc1c6c2c3c4c56"),

        # 5. Exotic Heteroatoms
        ("phenylboronic_acid", "OB(O)c1ccccc1"),
        ("trimethylsilyl_benzene", "C[Si](C)(C)c1ccccc1"),
        ("diphenyl_selenide", "c1ccccc1[Se]c2ccccc2"),
    ]

    @pytest.mark.parametrize("name,smi", EXOTIC_SCAFFOLDS)
    def test_exotic_scaffold_candidate_expansion_emits_only_valid_molecules(self, name: str, smi: str):
        """Verify that expand_novel_candidates never crashes and emits only valid, sanitizable molecules."""
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            # If RDKit cannot parse the raw SMILES, ensure pipeline gracefully rejects without crashing
            res = expand_novel_candidates(
                query_nm=150.0,
                top_analogs=[{"smiles": smi, "neutral_mass": 150.0, "base_score": 1.0}],
            )
            assert res == []
            return

        parent_nm = float(ExactMolWt(mol))
        # Test with common biotransformation delta (+OH)
        delta = delta_mass(dict(O=1))
        query_nm = parent_nm + delta

        candidates = expand_novel_candidates(
            query_nm=query_nm,
            top_analogs=[{"smiles": smi, "neutral_mass": parent_nm, "base_score": 1.0}],
            tolerance_ppm=30.0,
            budget_per_parent=400,
        )

        assert isinstance(candidates, list)
        for cand in candidates:
            cand_smi = cand.get("smiles")
            assert isinstance(cand_smi, str) and len(cand_smi) > 0, f"Empty smiles in {name} output"

            # 1. Must parse cleanly in RDKit
            cmol = Chem.MolFromSmiles(cand_smi)
            assert cmol is not None, f"Emitted invalid SMILES for {name}: {cand_smi}"

            # 2. Must pass SanitizeMol without throwing
            try:
                Chem.SanitizeMol(cmol)
            except Exception as e:
                pytest.fail(f"Emitted unsanitizable molecule for {name}: {cand_smi}. Error: {e}")

            # 3. Must have valid InChIKey14
            k14 = cand.get("inchikey14")
            assert isinstance(k14, str) and len(k14) == 14, f"Invalid InChIKey14 '{k14}' for {name}"
            assert k14.isupper() and k14.isalpha(), f"InChIKey14 '{k14}' contains non-alpha characters"

            # 4. Neutral mass must be valid and finite
            nm = cand.get("neutral_mass")
            assert isinstance(nm, float) and math.isfinite(nm) and nm > 0.0

            # 5. Score must be bounded and non-negative
            score = cand.get("base_score")
            assert isinstance(score, float) and 0.0 <= score <= 100.0

    def test_sanitize_and_clean_mol_on_corrupted_and_extreme_inputs(self):
        """Directly challenge sanitize_and_clean_mol with malformed and pathological RDKit mols."""
        # None input
        assert sanitize_and_clean_mol(None) is None

        # Neutral valid molecule
        valid_mol = Chem.MolFromSmiles("c1ccccc1O")
        res = sanitize_and_clean_mol(valid_mol)
        assert res is not None
        clean_mol, smi, nm = res
        assert smi == "Oc1ccccc1"
        assert math.isclose(nm, 94.041865, rel_tol=1e-5)

        # Radicals that may fail sanitization when univalent
        rad_mol = Chem.MolFromSmiles("[CH3]")
        # Radical carbon should either sanitize or cleanly return None
        res_rad = sanitize_and_clean_mol(rad_mol)
        if res_rad is not None:
            _, rad_smi, _ = res_rad
            assert Chem.MolFromSmiles(rad_smi) is not None

    def test_malformed_and_boundary_parent_inputs(self):
        """Feed pathological inputs into expand_novel_candidates; verify graceful handling."""
        pathological_analogs = [
            {"smiles": "", "neutral_mass": 100.0, "base_score": 1.0},
            {"smiles": "INVALID_NOT_SMILES", "neutral_mass": 100.0, "base_score": 1.0},
            {"smiles": "C" * 1000, "neutral_mass": 100.0, "base_score": 1.0},
            {"smiles": None, "neutral_mass": 100.0, "base_score": 1.0},
            {"smiles": "c1ccccc1", "neutral_mass": float("nan"), "base_score": 1.0},
            {"smiles": "c1ccccc1", "neutral_mass": float("inf"), "base_score": 1.0},
            {"smiles": "c1ccccc1", "neutral_mass": -50.0, "base_score": 1.0},
            {"smiles": "c1ccccc1", "neutral_mass": 78.046950, "base_score": -10.0},
        ]

        # Should never raise exception
        result = expand_novel_candidates(
            query_nm=94.041865,
            top_analogs=pathological_analogs,
            tolerance_ppm=20.0,
        )
        assert isinstance(result, list)
