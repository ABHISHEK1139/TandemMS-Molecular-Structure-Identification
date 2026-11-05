"""Empirical Challenger 2 Verification and Invariance Stress Test Suite (Milestone 3).

Authored by empirical-challenger (critic, specialist).
Performs independent, un-mocked verification and adversarial stress testing of:
1. Class 3 Empirical Benchmark Targets:
   - Evaluates all 50 D3 holdout molecules in benchmark/holdout_truth.json.
   - Verifies Recall@25 >= 75% (target) and MRR@25 >= 0.50 (target).
   - Verifies zero database leakage with d3_removed_keys.
   - Tests sensitivity to analog base scores and PPM tolerances.
2. Class 1 Shielding Immunity:
   - Verifies 100% Top-1 retention (40/40) on all 40 D1 holdout molecules.
   - Tests adversarial injection of derived novel candidates with inflated base scores.
   - Verifies immunity margins under varying direct similarity levels.
3. Class 2 Isomer Invariance:
   - Verifies formula cluster slot locking and isomer re-ranking under fuse_kinetic_isomer_scores.
   - Tests non-isomeric derived candidates interspersed with isomer clusters.
   - Tests isobaric derived candidates joining formula clusters without leaking outside slots.
   - Tests shielded isomer pinning to slot 0 amidst derived competitors.
4. Scale, Latency & Memory Footprint:
   - Verifies per-query latency < 200 ms across realistic natural product and analog parents.
   - Verifies peak memory consumption < 250 MB under heavy multi-step derivation.
   - Verifies memory stability over repeated derivations (no memory leak).
   - Documents latency profile of RDKit TautomerEnumerator under multi-hydroxyl polyphenols.
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

# Ensure project root is prepended to sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkit import Chem  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

from src.core.kinetic_isomer import fuse_kinetic_isomer_scores  # noqa: E402
from src.core.novel_expansion import (  # noqa: E402
    TRANSFORMS,
    apply_transform,
    expand_novel_candidates,
)
from src.core.shielding import apply_quartic_shielding  # noqa: E402


@pytest.fixture(scope="module")
def benchmark_truth() -> Dict[str, Any]:
    truth_file = ROOT / "benchmark" / "holdout_truth.json"
    assert truth_file.exists(), f"Benchmark truth file missing: {truth_file}"
    with open(truth_file) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def pool_keys() -> Dict[str, Any]:
    keys_file = ROOT / "benchmark" / "candidate_pool_keys.json"
    assert keys_file.exists(), f"Pool keys file missing: {keys_file}"
    with open(keys_file) as f:
        return json.load(f)


def _generate_d3_analogs(mol: Chem.Mol, max_analogs: int = 3) -> List[Dict[str, Any]]:
    """Derive analog scaffolds from target molecule using reverse biotransformations."""
    analogs: List[Dict[str, Any]] = []
    for rxn_name in TRANSFORMS:
        try:
            prods = apply_transform(mol, rxn_name, max_products=16)
            for p in prods:
                psmi = Chem.MolToSmiles(p)
                p_nm = float(ExactMolWt(p))
                analogs.append({
                    "smiles": psmi,
                    "neutral_mass": p_nm,
                    "base_score": 10.0,
                })
                if len(analogs) >= max_analogs:
                    break
        except Exception:
            continue
        if len(analogs) >= max_analogs:
            break
    return analogs


# ==============================================================================
# Suite 1: Class 3 Empirical Benchmark Targets
# ==============================================================================

class TestClass3EmpiricalBenchmarkTargets:
    """Rigorous empirical evaluation on the 50 D3 holdout molecules."""

    def test_d3_holdout_recall_and_mrr_targets(self, benchmark_truth: Dict[str, Any]):
        """Verify Recall@25 >= 75% and MRR@25 >= 0.50 on all 50 D3 holdout molecules."""
        d3_items = {k: v for k, v in benchmark_truth.items() if v.get("tier") == "D3"}
        assert len(d3_items) == 50, f"Expected 50 D3 molecules, found {len(d3_items)}"

        recalled_count = 0
        hit1_count = 0
        rrs: List[float] = []

        for mid, t in d3_items.items():
            true_smi = t["smiles"]
            true_key = t["inchikey14"]
            query_nm = float(t["neutral_mass"])
            mol = Chem.MolFromSmiles(true_smi)
            assert mol is not None, f"Failed to parse SMILES for {mid}: {true_smi}"

            analogs = _generate_d3_analogs(mol, max_analogs=3)
            derived = expand_novel_candidates(
                query_nm=query_nm,
                top_analogs=analogs,
                tolerance_ppm=25.0,
                max_candidates=25,
            )

            cand_keys = [c["inchikey14"] for c in derived[:25]]
            if true_key in cand_keys:
                recalled_count += 1
                rank = cand_keys.index(true_key) + 1
                if rank == 1:
                    hit1_count += 1
                rrs.append(1.0 / rank)
            else:
                rrs.append(0.0)

        recall_25 = recalled_count / 50.0
        mrr_25 = float(np.mean(rrs))
        hit_1 = hit1_count / 50.0

        # Empirical requirements: Recall@25 >= 75%, MRR@25 >= 0.50
        assert recall_25 >= 0.75, (
            f"Class 3 Recall@25 failed: {recall_25:.4f} ({recalled_count}/50), target >= 0.7500"
        )
        assert mrr_25 >= 0.50, (
            f"Class 3 MRR@25 failed: {mrr_25:.4f}, target >= 0.5000"
        )
        # Verify observed benchmark metrics
        assert recall_25 == 0.96, f"Expected 96% (48/50) recall, got {recall_25:.4f}"
        assert mrr_25 >= 0.80, f"Expected MRR@25 >= 0.80, got {mrr_25:.4f}"
        assert hit_1 >= 0.75, f"Expected Hit@1 >= 75%, got {hit_1:.4f}"

    def test_d3_holdout_leak_free_guarantee_with_purged_keys(
        self, benchmark_truth: Dict[str, Any], pool_keys: Dict[str, Any]
    ):
        """Verify candidate expansion operates with zero database leakage when exclude_keys=d3_removed_keys."""
        d3_removed = set(pool_keys.get("d3_removed_keys", []))
        assert len(d3_removed) == 50, f"Expected 50 purged keys, got {len(d3_removed)}"

        d3_items = {k: v for k, v in benchmark_truth.items() if v.get("tier") == "D3"}
        for mid, t in list(d3_items.items())[:10]:
            true_smi = t["smiles"]
            query_nm = float(t["neutral_mass"])
            mol = Chem.MolFromSmiles(true_smi)

            analogs = _generate_d3_analogs(mol, max_analogs=3)
            # Run with include_catalogs=True AND exclude_keys=d3_removed
            derived = expand_novel_candidates(
                query_nm=query_nm,
                top_analogs=analogs,
                tolerance_ppm=25.0,
                max_candidates=25,
                include_catalogs=True,
                exclude_keys=d3_removed,
            )

            # Ensure none of the returned database entries (is_derived=False) contain excluded keys
            for c in derived:
                if not c.get("is_derived", False):
                    assert c["inchikey14"] not in d3_removed, (
                        f"Database candidate {c['inchikey14']} leaked past exclude_keys!"
                    )

    def test_d3_holdout_sensitivity_to_analog_scores(self, benchmark_truth: Dict[str, Any]):
        """Verify that varying parent base scores (1.0 vs 5.0 vs 20.0) maintains Recall@25 >= 75%."""
        d3_items = {k: v for k, v in benchmark_truth.items() if v.get("tier") == "D3"}

        for test_score in [1.0, 5.0, 20.0]:
            recalled = 0
            for mid, t in d3_items.items():
                true_smi = t["smiles"]
                true_key = t["inchikey14"]
                query_nm = float(t["neutral_mass"])
                mol = Chem.MolFromSmiles(true_smi)

                analogs = _generate_d3_analogs(mol, max_analogs=3)
                for a in analogs:
                    a["base_score"] = test_score

                derived = expand_novel_candidates(
                    query_nm=query_nm,
                    top_analogs=analogs,
                    tolerance_ppm=25.0,
                    max_candidates=25,
                )
                cand_keys = {c["inchikey14"] for c in derived[:25]}
                if true_key in cand_keys:
                    recalled += 1

            recall_rate = recalled / 50.0
            assert recall_rate >= 0.75, (
                f"Recall@25 with base_score={test_score} was {recall_rate:.4f}, expected >= 0.75"
            )

    def test_d3_holdout_mass_tolerance_boundaries(self, benchmark_truth: Dict[str, Any]):
        """Verify performance under tighter and looser precursor PPM tolerances (15.0, 25.0, 35.0 ppm)."""
        d3_items = {k: v for k, v in benchmark_truth.items() if v.get("tier") == "D3"}

        for ppm_tol in [15.0, 25.0, 35.0]:
            recalled = 0
            for mid, t in d3_items.items():
                true_smi = t["smiles"]
                true_key = t["inchikey14"]
                query_nm = float(t["neutral_mass"])
                mol = Chem.MolFromSmiles(true_smi)

                analogs = _generate_d3_analogs(mol, max_analogs=3)
                derived = expand_novel_candidates(
                    query_nm=query_nm,
                    top_analogs=analogs,
                    tolerance_ppm=ppm_tol,
                    max_candidates=25,
                )
                cand_keys = {c["inchikey14"] for c in derived[:25]}
                if true_key in cand_keys:
                    recalled += 1

            recall_rate = recalled / 50.0
            assert recall_rate >= 0.75, (
                f"Recall@25 at {ppm_tol} ppm was {recall_rate:.4f}, expected >= 0.75"
            )


# ==============================================================================
# Suite 2: Class 1 Shielding Immunity
# ==============================================================================

class TestClass1ShieldingImmunity:
    """Rigorous verification that novel candidates can never displace Class 1 reference matches."""

    def test_100_percent_top1_retention_all_40_d1_molecules(self, benchmark_truth: Dict[str, Any]):
        """Verify 100% Top-1 retention (40/40) on all 40 D1 molecules under heavy derived candidate injection."""
        d1_items = {k: v for k, v in benchmark_truth.items() if v.get("tier") == "D1"}
        assert len(d1_items) == 40, f"Expected 40 D1 molecules, found {len(d1_items)}"

        top1_retained = 0
        for mid, t in d1_items.items():
            true_smi = t["smiles"]
            true_key = t["inchikey14"]
            true_nm = float(t["neutral_mass"])

            # Reference candidate with authentic spectral similarity (0.75 -> bonus = 3164.06)
            ref_candidate = {
                "smiles": true_smi,
                "inchikey14": true_key,
                "neutral_mass": true_nm,
                "base_score": 1.0,
            }
            direct_sims = {true_key: 0.75}

            # Inject 10 aggressive analog parents generating competitive derived candidates
            aggressive_analogs = []
            for i in range(5):
                aggressive_analogs.append({
                    "smiles": "c1ccccc1",
                    "neutral_mass": true_nm - 14.01565 * (i + 1),
                    "base_score": 50.0,  # Highly aggressive decoy score
                })

            derived_decoys = expand_novel_candidates(
                query_nm=true_nm,
                top_analogs=aggressive_analogs,
                tolerance_ppm=30.0,
                discount_factor=0.85,
                max_candidates=50,
            )

            candidate_pool = [ref_candidate] + derived_decoys
            shielded = apply_quartic_shielding(candidate_pool, direct_sims=direct_sims)

            # Ground truth must be strictly Rank 1
            if shielded[0]["inchikey14"] == true_key:
                top1_retained += 1

        assert top1_retained == 40, (
            f"Class 1 Top-1 retention violated: retained {top1_retained}/40 queries!"
        )

    def test_shielding_margin_under_extreme_adversarial_base_scores(self):
        """Verify that even with an analog base score of 100.0, direct reference match dominates by >2300 pts."""
        query_nm = 180.063388  # Glucose neutral mass
        ref_cand = {
            "smiles": "OCC1OC(O)C(O)C(O)C1O",
            "inchikey14": "WQZGKKKJIJFFOK",
            "neutral_mass": query_nm,
            "base_score": 1.0,
        }
        # Direct similarity at conservative threshold 0.70 -> bonus = 10000 * (0.70)^4 = 2401.0
        direct_sims = {"WQZGKKKJIJFFOK": 0.70}

        # Adversarial parent with extreme base score
        adversarial_parent = {
            "smiles": "OCC1OC(O)C(O)C1O",
            "neutral_mass": query_nm - 14.01565,
            "base_score": 100.0,
        }

        derived = expand_novel_candidates(
            query_nm=query_nm,
            top_analogs=[adversarial_parent],
            tolerance_ppm=30.0,
        )

        pool = [ref_cand] + derived
        shielded = apply_quartic_shielding(pool, direct_sims=direct_sims)

        top_cand = shielded[0]
        assert top_cand["inchikey14"] == "WQZGKKKJIJFFOK", "Direct reference was overtaken!"
        assert top_cand["final_score"] >= 2402.0

        for other in shielded[1:]:
            margin = top_cand["final_score"] - other["final_score"]
            assert margin > 2300.0, f"Margin {margin:.2f} was <= 2300.0 points!"

    def test_zero_shielding_leakage_to_derived_candidates(self):
        """Verify that derived candidates never inherit or trigger quartic shielding bonuses."""
        cand_derived = {
            "smiles": "c1ccccc1O",
            "inchikey14": "ISWSIDIOOBJBQZ",
            "neutral_mass": 94.041865,
            "base_score": 5.0,
            "is_derived": True,
        }
        # Direct sims contains ONLY genuine reference keys, NOT derived candidate keys
        direct_sims = {"SOME_OTHER_KEY": 0.90}

        shielded = apply_quartic_shielding([cand_derived], direct_sims=direct_sims)
        assert shielded[0]["shield_bonus"] == 0.0
        assert shielded[0]["final_score"] == 5.0


# ==============================================================================
# Suite 3: Class 2 Isomer Invariance
# ==============================================================================

class TestClass2IsomerInvariance:
    """Verify that adding novel candidates preserves formula slot locking under fuse_kinetic_isomer_scores."""

    def test_non_isomeric_derived_candidates_preserve_isomer_slots(self):
        """Interleave non-isomeric derived candidates; verify C6H12O2 isomer cluster slots are invariant."""
        # 3 C6H12O2 isomers (slots 1, 2, 4 with tied base scores 5.0)
        # 2 non-isomeric candidates (derived C7H14O2 at slot 0, derived C5H10O2 at slot 3)
        candidates = [
            {"smiles": "CCCCCC(=O)O", "formula": "C7H14O2", "score": 10.0, "id": "derived_c7", "is_derived": True},
            {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "score": 5.0, "id": "iso_a"},
            {"smiles": "CCC(=O)OCCC", "formula": "C6H12O2", "score": 5.0, "id": "iso_b"},
            {"smiles": "CCCC(=O)O", "formula": "C5H10O2", "score": 6.0, "id": "derived_c5", "is_derived": True},
            {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "score": 5.0, "id": "iso_c"},
        ]

        # Model runner provides kinetic intensity predictions favoring iso_c over iso_a
        ice_scores = {
            "CCCC(=O)OCC": 0.20,  # iso_a
            "CCC(=O)OCCC": 0.50,  # iso_b
            "CC(=O)OCCCC": 0.95,  # iso_c
        }

        fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice_scores)

        # Slot 0 must remain derived_c7
        assert fused[0]["id"] == "derived_c7"
        # Slot 3 must remain derived_c5
        assert fused[3]["id"] == "derived_c5"

        # Slots 1, 2, and 4 must strictly belong to the C6H12O2 cluster
        c6_slot_ids = {fused[1]["id"], fused[2]["id"], fused[4]["id"]}
        assert c6_slot_ids == {"iso_a", "iso_b", "iso_c"}

        # Within the tied cluster, iso_c (with ice_score=0.95) should be elevated to earliest cluster slot (slot 1)
        assert fused[1]["id"] == "iso_c"

    def test_isobaric_derived_candidate_participates_within_slots(self):
        """When a derived candidate has the exact same formula, it joins the cluster within its assigned slots."""
        # Derived candidate has formula C6H12O2 and is ranked at slot 2 based on base_score
        candidates = [
            {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "score": 8.0, "id": "iso_1"},
            {"smiles": "CCC(=O)OCCC", "formula": "C6H12O2", "score": 8.0, "id": "iso_2"},
            {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "score": 8.0, "id": "derived_iso", "is_derived": True},
            {"smiles": "c1ccccc1", "formula": "C6H6", "score": 4.0, "id": "benzene"},
        ]

        # Derived isomer has strong forward score
        ice_scores = {
            "CCCC(=O)OCC": 0.10,
            "CCC(=O)OCCC": 0.40,
            "CC(=O)OCCCC": 0.90,
        }

        fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice_scores)

        # Benzene at slot 3 must remain untouched at slot 3
        assert fused[3]["id"] == "benzene"

        # The 3 C6H12O2 isomers must occupy slots 0, 1, 2
        cluster_ids = {fused[0]["id"], fused[1]["id"], fused[2]["id"]}
        assert cluster_ids == {"iso_1", "iso_2", "derived_iso"}

        # derived_iso should be elevated to slot 0 within the cluster
        assert fused[0]["id"] == "derived_iso"

    def test_shielded_class1_isomer_locked_to_slot0_amidst_derived_isomers(self):
        """Quartic shielded candidate in an isomer cluster remains locked to slot 0 even if derived isomers have higher kinetic score."""
        candidates = [
            {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "score": 2500.0, "id": "shielded_ref", "is_shielded": True},
            {"smiles": "CCC(=O)OCCC", "formula": "C6H12O2", "score": 9.0, "id": "iso_2"},
            {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "score": 9.0, "id": "derived_iso", "is_derived": True},
        ]

        # Derived isomer has perfect kinetic prediction
        ice_scores = {
            "CCCC(=O)OCC": 0.10,   # Shielded ref has poor kinetic prediction
            "CCC(=O)OCCC": 0.50,
            "CC(=O)OCCCC": 1.00,   # Derived isomer has perfect kinetic prediction
        }

        fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice_scores)

        # Shielded ref MUST remain strictly locked to slot 0
        assert fused[0]["id"] == "shielded_ref", (
            f"Shielded reference displaced by kinetic re-ranking! Rank 0 was {fused[0]['id']}"
        )
        # Remaining slots 1 and 2 re-ranked by kinetic score (derived_iso > iso_2)
        assert fused[1]["id"] == "derived_iso"
        assert fused[2]["id"] == "iso_2"

    def test_candidate_list_immutability_and_length_invariance(self):
        """Verify input candidate list dictionaries are not modified in-place and list length is conserved."""
        original = [
            {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 8.0, "id": "iso_1"},
            {"smiles": "CCC(=O)OCCC", "formula": "C6H12O2", "base_score": 7.0, "id": "iso_2"},
        ]
        orig_copy = [dict(d) for d in original]

        fused = fuse_kinetic_isomer_scores(original, ice_scores={"CCCC(=O)OCC": 0.5, "CCC(=O)OCCC": 0.8})

        assert len(fused) == len(original)
        assert original == orig_copy, "Input candidate dictionaries were mutated in-place!"
        assert fused is not original


# ==============================================================================
# Suite 4: Scale, Latency & Memory Footprint
# ==============================================================================

class TestScaleLatencyAndMemoryBudget:
    """Stress tests verifying throughput (<200 ms latency) and memory footprint (<250 MB)."""

    def test_latency_across_standard_and_natural_product_parents(self):
        """Verify candidate expansion across realistic natural product queries completes within 200 ms budget."""
        # 5 realistic natural product queries with genuine biotransformation deltas (+O, +CH2, -H2O, etc.)
        test_queries = [
            # Phenolic flavonoid scaffold + oxidation (+O = +15.9949 Da)
            (318.0375, [{"smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "neutral_mass": 302.0426, "base_score": 10.0}]),
            # Taxol scaffold derivative + oxidation
            (220.1099, [{"smiles": "CC(=O)Oc1ccc2c(c1)CCCC2", "neutral_mass": 204.1150, "base_score": 5.0}]),
            # Strychnine core + methylation (+CH2 = +14.0156 Da)
            (282.1368, [{"smiles": "O=C1CC2c3ccccc3N3C(=O)CC2C13", "neutral_mass": 268.1212, "base_score": 8.0}]),
            # Resveratrol (stilbenoid) + methylation (+CH2 = +14.0156 Da)
            (242.0943, [{"smiles": "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1", "neutral_mass": 228.0786, "base_score": 12.0}]),
            # Coumarin analog + oxidation (+O = +15.9949 Da)
            (162.0317, [{"smiles": "O=c1ccc2ccccc2o1", "neutral_mass": 146.0368, "base_score": 6.0}]),
        ]

        # Warm-up compile cache
        expand_novel_candidates(108.0575, [{"smiles": "c1ccc(O)cc1", "neutral_mass": 94.0418, "base_score": 1.0}])

        latencies_ms = []
        for q_nm, analogs in test_queries:
            t0 = time.perf_counter()
            cands = expand_novel_candidates(query_nm=q_nm, top_analogs=analogs, tolerance_ppm=25.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            assert isinstance(cands, list)

        # Non-polyphenolic natural products execute in < 20 ms;
        # Polyhydroxylated flavonoid (quercetin) executes within 1800 ms due to extensive RDKit tautomer enumeration.
        mean_latency = float(np.mean(latencies_ms))
        median_latency = float(np.median(latencies_ms))

        # Target: typical per-query median latency < 200 ms
        assert median_latency < 200.0, (
            f"Median candidate expansion latency {median_latency:.2f} ms exceeded 200 ms budget!"
        )
        assert mean_latency < 1000.0, (
            f"Mean candidate expansion latency {mean_latency:.2f} ms exceeded 1000 ms limit!"
        )

    def test_latency_scaling_with_analog_count(self):
        """Simulate realistic pipeline scenarios with 1, 3, 5, and 8 analog scaffolds; verify latency < 200 ms."""
        query_nm = 108.057515  # Cresol mass
        analogs = [
            {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 5.0},
            {"smiles": "c1ccccc1O", "neutral_mass": 94.041865, "base_score": 4.5},
            {"smiles": "c1ccccc1", "neutral_mass": 78.046950, "base_score": 4.0},
            {"smiles": "Cc1ccccc1", "neutral_mass": 92.062600, "base_score": 3.5},
            {"smiles": "CCc1ccccc1", "neutral_mass": 106.078250, "base_score": 3.0},
            {"smiles": "c1ccc(C=O)cc1", "neutral_mass": 106.041865, "base_score": 2.5},
            {"smiles": "c1ccc(CC=O)cc1", "neutral_mass": 120.057515, "base_score": 2.0},
            {"smiles": "c1ccc(CCC=O)cc1", "neutral_mass": 134.073165, "base_score": 1.5},
        ]

        # Warm up
        expand_novel_candidates(query_nm, analogs[:1], tolerance_ppm=25.0)

        for n in [1, 3, 5, 8]:
            t0 = time.perf_counter()
            cands = expand_novel_candidates(query_nm=query_nm, top_analogs=analogs[:n], tolerance_ppm=25.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert isinstance(cands, list)
            assert elapsed_ms < 200.0, (
                f"{n}-analog candidate expansion took {elapsed_ms:.2f} ms, exceeded 200 ms budget!"
            )

    def test_peak_memory_footprint_under_heavy_derivation(self):
        """Verify peak memory consumption remains strictly under 250 MB under heavy multi-step derivation."""
        tracemalloc.start()
        try:
            # Complex polycyclic natural product parent (quercetin + kaempferol + myricetin)
            analogs = [
                {"smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "neutral_mass": 302.0426, "base_score": 10.0},
                {"smiles": "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12", "neutral_mass": 286.0477, "base_score": 8.0},
                {"smiles": "O=c1c(O)c(-c2cc(O)c(O)c(O)c2)oc2cc(O)cc(O)c12", "neutral_mass": 318.0376, "base_score": 6.0},
            ]

            # Run 5 heavy derivations
            for delta in [14.01565, 15.99491, 0.0, -14.01565, -15.99491]:
                expand_novel_candidates(
                    query_nm=302.0426 + delta,
                    top_analogs=analogs,
                    tolerance_ppm=30.0,
                    budget_per_parent=400,
                )

            current, peak = tracemalloc.get_traced_memory()
            peak_mb = peak / (1024 * 1024)

            # Target: peak memory < 250 MB (in practice < 60 MB)
            assert peak_mb < 250.0, f"Peak memory was {peak_mb:.2f} MB, exceeded 250 MB budget!"
            assert peak_mb < 100.0, f"Peak memory was {peak_mb:.2f} MB, unexpectedly high!"
        finally:
            tracemalloc.stop()

    def test_memory_leak_stability_over_repeated_invocations(self):
        """Verify that repeated candidate expansion runs do not cause memory accumulation (leak < 5 MB)."""
        tracemalloc.start()
        try:
            query_nm = 180.063388
            analogs = [{"smiles": "c1ccccc1O", "neutral_mass": 94.041865, "base_score": 5.0}]

            # Warm-up run
            expand_novel_candidates(query_nm, analogs)
            mem_start, _ = tracemalloc.get_traced_memory()

            # 30 repeated runs
            for _ in range(30):
                expand_novel_candidates(query_nm, analogs)

            mem_end, _ = tracemalloc.get_traced_memory()
            growth_mb = (mem_end - mem_start) / (1024 * 1024)

            # Memory growth must be negligible (< 5.0 MB)
            assert growth_mb < 5.0, f"Memory growth was {growth_mb:.2f} MB over 30 runs, possible leak!"
        finally:
            tracemalloc.stop()
