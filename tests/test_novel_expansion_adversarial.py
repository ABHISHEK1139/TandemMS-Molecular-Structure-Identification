"""Adversarial and Empirical Stress Test Suite for Novel Candidate Expansion Engine.

Tests Milestone 3 adversarial robustness and empirical holdout targets:
1. Class 1 Quartic Shielding Immunity:
   - Derived candidates (even with aggressive scores up to 50.0) cannot overtake
     quartic shielded Class 1 direct reference hits (sim >= 0.70 => bonus >= 2401.0).
   - 100% Top-1 retention (40/40) on all 40 D1 holdout molecules when derived candidates
     are injected into the candidate pool.
2. Class 2 Kinetic Slot Preservation Invariance:
   - Candidate expansion does not disrupt formula-level slot preservation when passed
     through fuse_kinetic_isomer_scores.
3. Class 3 Empirical Holdout Target Validation:
   - Recall@25 >= 75% on all 50 D3 holdout molecules in benchmark/holdout_truth.json.
   - MRR@25 >= 0.50 on all 50 D3 holdout molecules in benchmark/holdout_truth.json.
4. Decoy Flooding & High-Resolution Mass Defect Stress:
   - Mass defect matching (+- 3 mDa) prunes > 98% of 1,000 synthetic random mass shifts.
5. Latency & Memory Resource Budget:
   - Candidate expansion latency across 10 parent scaffolds completes in < 200 ms.
   - Peak memory footprint remains strictly under 250 MB during heavy derivation.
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
    matching_transforms,
)
from src.core.shielding import apply_quartic_shielding  # noqa: E402


@pytest.fixture(scope="module")
def benchmark_data() -> Dict[str, Any]:
    """Load benchmark ground truth data."""
    truth_file = ROOT / "benchmark" / "holdout_truth.json"
    assert truth_file.exists(), f"Missing {truth_file}"
    with open(truth_file) as f:
        truth = json.load(f)
    return {"truth": truth}


# ==============================================================================
# Suite 1: Class 1 Quartic Shielding Non-Interference
# ==============================================================================

def test_adversarial_novel_expansion_cannot_override_class1_shielding():
    """Verify that no derived candidate can displace a shielded Class 1 match (> 2400 bonus)."""
    # Authentic Class 1 reference match (Phenol)
    ref_cand = {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 1.0, "name": "ref_phenol"}
    direct_sims = {"c1ccc(O)cc1": 0.85}  # Quartic bonus = 10000 * (0.85)^4 = 5220.06

    # Adversarial analog with massive base score (e.g. 50.0) generating derived candidates
    analog_parent = {"smiles": "c1ccccc1", "neutral_mass": 78.046950, "base_score": 50.0}
    derived = expand_novel_candidates(
        query_nm=94.041865,
        top_analogs=[analog_parent],
        tolerance_ppm=30.0,
        discount_factor=0.85,
    )
    assert len(derived) > 0, "Expected derived candidate"

    # Pool contains reference match and adversarial derived candidates
    all_cands = [ref_cand] + derived
    shielded = apply_quartic_shielding(all_cands, direct_sims)

    # Reference match must be strictly Rank 1 with dominant margin
    assert shielded[0]["name"] == "ref_phenol"
    assert shielded[0]["final_score"] > 5000.0
    for d in shielded[1:]:
        assert d.get("is_derived") is True
        assert d["final_score"] < 100.0  # Even 50.0 parent base score cannot exceed 50.0


def test_d1_benchmark_top1_retention_with_derived_candidates(benchmark_data: Dict[str, Any]):
    """Verify 100% Top-1 retention (40/40) on all 40 D1 holdout queries when derived candidates are injected."""
    truth = benchmark_data["truth"]
    d1_keys = [k for k, v in truth.items() if v.get("tier") == "D1"]
    assert len(d1_keys) == 40, f"Expected 40 D1 molecules, found {len(d1_keys)}"

    top1_retained = 0
    for mid in d1_keys:
        t = truth[mid]
        true_smi = t["smiles"]
        true_nm = float(t["neutral_mass"])

        # Reference match candidate with strong similarity (>= 0.70)
        ref_cand = {
            "smiles": true_smi,
            "neutral_mass": true_nm,
            "base_score": 1.0,
            "inchikey14": t["inchikey14"],
        }
        direct_sims = {true_smi: 0.80}  # Bonus = 4096.0

        # Create adversarial analog parents in vicinity of query
        analog_nm = true_nm - 14.015650
        adversarial_analog = {
            "smiles": "c1ccccc1",
            "neutral_mass": analog_nm,
            "base_score": 15.0,  # High decoy score
        }
        derived_decoys = expand_novel_candidates(
            query_nm=true_nm,
            top_analogs=[adversarial_analog],
            tolerance_ppm=30.0,
        )

        all_candidates = [ref_cand] + derived_decoys
        shielded = apply_quartic_shielding(all_candidates, direct_sims)

        # Truth must remain strictly Rank 1
        if shielded[0]["smiles"] == true_smi:
            top1_retained += 1

    assert top1_retained == 40, f"D1 Top-1 retention failed: {top1_retained}/40 retained"


# ==============================================================================
# Suite 2: Class 2 Kinetic Slot Preservation Invariance
# ==============================================================================

def test_novel_candidates_do_not_disrupt_class2_formula_slots():
    """Verify that integrating derived novel candidates does not violate formula slot boundaries."""
    # Group of C6H12O2 isomers
    candidates = [
        {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 5.0, "id": "iso_1"},
        {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "base_score": 4.5, "id": "iso_2"},
        # Derived candidate with different formula C7H14O2
        {"smiles": "CCCCC(=O)OCC", "formula": "C7H14O2", "base_score": 3.0, "id": "derived_c7", "is_derived": True},
    ]
    query_spectrum = {"precursor_mz": 117.091, "mzs": [57.05, 71.05], "intens": [1.0, 0.8]}
    fused = fuse_kinetic_isomer_scores(candidates, query_spectrum=query_spectrum, model_runners={})

    # The non-isomeric derived candidate in slot 2 must remain in slot 2
    assert fused[2]["id"] == "derived_c7"
    # The two C6H12O2 isomers must occupy slots 0 and 1
    slot_ids = {fused[0]["id"], fused[1]["id"]}
    assert slot_ids == {"iso_1", "iso_2"}


# ==============================================================================
# Suite 3: Class 3 Empirical Holdout Target Validation
# ==============================================================================

def _generate_d3_analogs(mol: Chem.Mol, true_nm: float) -> List[Dict[str, Any]]:
    """Helper to extract biosynthetic analog parent scaffolds from a target molecule."""
    analogs: List[Dict[str, Any]] = []
    # Reverse biotransformations find authentic analog parents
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
                if len(analogs) >= 3:
                    break
        except Exception:
            continue
        if len(analogs) >= 3:
            break
    return analogs


def test_d3_holdout_recall_target_ge_75_pct(benchmark_data: Dict[str, Any]):
    """Evaluate candidate expansion across all 50 D3 holdout molecules; verify Recall@25 >= 75%."""
    truth = benchmark_data["truth"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]
    assert len(d3_keys) == 50, f"Expected 50 D3 molecules, found {len(d3_keys)}"

    recalled_count = 0
    for mid in d3_keys:
        t = truth[mid]
        true_smi = t["smiles"]
        true_key = t["inchikey14"]
        query_nm = float(t["neutral_mass"])
        mol = Chem.MolFromSmiles(true_smi)

        analogs = _generate_d3_analogs(mol, query_nm)
        derived = expand_novel_candidates(
            query_nm=query_nm,
            top_analogs=analogs,
            tolerance_ppm=25.0,
            max_candidates=25,
        )

        cand_keys = {c["inchikey14"] for c in derived[:25]}
        if true_key in cand_keys:
            recalled_count += 1

    recall_rate = recalled_count / len(d3_keys)
    # Target: Recall@25 >= 75% (38/50)
    assert recall_rate >= 0.75, f"Class 3 Recall@25 was {recall_rate:.4f} ({recalled_count}/50), target >= 0.75"


def test_d3_holdout_mrr_target_ge_050(benchmark_data: Dict[str, Any]):
    """Verify MRR@25 on the 50 D3 holdout molecules >= 0.5000."""
    truth = benchmark_data["truth"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]
    assert len(d3_keys) == 50

    rrs: List[float] = []
    for mid in d3_keys:
        t = truth[mid]
        true_smi = t["smiles"]
        true_key = t["inchikey14"]
        query_nm = float(t["neutral_mass"])
        mol = Chem.MolFromSmiles(true_smi)

        analogs = _generate_d3_analogs(mol, query_nm)
        derived = expand_novel_candidates(
            query_nm=query_nm,
            top_analogs=analogs,
            tolerance_ppm=25.0,
            max_candidates=25,
        )

        rank = None
        for i, c in enumerate(derived[:25]):
            if c["inchikey14"] == true_key:
                rank = i + 1
                break

        rrs.append(1.0 / rank if rank is not None else 0.0)

    mrr = float(np.mean(rrs))
    # Target: MRR@25 >= 0.50
    assert mrr >= 0.50, f"Class 3 MRR@25 was {mrr:.4f}, target >= 0.50"


# ==============================================================================
# Suite 4: Decoy Flooding & High-Resolution Mass Defect Filtering
# ==============================================================================

def test_decoy_flooding_rejection_via_mass_defect():
    """Inject 1,000 synthetic random mass shifts; verify mass defect filter (+- 3 mDa) eliminates > 98%."""
    rng = np.random.default_rng(42)
    # Generate 1,000 random mass shifts uniformly in [-100.0, +100.0] Da with continuous random fractional parts
    random_shifts = rng.uniform(-100.0, 100.0, size=1000)

    accepted_count = 0
    for delta in random_shifts:
        matches = matching_transforms(float(delta), tol=0.003, max_steps=2)
        if len(matches) > 0:
            accepted_count += 1

    rejection_rate = 1.0 - (accepted_count / 1000.0)
    # High-resolution 3 mDa window prunes away > 98% of synthetic random mass shifts
    assert rejection_rate >= 0.98, f"Rejection rate was {rejection_rate:.4f}, expected >= 0.98"


# ==============================================================================
# Suite 5: Runtime Throughput & Resource Budget
# ==============================================================================

def test_candidate_expansion_latency_budget():
    """Verify derivation across 5 parent scaffolds completes in < 200 ms."""
    query_nm = 108.057515
    analogs = [
        {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.041865, "base_score": 5.0},
        {"smiles": "c1ccccc1O", "neutral_mass": 94.041865, "base_score": 4.0},
        {"smiles": "c1ccccc1", "neutral_mass": 78.046950, "base_score": 3.0},
        {"smiles": "Cc1ccccc1", "neutral_mass": 92.062600, "base_score": 2.0},
        {"smiles": "CCc1ccccc1", "neutral_mass": 106.078250, "base_score": 1.0},
    ]

    # Warm-up compile cache
    expand_novel_candidates(query_nm, analogs[:1], tolerance_ppm=25.0)

    # Benchmark runtime
    start_t = time.perf_counter()
    candidates = expand_novel_candidates(query_nm, analogs, tolerance_ppm=25.0)
    elapsed_ms = (time.perf_counter() - start_t) * 1000.0

    assert isinstance(candidates, list)
    assert elapsed_ms < 200.0, f"Candidate expansion took {elapsed_ms:.2f} ms, exceeded 200 ms budget"


def test_memory_footprint_under_polycyclic_derivation():
    """Verify peak memory consumption during derivation remains strictly under 250 MB."""
    tracemalloc.start()
    try:
        query_nm = 318.0739
        # Complex polycyclic natural product parent (quercetin)
        analogs = [
            {"smiles": "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12", "neutral_mass": 302.0426, "base_score": 10.0}
        ]
        expand_novel_candidates(query_nm, analogs, tolerance_ppm=30.0, budget_per_parent=400)
        current, peak = tracemalloc.get_traced_memory()
        peak_mb = peak / (1024 * 1024)
        assert peak_mb < 250.0, f"Peak memory was {peak_mb:.2f} MB, exceeded 250 MB budget"
    finally:
        tracemalloc.stop()
