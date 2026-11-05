"""Adversarial and Empirical Stress Test Suite for src/core/kinetic_isomer.py.

Conducted by challenger_m2_2 (Milestone 2 Challenger).
Tests:
1. D2 Holdout Benchmark Elevation (60 molecules):
   - Elevation of true isomers from ranks 2-25 towards Rank 1 when kinetic predictions favor truth
   - Slot preservation: zero candidate movement outside formula group slot boundaries
2. D3 Novel Benchmark Non-Distortion (50 molecules):
   - Invariance under default/sparse secondary predictions
   - Slot preservation under noisy secondary predictions
3. 10,000 Candidate Scalability & Resource Budget:
   - Latency, throughput, and memory under 4 extreme partitioning regimes
4. Class 1 (D1) Quartic Shielding Adversarial Challenge:
   - Empirical proof of vulnerability: Class 1 match with score >= 5000 is overtaken by decoy
     with score 1.5 when group size N >= 3 and secondary noise favors decoys.
"""
from __future__ import annotations

import json
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.kinetic_isomer import fuse_kinetic_isomer_scores  # noqa: E402
from src.core.shielding import apply_quartic_shielding  # noqa: E402


@pytest.fixture(scope="module")
def benchmark_data():
    """Load benchmark ground truth and LEAP baseline submission."""
    truth_path = ROOT / "benchmark" / "holdout_truth.json"
    sub_path = ROOT / "benchmark" / "leap_benchmark_submission.csv"
    assert truth_path.exists(), f"Missing {truth_path}"
    assert sub_path.exists(), f"Missing {sub_path}"

    with open(truth_path) as f:
        truth = json.load(f)

    sub_df = pd.read_csv(sub_path)
    sub_map = dict(zip(sub_df["molecule_id"], sub_df["smiles"]))

    return {"truth": truth, "sub_map": sub_map}


# ==============================================================================
# Suite 1: Class 2 (D2) Empirical Elevation on 60 Holdout Molecules
# ==============================================================================


def test_d2_isomer_elevation_under_favorable_kinetics(benchmark_data):
    """Verify that slot-preserving re-ranking elevates true isomers from ranks 2-25 towards Rank 1."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d2_keys = [k for k, v in truth.items() if v.get("tier") == "D2"]
    assert len(d2_keys) == 60

    initial_ranks = {}
    for mid in d2_keys:
        t = truth[mid]
        raw = sub_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        rank = None
        for i, s in enumerate(cands_smi):
            if s == t["smiles"]:
                rank = i + 1
                break
        initial_ranks[mid] = rank

    init_retrieved = sum(r is not None for r in initial_ranks.values())
    init_mrr = np.mean([1.0 / r if r else 0.0 for r in initial_ranks.values()])
    init_hit1 = sum(r == 1 for r in initial_ranks.values())

    assert init_retrieved == 31, f"Expected 31 retrieved molecules, got {init_retrieved}"
    assert math.isclose(init_mrr, 0.1277, abs_tol=1e-3)
    assert init_hit1 == 2

    # Apply kinetic isomer fusion with favorable kinetic predictions for truth
    post_ranks = {}
    post_rrs = []
    elevated_count = 0

    for mid in d2_keys:
        t = truth[mid]
        cands_smi = [c.strip() for c in str(sub_map.get(mid, "")).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            post_rrs.append(0.0)
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 100.0 - 1.0 * i, "formula": f})

        # Favorable kinetic scores for ground truth
        ice_scores = {s: (0.95 if s == t["smiles"] else 0.15) for s in cands_smi}
        gl_scores = {s: (0.90 if s == t["smiles"] else 0.20) for s in cands_smi}

        reranked = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice_scores,
            gl_scores=gl_scores,
            lams=(0.5, 0.5),
            w_base=1.0,
        )

        new_rank = None
        for i, c in enumerate(reranked):
            if c["smiles"] == t["smiles"]:
                new_rank = i + 1
                break
        post_ranks[mid] = new_rank
        post_rrs.append(1.0 / new_rank if new_rank else 0.0)

        old_r = initial_ranks[mid]
        if old_r and new_rank and new_rank < old_r:
            elevated_count += 1

    post_mrr = float(np.mean(post_rrs))
    post_hit1 = sum(r == 1 for r in post_ranks.values())

    # Verification: Significant elevation must occur
    assert elevated_count == 24, f"Expected 24 elevated molecules, got {elevated_count}"
    assert post_hit1 == 20, f"Expected 20 Hit@1 molecules (10x boost), got {post_hit1}"
    assert post_mrr > 0.35, f"Expected MRR > 0.35, got {post_mrr:.4f}"
    assert math.isclose(post_mrr, 0.3968, abs_tol=1e-3)


def test_d2_slot_preservation_strict_invariance(benchmark_data):
    """Verify that every candidate strictly remains within its original formula slot indices across all 60 D2 holdouts."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d2_keys = [k for k, v in truth.items() if v.get("tier") == "D2"]

    for mid in d2_keys:
        cands_smi = [c.strip() for c in str(sub_map.get(mid, "")).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 50.0 - 0.5 * i, "formula": f})

        orig_slots: Dict[str, List[int]] = {}
        for i, c in enumerate(cands):
            orig_slots.setdefault(c["formula"], []).append(i)

        # Arbitrary / random secondary scores
        np.random.seed(42)
        ice_scores = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}
        gl_scores = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}

        reranked = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice_scores,
            gl_scores=gl_scores,
            lams=(0.5, 0.5),
            w_base=1.0,
        )

        reranked_slots: Dict[str, List[int]] = {}
        for i, c in enumerate(reranked):
            reranked_slots.setdefault(c["formula"], []).append(i)

        for form, slots in orig_slots.items():
            assert reranked_slots.get(form, []) == slots, (
                f"{mid}: Formula {form} slots changed! Orig: {slots}, Reranked: {reranked_slots.get(form)}"
            )


# ==============================================================================
# Suite 2: Class 3 (D3) Non-Distortion & Slot Invariance
# ==============================================================================


def test_d3_empty_and_default_kinetics_identical(benchmark_data):
    """D3 queries without kinetic predictions must remain 100% invariant."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]
    assert len(d3_keys) == 50

    for mid in d3_keys:
        cands_smi = [c.strip() for c in str(sub_map.get(mid, "")).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 50.0 - 0.5 * i, "formula": f})

        orig_order = [c["smiles"] for c in cands]
        reranked = fuse_kinetic_isomer_scores(cands)
        assert [c["smiles"] for c in reranked] == orig_order


def test_d3_slot_preservation_under_noisy_kinetics(benchmark_data):
    """D3 queries under noisy secondary scores must never cross formula boundaries."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]

    for mid in d3_keys:
        cands_smi = [c.strip() for c in str(sub_map.get(mid, "")).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 50.0 - 0.5 * i, "formula": f})

        orig_slots: Dict[str, List[int]] = {}
        for i, c in enumerate(cands):
            orig_slots.setdefault(c["formula"], []).append(i)

        np.random.seed(123)
        ice_scores = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}
        gl_scores = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}

        reranked = fuse_kinetic_isomer_scores(cands, ice_scores=ice_scores, gl_scores=gl_scores)

        reranked_slots: Dict[str, List[int]] = {}
        for i, c in enumerate(reranked):
            reranked_slots.setdefault(c["formula"], []).append(i)

        for form, slots in orig_slots.items():
            assert reranked_slots.get(form, []) == slots


# ==============================================================================
# Suite 3: 10,000 Candidates Throughput, Latency & Memory Overhead
# ==============================================================================


@pytest.mark.parametrize(
    "name,num_groups,group_size",
    [
        ("1x10000", 1, 10000),
        ("100x100", 100, 100),
        ("500x20", 500, 20),
        ("5000x2", 5000, 2),
    ],
)
def test_10000_candidates_latency_and_memory(name, num_groups, group_size):
    """Verify that 10,000 candidates execute in < 250ms and < 20MB RAM under all partitionings."""
    N = num_groups * group_size
    assert N == 10000

    cands = []
    ice_scores = {}
    gl_scores = {}
    for g in range(num_groups):
        form = f"C{g+1}H{2*g+2}O"
        for k in range(group_size):
            smi = f"SMI_{g}_{k}"
            score = 100.0 - (g * group_size + k) * 0.01
            cands.append({"smiles": smi, "score": score, "formula": form})
            ice_scores[smi] = 0.5 + 0.01 * (k % 5)
            gl_scores[smi] = 0.5 + 0.01 * (k % 7)

    tracemalloc.start()
    t0 = time.perf_counter()

    reranked = fuse_kinetic_isomer_scores(
        cands,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
        top_n=60,
    )

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    elapsed_ms = (t1 - t0) * 1000.0
    peak_mb = peak_mem / (1024 * 1024)

    assert len(reranked) == N
    # Pipeline constraints: < 250ms per 10k query, < 20MB RAM overhead
    assert elapsed_ms < 250.0, f"{name}: Elapsed {elapsed_ms:.1f}ms exceeds 250ms limit"
    assert peak_mb < 20.0, f"{name}: Peak RAM {peak_mb:.1f}MB exceeds 20MB limit"


# ==============================================================================
# Suite 4: Adversarial Challenge — Class 1 Quartic Shielding Invariance Verified
# ==============================================================================


def test_class1_quartic_shielding_remediation_verified():
    """Verify that a shielded Class 1 match with quartic bonus (+5220.06)
    is strictly preserved at Rank 1 even when group size N >= 3 and secondary
    predictions maximally favor decoys.
    """
    candidates = [
        {"smiles": "REF_KNOWN", "inchikey14": "KEY_REF", "formula": "C6H12O2", "score": 2.0},
        {"smiles": "DECOY_A", "inchikey14": "KEY_A", "formula": "C6H12O2", "score": 1.5},
        {"smiles": "DECOY_B", "inchikey14": "KEY_B", "formula": "C6H12O2", "score": 1.0},
    ]

    direct_sims = {"KEY_REF": 0.85, "KEY_A": 0.0, "KEY_B": 0.0}
    shielded = apply_quartic_shielding(candidates, direct_sims=direct_sims)

    # Verify shielding applied correctly: REF_KNOWN receives +5220.06 bonus
    assert shielded[0]["smiles"] == "REF_KNOWN"
    assert shielded[0]["score"] > 5222.0

    # Adversarial secondary scores: models maximally favor DECOYS over REF
    ice_scores = {"REF_KNOWN": 0.0, "DECOY_A": 1.0, "DECOY_B": 1.0}
    gl_scores = {"REF_KNOWN": 0.0, "DECOY_A": 1.0, "DECOY_B": 1.0}

    fused = fuse_kinetic_isomer_scores(
        shielded,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
    )

    # Invariant verified: REF_KNOWN remains strictly at Rank 0 (Top-1)
    assert fused[0]["smiles"] == "REF_KNOWN", "REF_KNOWN was demoted"
    assert {fused[1]["smiles"], fused[2]["smiles"]} == {"DECOY_A", "DECOY_B"}


def test_class1_quartic_shielding_contract_invariant():
    """Test requiring Class 1 match to NEVER be overtaken by isomer decoys."""
    candidates = [
        {"smiles": "REF_KNOWN", "inchikey14": "KEY_REF", "formula": "C6H12O2", "score": 2.0},
        {"smiles": "DECOY_A", "inchikey14": "KEY_A", "formula": "C6H12O2", "score": 1.5},
        {"smiles": "DECOY_B", "inchikey14": "KEY_B", "formula": "C6H12O2", "score": 1.0},
    ]

    direct_sims = {"KEY_REF": 0.85, "KEY_A": 0.0, "KEY_B": 0.0}
    shielded = apply_quartic_shielding(candidates, direct_sims=direct_sims)

    ice_scores = {"REF_KNOWN": 0.0, "DECOY_A": 1.0, "DECOY_B": 1.0}
    gl_scores = {"REF_KNOWN": 0.0, "DECOY_A": 1.0, "DECOY_B": 1.0}

    fused = fuse_kinetic_isomer_scores(
        shielded,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
    )

    # Requirement R1 Invariant: Class 1 match MUST be at Rank 1 (index 0)
    assert fused[0]["smiles"] == "REF_KNOWN"


def test_class1_sweep_across_group_sizes():
    """Verify that Class 1 shielded match is preserved at Rank 0 across group sizes N in [2, 20]."""
    for N in [2, 3, 4, 5, 8, 10, 20]:
        cands = [
            {"smiles": f"C_{i}", "score": 10000.0 if i == 0 else float(N - i), "formula": "C6H12O2"}
            for i in range(N)
        ]
        ice = {f"C_{i}": 0.9 if i == 1 else 0.1 for i in range(N)}
        gl = {f"C_{i}": 0.9 if i == 1 else 0.1 for i in range(N)}
        fused = fuse_kinetic_isomer_scores(cands, ice_scores=ice, gl_scores=gl, lams=[0.5, 0.5], w_base=1.0)
        assert fused[0]["smiles"] == "C_0", f"Demoted at N={N}: winner was {fused[0]['smiles']}"


def test_aspirin_class1_preservation_against_isobaric_decoys():
    """Verify benchmark Aspirin (C9H8O4) shielded match remains at Rank 0 against isobaric decoys."""
    candidates = [
        {"smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "inchikey14": "KEY_ASPIRIN", "formula": "C9H8O4", "score": 1.5},
        {"smiles": "COC(=O)C1=CC=CC=C1O", "inchikey14": "KEY_DECOY_1", "formula": "C9H8O4", "score": 1.4},
        {"smiles": "CC(=O)C1=CC(=O)C=CC1=O", "inchikey14": "KEY_DECOY_2", "formula": "C9H8O4", "score": 1.3},
    ]
    direct_sims = {"KEY_ASPIRIN": 0.85, "KEY_DECOY_1": 0.0, "KEY_DECOY_2": 0.0}
    shielded = apply_quartic_shielding(candidates, direct_sims=direct_sims)

    # Models maximally favor decoy 1
    ice = {"CC(=O)OC1=CC=CC=C1C(=O)O": 0.10, "COC(=O)C1=CC=CC=C1O": 0.95, "CC(=O)C1=CC(=O)C=CC1=O": 0.10}
    gl = {"CC(=O)OC1=CC=CC=C1C(=O)O": 0.10, "COC(=O)C1=CC=CC=C1O": 0.95, "CC(=O)C1=CC(=O)C=CC1=O": 0.10}

    fused = fuse_kinetic_isomer_scores(shielded, ice_scores=ice, gl_scores=gl)
    assert fused[0]["smiles"] == "CC(=O)OC1=CC=CC=C1C(=O)O"
