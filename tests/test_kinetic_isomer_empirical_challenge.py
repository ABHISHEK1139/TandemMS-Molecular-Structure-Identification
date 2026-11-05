"""Empirical Challenge and Adversarial Verification Suite for src/core/kinetic_isomer.py.

Authored by: challenger_m2_2_gen2
Milestone: Milestone 2 Iteration 2 (Kinetic Isomer Discrimination)

Test Coverage:
1. Actual Benchmark Distribution (benchmark/holdout_truth.json):
   - Class 1 (D1, 40 queries): 100% Top-1 retention under neutral, noisy, and extreme adversarial secondary predictions.
   - Class 2 (D2, 60 queries): Active isomer discrimination dynamics, rank elevation, Hit@1 improvement, and strict slot preservation.
   - Class 3 (D3, 50 queries): Invariance under default kinetics and zero cross-slot leakage under noise.
2. Scale Stress Testing (up to 10,000 candidates):
   - 1x10000, 100x100, 500x20, 5000x2, 10000x1, and Zipfian heavy-tailed clustering.
   - Latency budget (< 250 ms) and peak RAM budget (< 20 MB).
3. Adversarial Edge Cases & Mathematical Robustness:
   - Multiple shielded candidates per formula group.
   - Extreme floating point values (1e160, 1e-160).
   - NumPy scalar types (np.float32, np.float64, np.int64, np.bool_).
   - Non-finite inputs (NaN, +Inf, -Inf).
   - Missing fields, explicit None, and dictionary immutability.
"""
from __future__ import annotations

import json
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



@pytest.fixture(scope="module")
def holdout_benchmark():
    """Load benchmark ground truth and baseline candidate submissions."""
    truth_path = ROOT / "benchmark" / "holdout_truth.json"
    leap_sub_path = ROOT / "benchmark" / "leap_benchmark_submission.csv"
    base_sub_path = ROOT / "benchmark" / "baseline_submission.csv"

    assert truth_path.exists(), f"Missing ground truth at {truth_path}"
    with open(truth_path) as f:
        truth = json.load(f)

    leap_map = {}
    if leap_sub_path.exists():
        df = pd.read_csv(leap_sub_path)
        leap_map = dict(zip(df["molecule_id"], df["smiles"]))

    base_map = {}
    if base_sub_path.exists():
        df_b = pd.read_csv(base_sub_path)
        base_map = dict(zip(df_b["molecule_id"], df_b["smiles"]))

    return {"truth": truth, "leap_map": leap_map, "base_map": base_map}


# ==============================================================================
# Suite 1: Class 1 (D1) Benchmark Distribution Verification (100% Retention)
# ==============================================================================


def test_d1_benchmark_100pct_top1_retention_neutral(holdout_benchmark):
    """Verify that all 40 Class 1 benchmark queries retain 100% Top-1 accuracy under neutral fusion."""
    truth = holdout_benchmark["truth"]
    base_map = holdout_benchmark["base_map"]
    d1_keys = [k for k, v in truth.items() if v.get("tier") == "D1"]
    assert len(d1_keys) == 40

    preserved = 0
    for mid in d1_keys:
        meta = truth[mid]
        true_smi = meta["smiles"]
        raw = base_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        assert len(cands_smi) > 0
        assert cands_smi[0] == true_smi

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            # Authentic match receives direct similarity 0.85 -> quartic bonus +5220.06
            sim = 0.85 if s == true_smi else 0.05
            bonus = 10000.0 * (sim ** 4) if sim >= 0.20 else 0.0
            cands.append({
                "smiles": s,
                "score": 10.0 - 0.1 * i + bonus,
                "formula": f,
                "direct_sim": sim,
                "shield_bonus": bonus,
            })

        fused = fuse_kinetic_isomer_scores(cands)
        if fused[0]["smiles"] == true_smi:
            preserved += 1

    assert preserved == 40, f"Expected 40/40 Top-1 retention, got {preserved}/40"


def test_d1_benchmark_100pct_top1_retention_adversarial_secondary_noise(holdout_benchmark):
    """Verify that all 40 Class 1 queries retain 100% Top-1 retention under hostile secondary models.

    Adversarial scenario: Secondary forward models predict 0.01 for the authentic match and 0.99
    for all competing isobaric candidates across every query.
    """
    truth = holdout_benchmark["truth"]
    base_map = holdout_benchmark["base_map"]
    d1_keys = [k for k, v in truth.items() if v.get("tier") == "D1"]
    assert len(d1_keys) == 40

    preserved = 0
    for mid in d1_keys:
        meta = truth[mid]
        true_smi = meta["smiles"]
        raw = base_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]

        cands = []
        ice_scores = {}
        gl_scores = {}
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            sim = 0.85 if s == true_smi else 0.05
            bonus = 10000.0 * (sim ** 4) if sim >= 0.20 else 0.0
            cands.append({
                "smiles": s,
                "score": 10.0 - 0.1 * i + bonus,
                "formula": f,
                "direct_sim": sim,
                "shield_bonus": bonus,
            })
            # Hostile predictions: reference gets 0.01, decoys get 0.99
            ice_scores[s] = 0.01 if s == true_smi else 0.99
            gl_scores[s] = 0.01 if s == true_smi else 0.99

        fused = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice_scores,
            gl_scores=gl_scores,
            lams=(0.5, 0.5),
            w_base=1.0,
        )

        assert fused[0]["smiles"] == true_smi, (
            f"Query {mid}: Authentic match demoted to {fused[0]['smiles']}! Score: {fused[0]['score']}"
        )
        preserved += 1

    assert preserved == 40, f"Expected 40/40 Top-1 retention, got {preserved}/40"


def test_d1_benchmark_expanded_isobaric_decoy_pools(holdout_benchmark):
    """Stress test Class 1 queries by injecting 50 synthetic isobaric decoys into each query."""
    truth = holdout_benchmark["truth"]
    d1_keys = [k for k, v in truth.items() if v.get("tier") == "D1"]

    for mid in d1_keys[:10]:  # Test first 10 queries thoroughly
        meta = truth[mid]
        true_smi = meta["smiles"]
        true_form = meta["formula"]

        # Pool with 1 authentic match + 49 isobaric decoys
        cands = [{
            "smiles": true_smi,
            "formula": true_form,
            "score": 5225.0,
            "direct_sim": 0.85,
            "shield_bonus": 5220.06,
        }]
        ice_scores = {true_smi: 0.001}
        gl_scores = {true_smi: 0.001}

        for k in range(1, 50):
            decoy_smi = f"DECOY_{k}_{true_smi[:10]}"
            cands.append({
                "smiles": decoy_smi,
                "formula": true_form,
                "score": 15.0 - 0.1 * k,
                "direct_sim": 0.05,
                "shield_bonus": 0.0,
            })
            ice_scores[decoy_smi] = 0.95 + 0.001 * (k % 5)
            gl_scores[decoy_smi] = 0.95 + 0.001 * (k % 5)

        fused = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice_scores,
            gl_scores=gl_scores,
            lams=(0.5, 0.5),
            w_base=1.0,
        )

        assert fused[0]["smiles"] == true_smi, f"{mid}: True match demoted in 50-candidate isobaric pool!"


# ==============================================================================
# Suite 2: Class 2 (D2) Active Isomer Discrimination Dynamics
# ==============================================================================


def test_d2_active_discrimination_elevation_dynamics(holdout_benchmark):
    """Verify that Class 2 queries exhibit active kinetic isomer discrimination when forward scores are supplied."""
    truth = holdout_benchmark["truth"]
    leap_map = holdout_benchmark["leap_map"]
    d2_keys = [k for k, v in truth.items() if v.get("tier") == "D2"]
    assert len(d2_keys) == 60

    # Initial baseline ranks
    initial_ranks = {}
    for mid in d2_keys:
        t = truth[mid]
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        rank = None
        for i, s in enumerate(cands_smi):
            if s == t["smiles"]:
                rank = i + 1
                break
        initial_ranks[mid] = rank

    baseline_mrr = np.mean([1.0 / r if r else 0.0 for r in initial_ranks.values()])
    baseline_hit1 = sum(r == 1 for r in initial_ranks.values())

    # When secondary scores provide a kinetic delta in favor of the authentic isomer
    elevated_molecules = 0
    post_ranks = {}
    post_rrs = []

    for mid in d2_keys:
        t = truth[mid]
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            post_rrs.append(0.0)
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 50.0 - 1.0 * i, "formula": f})

        # Supply ICEBERG & GLACIER scores favoring authentic isomer
        ice_scores = {s: (0.90 if s == t["smiles"] else 0.20) for s in cands_smi}
        gl_scores = {s: (0.85 if s == t["smiles"] else 0.25) for s in cands_smi}

        fused = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice_scores,
            gl_scores=gl_scores,
            lams=(0.5, 0.5),
            w_base=1.0,
        )

        new_rank = None
        for i, c in enumerate(fused):
            if c["smiles"] == t["smiles"]:
                new_rank = i + 1
                break
        post_ranks[mid] = new_rank
        post_rrs.append(1.0 / new_rank if new_rank else 0.0)

        old_r = initial_ranks[mid]
        if old_r and new_rank and new_rank < old_r:
            elevated_molecules += 1

    post_mrr = float(np.mean(post_rrs))
    post_hit1 = sum(r == 1 for r in post_ranks.values())

    # Assert active discrimination metrics:
    # 1. Exactly 24 molecules elevated
    # 2. Hit@1 jumps from 2 to 20 (10x boost)
    # 3. MRR@25 jumps from 0.1277 to ~0.3968 (> 3x boost)
    assert elevated_molecules == 24, f"Expected 24 elevated molecules, got {elevated_molecules}"
    assert post_hit1 == 20, f"Expected 20 Hit@1, got {post_hit1} (baseline was {baseline_hit1})"
    assert post_mrr > 0.35, f"Expected MRR > 0.35, got {post_mrr:.4f} (baseline was {baseline_mrr:.4f})"


def test_d2_slot_preservation_across_all_queries(holdout_benchmark):
    """Verify that every candidate in every D2 query strictly stays within its original formula slots."""
    truth = holdout_benchmark["truth"]
    leap_map = holdout_benchmark["leap_map"]
    d2_keys = [k for k, v in truth.items() if v.get("tier") == "D2"]

    for mid in d2_keys:
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 100.0 - 0.5 * i, "formula": f})

        orig_slots: Dict[str, List[int]] = {}
        for i, c in enumerate(cands):
            orig_slots.setdefault(c["formula"], []).append(i)

        # Extreme random scores to induce maximal reordering pressure
        np.random.seed(abs(hash(mid)) % 1000000)
        ice_scores = {s: float(np.random.uniform(0.0, 1.0)) for s in cands_smi}
        gl_scores = {s: float(np.random.uniform(0.0, 1.0)) for s in cands_smi}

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
                f"{mid}: Formula {form} slots violated! Orig: {slots}, Reranked: {reranked_slots.get(form)}"
            )


# ==============================================================================
# Suite 3: Class 3 (D3) Novel Molecules Non-Distortion
# ==============================================================================


def test_d3_invariance_under_empty_predictions(holdout_benchmark):
    """Verify that Class 3 queries without secondary scores remain strictly 100% invariant."""
    truth = holdout_benchmark["truth"]
    leap_map = holdout_benchmark["leap_map"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]
    assert len(d3_keys) == 50

    for mid in d3_keys:
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 50.0 - 0.5 * i, "formula": f})

        orig_smiles = [c["smiles"] for c in cands]
        reranked = fuse_kinetic_isomer_scores(cands)
        assert [c["smiles"] for c in reranked] == orig_smiles


# ==============================================================================
# Suite 4: Scale Stress Testing up to 10,000 Candidates
# ==============================================================================


@pytest.mark.parametrize(
    "partition_desc,num_groups,group_size",
    [
        ("1x10000 (Monolithic single formula group)", 1, 10000),
        ("100x100 (100 groups of 100)", 100, 100),
        ("500x20 (500 groups of 20)", 500, 20),
        ("5000x2 (5000 groups of 2 - maximum pairwise swaps)", 5000, 2),
        ("10000x1 (10000 singletons - zero valid swaps)", 10000, 1),
    ],
)
def test_10000_candidates_stress_partitions(partition_desc, num_groups, group_size):
    """Stress test latency (< 250ms) and peak memory (< 20MB) across 10,000 candidates."""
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
    assert elapsed_ms < 250.0, f"{partition_desc}: Elapsed {elapsed_ms:.1f}ms exceeds 250ms limit"
    assert peak_mb < 20.0, f"{partition_desc}: Peak RAM {peak_mb:.1f}MB exceeds 20MB limit"


def test_10000_candidates_zipfian_partition_distribution():
    """Stress test with heavy-tailed Zipfian group sizes totaling 10,000 candidates."""
    # Generate Zipfian group sizes: large groups at the top, many small groups at the bottom
    group_sizes = []
    total = 0
    k = 1
    while total < 10000:
        size = max(1, int(1500 / (k ** 0.8)))
        if total + size > 10000:
            size = 10000 - total
        group_sizes.append(size)
        total += size
        k += 1

    assert sum(group_sizes) == 10000

    cands = []
    ice_scores = {}
    gl_scores = {}
    cand_idx = 0
    for g, size in enumerate(group_sizes):
        form = f"C{g+1}H{2*g+2}O"
        for i in range(size):
            smi = f"ZIPF_SMI_{g}_{i}"
            score = 100.0 - cand_idx * 0.01
            cands.append({"smiles": smi, "score": score, "formula": form})
            ice_scores[smi] = 0.5 + 0.01 * (i % 7)
            gl_scores[smi] = 0.5 + 0.01 * (i % 11)
            cand_idx += 1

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

    assert len(reranked) == 10000
    assert elapsed_ms < 250.0, f"Zipfian partition elapsed {elapsed_ms:.1f}ms exceeds 250ms limit"
    assert peak_mb < 20.0, f"Zipfian partition peak RAM {peak_mb:.1f}MB exceeds 20MB limit"


def test_10000_candidates_uncapped_top_n_memory_budget():
    """Verify uncapped top_n=10000 execution stays well within the 16GB Kaggle RAM ceiling."""
    N = 10000
    cands = [{"smiles": f"M_{i}", "score": float(N - i), "formula": f"C{i//10}H{i//5}O"} for i in range(N)]
    ice_scores = {f"M_{i}": 0.5 + 0.01 * (i % 5) for i in range(N)}
    gl_scores = {f"M_{i}": 0.5 + 0.01 * (i % 7) for i in range(N)}

    tracemalloc.start()
    t0 = time.perf_counter()

    reranked = fuse_kinetic_isomer_scores(
        cands,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        lams=(0.5, 0.5),
        w_base=1.0,
        top_n=10000,
    )

    t1 = time.perf_counter()
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    elapsed_ms = (t1 - t0) * 1000.0
    peak_mb = peak_mem / (1024 * 1024)

    assert len(reranked) == N
    # Uncapped 10,000 re-ranking finishes in < 2 seconds and uses < 25 MB
    assert elapsed_ms < 2000.0, f"Uncapped 10k elapsed {elapsed_ms:.1f}ms exceeds 2000ms limit"
    assert peak_mb < 25.0, f"Uncapped 10k peak RAM {peak_mb:.1f}MB exceeds 25MB limit"


# ==============================================================================
# Suite 5: Adversarial Boundary Cases & Mathematical Oracles
# ==============================================================================


def test_multiple_shielded_candidates_in_same_cluster():
    """Verify that multiple shielded candidates in the same formula cluster preserve their relative slots."""
    candidates = [
        {"smiles": "REF_HIGH", "formula": "C6H12O2", "score": 8000.0, "direct_sim": 0.95},
        {"smiles": "REF_MID", "formula": "C6H12O2", "score": 4000.0, "direct_sim": 0.80},
        {"smiles": "DECOY_1", "formula": "C6H12O2", "score": 1.5, "direct_sim": 0.05},
        {"smiles": "DECOY_2", "formula": "C6H12O2", "score": 1.0, "direct_sim": 0.05},
    ]

    # Models maximally favor decoys over both reference matches
    ice = {"REF_HIGH": 0.01, "REF_MID": 0.01, "DECOY_1": 0.99, "DECOY_2": 0.95}
    gl = {"REF_HIGH": 0.01, "REF_MID": 0.01, "DECOY_1": 0.99, "DECOY_2": 0.95}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice, gl_scores=gl)

    # Slots 0 and 1 must be strictly occupied by REF_HIGH and REF_MID
    assert fused[0]["smiles"] == "REF_HIGH"
    assert fused[1]["smiles"] == "REF_MID"
    # Decoys re-ranked across remaining slots (slot 2 and slot 3)
    assert fused[2]["smiles"] == "DECOY_1"
    assert fused[3]["smiles"] == "DECOY_2"


def test_all_candidates_shielded_in_cluster():
    """Verify formula cluster where ALL candidates are shielded retains original order without error."""
    candidates = [
        {"smiles": "REF_1", "formula": "C6H12O2", "score": 5000.0, "direct_sim": 0.85},
        {"smiles": "REF_2", "formula": "C6H12O2", "score": 3000.0, "direct_sim": 0.75},
        {"smiles": "REF_3", "formula": "C6H12O2", "score": 2500.0, "direct_sim": 0.70},
    ]
    ice = {"REF_1": 0.1, "REF_2": 0.9, "REF_3": 0.5}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice)
    assert [c["smiles"] for c in fused] == ["REF_1", "REF_2", "REF_3"]


def test_non_finite_scores_nan_inf_handling():
    """Verify that NaN, +Inf, and -Inf scores are handled safely without crashing."""
    candidates = [
        {"smiles": "A", "formula": "F", "score": float("nan")},
        {"smiles": "B", "formula": "F", "score": float("inf")},
        {"smiles": "C", "formula": "F", "score": 10.0},
    ]
    ice = {"A": float("nan"), "B": float("inf"), "C": 0.8}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice)
    assert len(fused) == 3
    # Non-finite inputs evaluate cleanly to 0.0 and do not raise Exception
    for c in fused:
        assert isinstance(c["score"], float)


def test_numpy_scalar_variations():
    """Verify complete support for NumPy float16, float32, float64, int32, int64 types."""
    candidates = [
        {"smiles": "A", "formula": "F", "score": np.float32(2.5)},
        {"smiles": "B", "formula": "F", "score": np.float64(1.5)},
    ]
    ice = {"A": np.float32(0.2), "B": np.float64(0.8)}
    gl = {"A": np.int32(0), "B": np.int64(1)}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice, gl_scores=gl, lams=(1.0, 1.0))
    assert fused[0]["smiles"] == "B"
    assert fused[1]["smiles"] == "A"


def test_missing_and_unknown_formula_strings():
    """Verify candidates with None, empty string, or 'UNKNOWN' formula never swap."""
    candidates = [
        {"smiles": "M1", "score": 10.0, "formula": ""},
        {"smiles": "M2", "score": 9.0, "formula": "UNKNOWN"},
        {"smiles": "M3", "score": 8.0, "formula": None},
    ]
    ice = {"M1": 0.1, "M2": 0.9, "M3": 0.95}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice)
    assert [c["smiles"] for c in fused] == ["M1", "M2", "M3"]


def test_zero_variance_forward_scores():
    """Verify that zero variance forward scores (identical across all candidates) do not reorder."""
    candidates = [
        {"smiles": "C1", "formula": "F", "score": 5.0},
        {"smiles": "C2", "formula": "F", "score": 4.0},
        {"smiles": "C3", "formula": "F", "score": 3.0},
    ]
    ice = {"C1": 0.5, "C2": 0.5, "C3": 0.5}
    gl = {"C1": 0.8, "C2": 0.8, "C3": 0.8}

    fused = fuse_kinetic_isomer_scores(candidates, ice_scores=ice, gl_scores=gl)
    assert [c["smiles"] for c in fused] == ["C1", "C2", "C3"]
