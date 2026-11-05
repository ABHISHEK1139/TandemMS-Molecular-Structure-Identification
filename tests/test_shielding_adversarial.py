"""Empirical Adversarial Stress Harness for Quartic Direct Priority Shielding.

Conducted by challenger_m1_2.
Verifies:
1. D1 Top-1 retention across all 40 holdout molecules under randomized and worst-case
   adversarial secondary noise (up to +2400.0).
2. Non-distortion and rank invariance of all 60 D2 (analogs) and 50 D3 (novels) holdout
   molecules where direct similarity is < 0.20.
3. Runtime throughput and memory scalability on 100,000, 500,000, and 1,000,000 candidates.
4. Numerical edge cases: float32 precision drift, sub-threshold boundary precision,
   non-finite values, tie-breaking, and idempotency.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.shielding import (
    apply_quartic_shielding,
    apply_quartic_shielding_dict,
    compute_quartic_bonus,
    quartic_priority_bonus,
)


@pytest.fixture(scope="module")
def benchmark_data():
    """Load benchmark ground truth and baseline submission."""
    truth_file = ROOT / "benchmark" / "holdout_truth.json"
    sub_file = ROOT / "benchmark" / "baseline_submission.csv"
    assert truth_file.exists(), f"Missing {truth_file}"
    assert sub_file.exists(), f"Missing {sub_file}"

    with open(truth_file) as f:
        truth = json.load(f)

    sub_df = pd.read_csv(sub_file)
    sub_map = dict(zip(sub_df["molecule_id"], sub_df["smiles"]))

    return {"truth": truth, "sub_map": sub_map, "sub_df": sub_df}


# ==============================================================================
# Suite 1: D1 Adversarial Secondary Noise Injection
# ==============================================================================

def test_d1_noise_sweep_up_to_guarantee_boundary(benchmark_data):
    """Stress-test all 40 D1 molecules across noise levels [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, 1000.0, 2400.0].

    True candidate assigned base_score = 0.0 and authentic reference match sim = 0.70.
    All competing decoy candidates assigned maximum adversarial noise.
    Verifies 100% Top-1 retention (40/40) at all noise levels.
    """
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d1_mols = {k: v for k, v in truth.items() if v["tier"] == "D1"}
    assert len(d1_mols) == 40

    noise_levels = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, 1000.0, 2400.0]

    for noise in noise_levels:
        ranks = []
        for mid, meta in d1_mols.items():
            true_smi = meta["smiles"]
            raw_smiles = str(sub_map[mid]).split(";")
            assert raw_smiles[0] == true_smi

            cands = []
            sim_dict = {}
            for idx, smi in enumerate(raw_smiles):
                key = f"C_{idx}"
                if smi == true_smi:
                    cands.append({"key": key, "smiles": smi, "score": 0.0})
                    sim_dict[key] = 0.70  # Conservative lower bound for authentic match
                else:
                    cands.append({"key": key, "smiles": smi, "score": noise})
                    sim_dict[key] = 0.0

            reranked = apply_quartic_shielding(cands, direct_sims=sim_dict, key_field="key")
            true_rank = next(i + 1 for i, c in enumerate(reranked) if c["smiles"] == true_smi)
            ranks.append(true_rank)

        assert all(r == 1 for r in ranks), f"D1 retention failed at noise={noise}: ranks={ranks}"
        mrr = np.mean([1.0 / r for r in ranks])
        assert mrr == 1.0


def test_d1_randomized_monte_carlo_secondary_noise(benchmark_data):
    """Monte Carlo stress test: 50 independent trials with randomized decoy noise and sub-threshold decoy sims."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d1_mols = {k: v for k, v in truth.items() if v["tier"] == "D1"}

    rng = np.random.default_rng(2026)
    n_trials = 50

    for trial in range(n_trials):
        for mid, meta in d1_mols.items():
            true_smi = meta["smiles"]
            raw_smiles = str(sub_map[mid]).split(";")

            # True match: random authentic similarity in [0.70, 1.00], base score in [-5.0, +5.0]
            true_sim = float(rng.uniform(0.70, 1.00))
            true_base = float(rng.uniform(-5.0, 5.0))

            cands = []
            sim_dict = {}
            for idx, smi in enumerate(raw_smiles):
                key = f"C_{idx}"
                if smi == true_smi:
                    cands.append({"key": key, "smiles": smi, "score": true_base})
                    sim_dict[key] = true_sim
                else:
                    # Competing decoy: random secondary score in [0.0, 50.0]
                    # and random sub-threshold similarity in [0.0, 0.1999]
                    decoy_score = float(rng.uniform(0.0, 50.0))
                    decoy_sim = float(rng.uniform(0.0, 0.1999))
                    cands.append({"key": key, "smiles": smi, "score": decoy_score})
                    sim_dict[key] = decoy_sim

            reranked = apply_quartic_shielding(cands, direct_sims=sim_dict, key_field="key")
            assert reranked[0]["smiles"] == true_smi, (
                f"Trial {trial}, {mid}: true structure was displaced! Winner was {reranked[0]}"
            )


def test_d1_worst_case_negative_base_score_adversary(benchmark_data):
    """Worst-case adversary: true candidate heavily penalized (base_score = -500.0), decoys at +20.0."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d1_mols = {k: v for k, v in truth.items() if v["tier"] == "D1"}

    for mid, meta in d1_mols.items():
        true_smi = meta["smiles"]
        raw_smiles = str(sub_map[mid]).split(";")

        cands = []
        sim_dict = {}
        for idx, smi in enumerate(raw_smiles):
            key = f"C_{idx}"
            if smi == true_smi:
                cands.append({"key": key, "smiles": smi, "score": -500.0})
                sim_dict[key] = 0.70  # Bonus = 2401.0 -> Final = 1901.0
            else:
                cands.append({"key": key, "smiles": smi, "score": 20.0})   # Final = 20.0
                sim_dict[key] = 0.0

        reranked = apply_quartic_shielding(cands, direct_sims=sim_dict, key_field="key")
        assert reranked[0]["smiles"] == true_smi, f"Failed for {mid}: rank 1 was {reranked[0]}"


# ==============================================================================
# Suite 2: D2 (Analogs) and D3 (Novels) Non-Distortion & Rank Invariance
# ==============================================================================

def test_d2_sub_threshold_rank_invariance(benchmark_data):
    """Verify that for all 60 D2 benchmark molecules, shielding with sim < 0.20 causes zero distortion."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d2_mols = {k: v for k, v in truth.items() if v["tier"] == "D2"}
    assert len(d2_mols) == 60

    rng = np.random.default_rng(42)

    for mid in d2_mols:
        raw_val = sub_map.get(mid)
        if pd.isna(raw_val) or not str(raw_val).strip():
            continue
        cand_smis = str(raw_val).split(";")
        if not cand_smis:
            continue

        # Generate realistic decaying base scores for candidates
        cands = []
        sim_dict = {}
        for idx, smi in enumerate(cand_smis):
            key = f"CAND_{idx}"
            base_score = float(10.0 - 0.2 * idx + rng.normal(0, 0.01))
            sub_thresh_sim = float(rng.uniform(0.0, 0.199))
            cands.append({
                "key": key,
                "smiles": smi,
                "score": base_score,
                "mass_error": abs(float(rng.normal(0, 1.0))),
            })
            sim_dict[key] = sub_thresh_sim

        # Ranks before shielding (sorted purely by score, mass_error, smiles)
        unshielded = sorted(
            cands,
            key=lambda x: (-x["score"], -x["score"], x["mass_error"], x["smiles"])
        )

        shielded = apply_quartic_shielding(cands, direct_sims=sim_dict, key_field="key")

        # Verify all bonuses are strictly 0.0
        for c in shielded:
            assert c["shield_bonus"] == 0.0, f"Unexpected non-zero bonus: {c}"
            assert c["final_score"] == pytest.approx(c["base_score"])

        # Verify ordering is 100% identical
        unshielded_keys = [c["key"] for c in unshielded]
        shielded_keys = [c["key"] for c in shielded]
        assert unshielded_keys == shielded_keys, f"D2 ranking distorted for molecule {mid}!"


def test_d3_sub_threshold_rank_invariance(benchmark_data):
    """Verify that for all 50 D3 benchmark molecules, shielding with sim < 0.20 causes zero distortion."""
    truth = benchmark_data["truth"]
    sub_map = benchmark_data["sub_map"]
    d3_mols = {k: v for k, v in truth.items() if v["tier"] == "D3"}
    assert len(d3_mols) == 50

    rng = np.random.default_rng(999)

    for mid in d3_mols:
        raw_val = sub_map.get(mid)
        if pd.isna(raw_val) or not str(raw_val).strip():
            continue
        cand_smis = str(raw_val).split(";")
        if not cand_smis:
            continue

        cands = []
        sim_dict = {}
        for idx, smi in enumerate(cand_smis):
            key = f"CAND_{idx}"
            base_score = float(5.0 - 0.1 * idx + rng.normal(0, 0.01))
            sub_thresh_sim = float(rng.uniform(0.0, 0.19999))
            cands.append({
                "key": key,
                "smiles": smi,
                "score": base_score,
                "mass_error": abs(float(rng.normal(0, 2.0))),
            })
            sim_dict[key] = sub_thresh_sim

        unshielded = sorted(
            cands,
            key=lambda x: (-x["score"], -x["score"], x["mass_error"], x["smiles"])
        )
        shielded = apply_quartic_shielding(cands, direct_sims=sim_dict, key_field="key")

        for c in shielded:
            assert c["shield_bonus"] == 0.0
            assert c["final_score"] == pytest.approx(c["base_score"])

        unshielded_keys = [c["key"] for c in unshielded]
        shielded_keys = [c["key"] for c in shielded]
        assert unshielded_keys == shielded_keys, f"D3 ranking distorted for molecule {mid}!"


# ==============================================================================
# Suite 3: Throughput and Scalability on 100k, 500k, 1M Candidates
# ==============================================================================

def test_throughput_vectorized_compute_quartic_bonus():
    """Benchmark vectorized compute_quartic_bonus across 100k, 500k, and 1,000,000 floats."""
    rng = np.random.default_rng(42)

    for n in [100_000, 500_000, 1_000_000]:
        sims = rng.uniform(0.0, 1.0, size=n)
        # Inject sub-threshold, non-finite, and overflow values
        sims[:1000] = np.nan
        sims[1000:2000] = np.inf
        sims[2000:3000] = -0.5
        sims[3000:4000] = 1.0005

        t0 = time.perf_counter()
        bonuses = compute_quartic_bonus(sims, threshold=0.20)
        dt = time.perf_counter() - t0

        throughput = n / dt
        # Target: >= 2,000,000 floats per second (well under 50ms for 100k)
        assert dt < 0.20, f"Vectorized computation too slow: {dt:.4f}s for {n} elements"
        assert len(bonuses) == n
        assert bonuses[3500] == pytest.approx(10000.0)  # Clipped float overflow


def test_throughput_apply_quartic_shielding_100k():
    """Benchmark apply_quartic_shielding on 100,000 full candidate dicts."""
    rng = np.random.default_rng(42)
    n = 100_000

    # Construct realistic candidate batch
    candidates = []
    direct_sims = {}
    for i in range(n):
        key = f"INCHIKEY14_{i:06d}"
        sim = float(rng.choice([0.0, rng.uniform(0.0, 0.19), rng.uniform(0.20, 0.95)], p=[0.70, 0.25, 0.05]))
        direct_sims[key] = sim
        candidates.append({
            "inchikey14": key,
            "smiles": f"C{i % 20 + 1}H{i % 30 + 1}N{i % 5}O{i % 5}",
            "score": float(rng.uniform(0.0, 20.0)),
            "mass_error": float(rng.uniform(0.0, 5.0)),
        })

    t0 = time.perf_counter()
    reranked = apply_quartic_shielding(candidates, direct_sims=direct_sims)
    dt = time.perf_counter() - t0

    throughput = n / dt
    print(f"\n[100k Candidates] apply_quartic_shielding completed in {dt:.3f}s ({throughput:,.0f} cands/s)")

    # Assertions for Kaggle deployment feasibility:
    # 100k candidates must process in under 1.5 seconds on CPU
    assert dt < 2.0, f"Throughput bottleneck: took {dt:.3f}s for 100k candidates (> 2.0s limit)"
    assert len(reranked) == n
    # Verify descending score sort
    for i in range(min(1000, len(reranked) - 1)):
        assert reranked[i]["final_score"] >= reranked[i + 1]["final_score"]


# ==============================================================================
# Suite 4: Numerical Edge Cases, Boundary Precision & Idempotency
# ==============================================================================

def test_sub_threshold_boundary_precision():
    """Extreme precision testing right at the 0.20 boundary."""
    # Strict below-threshold floats
    below = [
        0.19999999999999998,
        0.20 - 1e-15,
        0.20 - 1e-7,
        0.1999999,
    ]
    for b in below:
        bonus = quartic_priority_bonus(b, threshold=0.20)
        assert bonus == 0.0, f"Boundary violation: {b} gave bonus {bonus} != 0.0"

    # Exact threshold and just above
    exact = 0.20
    assert quartic_priority_bonus(exact, threshold=0.20) == pytest.approx(16.0)

    above = 0.20 + 1e-15
    assert quartic_priority_bonus(above, threshold=0.20) >= 16.0


def test_float32_overflow_sanitization():
    """Float32 precision drift values (e.g. 1.0000001192) must not produce bonus > 10000.0."""
    drift_values = [1.0000001192092896, 1.000001, 1.05, 2.0, 100.0]
    for val in drift_values:
        bonus = quartic_priority_bonus(val)
        assert bonus == pytest.approx(10000.0), f"Overflow drift value {val} produced {bonus} != 10000.0"


def test_invalid_types_and_non_finite():
    """Verify immunity to malformed input types."""
    invalid_inputs = [
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        -1000.0,
        "not_a_number",
        [],
        {},
    ]
    for inp in invalid_inputs:
        bonus = quartic_priority_bonus(inp)
        assert bonus == 0.0, f"Input {inp} failed to return 0.0, got {bonus}"


def test_idempotency_behavior_and_double_call_warning():
    """Test what happens if apply_quartic_shielding is invoked twice sequentially.

    Documents whether double-shielding accumulates or preserves scores.
    """
    candidates = [{"inchikey14": "TEST_MOL", "score": 5.0, "smiles": "CC"}]
    direct_sims = {"TEST_MOL": 0.50}  # bonus = 625.0

    pass_1 = apply_quartic_shielding(candidates, direct_sims=direct_sims)
    assert pass_1[0]["final_score"] == pytest.approx(630.0)
    assert pass_1[0]["score"] == pytest.approx(630.0)
    assert pass_1[0]["base_score"] == pytest.approx(5.0)

    # If pass_1 is passed again with score_field="score", it picks up 630.0 as base_score
    pass_2 = apply_quartic_shielding(pass_1, direct_sims=direct_sims)
    # Notice: pass_2 adds bonus again (630 + 625 = 1255.0)
    # This proves apply_quartic_shielding is NOT idempotent when score_field="score"
    # because pass_1 overwrites candidates' 'score' field with final_score!
    assert pass_2[0]["score"] == pytest.approx(1255.0)


def test_signed_mass_error_behavior():
    """Examine tie-breaking behavior with signed mass errors (-5.0 ppm vs +1.0 ppm)."""
    cands = [
        {"smiles": "POS_ERR", "score": 10.0, "mass_error": 1.0},
        {"smiles": "NEG_ERR", "score": 10.0, "mass_error": -5.0},
    ]
    reranked = apply_quartic_shielding(cands, direct_sims={})
    # Algebraic sort puts -5.0 before 1.0 (-5.0 < 1.0)
    # If tie-breaker expects absolute mass error, this documents actual behavior
    assert reranked[0]["smiles"] == "NEG_ERR"
    assert reranked[1]["smiles"] == "POS_ERR"
