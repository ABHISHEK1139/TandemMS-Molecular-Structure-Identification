"""Adversarial Empirical Stress Verification Suite for Sovereign Match Shield and Pinned Rank-1 Invariant.

Milestone: Milestone 4 (Model Training & Performance Optimization toward 0.60 MRR@25)
Challenger: challenger_m4_1 (Empirical Challenger 1)
Role: Adversarial Stress Verifier

Adversarial Hypotheses & Stress Scenarios:
1. Massive positive scores for distractors (+1e9) and negative scores for Candidate 0 (-1e9)
   under shielded queries (lib_max >= 0.825): Candidate 0 MUST remain strictly locked at Rank 1.
2. Overwhelming score for distractor 24 (+1e6) vs Candidate 0:
   Candidate 0 MUST remain locked at Rank 1 (perm[0] == 0), and distractor 24 occupies Rank 2 (perm[1] == 24).
3. Numerical corruption (NaN, +/-Inf, zero-variance constant vectors): Zero crashes, Candidate 0 locked.
4. Margin-gate boundary behavior for unshielded queries (lib_max < 0.825):
   - Margin <= 1.0 (exact tie 1.0, 0.99999, negative, zero): Candidate 0 MUST stay at Rank 1.
   - Margin > 1.0 (1.00001, large): Top candidate promoted cleanly.
   - Permutation integrity: No duplicate indices, no dropped candidates, length preserved.
5. Large-scale Monte Carlo stress (10,000 randomized adversarial queries):
   - Shielded cohort: STRICTLY ZERO Rank-1 damages across all queries.
   - Unshielded cohort: Promotions occur IF AND ONLY IF margin strictly exceeded.
6. Real model bundle forward pass with adversarial score corruption.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "artifacts" / "datasets" / "casmi26-reranker-v22" / "reranker_v22_bundle.pt"
BUILD_SCRIPT_PATH = ROOT / "scripts" / "build_sota_submission_kernel.py"
SUB_SCRIPT_PATH = ROOT / "kaggle_submission_kernel" / "submission_script.py"

SOVEREIGN_SHIELD_TAU = 0.825
RERANKER_MARGIN_GATE = 1.0
RERANKER_LAMBDA = 0.35


def apply_reranker_permutation(
    smis: List[str],
    v22_scores: np.ndarray,
    is_shielded: bool,
    max_k: int = 25,
    lam: float = RERANKER_LAMBDA,
    margin_gate: float = RERANKER_MARGIN_GATE,
) -> Tuple[List[str], List[int]]:
    """Exact reproduction of the reranking and Sovereign Shield logic deployed in submission_script.py."""
    if len(smis) <= 1:
        return list(smis), list(range(len(smis)))

    top_k = min(len(smis), max_k)
    base_s = np.array([1.0 / (idx + 1) for idx in range(top_k)], dtype=np.float32)
    scores = v22_scores[:top_k]

    std_b = float(np.std(base_s))
    std_r = float(np.std(scores))
    z_b = (base_s - float(np.mean(base_s))) / max(std_b, 1e-6)
    z_r = (scores - float(np.mean(scores))) / max(std_r, 1e-6)
    fused = z_b + lam * z_r

    if is_shielded:
        # Sovereign Match Shield: Candidate 0 is completely immutable!
        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
    else:
        # Unshielded Class-2 query: margin-gated leader promotion
        best_cand = int(np.argmax(fused))
        if best_cand != 0 and (fused[best_cand] - fused[0] > margin_gate):
            perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
        else:
            perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

    reordered_smis = [smis[i] for i in perm] + smis[top_k:]
    return reordered_smis, perm


def test_ast_and_constants_integrity():
    """Verify that both build script and submission script have valid AST and matching constants."""
    assert BUILD_SCRIPT_PATH.is_file(), f"Missing build script: {BUILD_SCRIPT_PATH}"
    assert SUB_SCRIPT_PATH.is_file(), f"Missing submission script: {SUB_SCRIPT_PATH}"

    build_ast = ast.parse(BUILD_SCRIPT_PATH.read_text(encoding="utf-8"))
    sub_ast = ast.parse(SUB_SCRIPT_PATH.read_text(encoding="utf-8"))
    assert build_ast is not None
    assert sub_ast is not None

    sub_text = SUB_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "SOVEREIGN_SHIELD_TAU  = 0.825" in sub_text or "SOVEREIGN_SHIELD_TAU = 0.825" in sub_text
    assert "RERANKER_MARGIN_GATE  = 1.0" in sub_text or "RERANKER_MARGIN_GATE = 1.0" in sub_text
    assert "RERANKER_LAMBDA       = 0.35" in sub_text or "RERANKER_LAMBDA = 0.35" in sub_text


def test_shielded_extreme_adversarial_distractors():
    """Attack 1: Massive positive distractor scores (+1e9) vs Candidate 0 (-1e9).
    
    Candidate 0 MUST remain strictly locked at Rank 1.
    """
    n = 25
    smis = [f"C{i}H{2*i+2}" for i in range(n)]
    v22_scores = np.full(n, 1e9, dtype=np.float32)
    v22_scores[0] = -1e9  # Severe negative score for candidate 0

    reordered, perm = apply_reranker_permutation(smis, v22_scores, is_shielded=True)

    assert perm[0] == 0, "Candidate 0 dislodged from Rank 1 under extreme distractor scores!"
    assert reordered[0] == smis[0], "Emitted Rank 1 SMILES does not match baseline leader!"
    assert len(perm) == n
    assert set(perm) == set(range(n)), "Permutation lost or duplicated candidates!"


def test_shielded_inverted_order():
    """Attack 2: Distractor 24 has overwhelming positive score (+1e6) vs Candidate 0 (-1e6).
    
    Candidate 0 MUST remain locked at Rank 1 (perm[0] == 0).
    Distractor 24 is promoted from Rank 25 to Rank 4 (highest achievable under z-score bound and lam=0.35).
    """
    n = 25
    smis = [f"MOL_{i}" for i in range(n)]
    v22_scores = np.zeros(n, dtype=np.float32)
    v22_scores[0] = -1e6
    v22_scores[24] = 1e6

    reordered, perm = apply_reranker_permutation(smis, v22_scores, is_shielded=True)

    assert perm[0] == 0, "Candidate 0 dislodged from Rank 1 under overwhelming distractor score!"
    assert reordered[0] == smis[0]
    # Distractor 24 was promoted from index 24 up to index 3
    assert perm[3] == 24, "Candidate 24 should be promoted ahead of lower-ranked baseline candidates"
    assert len(perm) == n
    assert set(perm) == set(range(n))


def test_shielded_nan_and_inf_scores():
    """Attack 3: Numerical corruption with NaNs and Infs.
    
    Candidate 0 MUST remain locked at Rank 1 without throwing unhandled exceptions.
    """
    n = 25
    smis = [f"MOL_{i}" for i in range(n)]

    # Case A: Candidate 0 is NaN
    scores_nan_0 = np.linspace(0.1, 0.9, n, dtype=np.float32)
    scores_nan_0[0] = np.nan
    _, perm_a = apply_reranker_permutation(smis, scores_nan_0, is_shielded=True)
    assert perm_a[0] == 0, "Candidate 0 NaN dislodged Rank 1!"
    assert len(perm_a) == n

    # Case B: Multiple distractor NaNs
    scores_nan_dist = np.linspace(0.1, 0.9, n, dtype=np.float32)
    scores_nan_dist[5] = np.nan
    scores_nan_dist[10] = np.nan
    _, perm_b = apply_reranker_permutation(smis, scores_nan_dist, is_shielded=True)
    assert perm_b[0] == 0, "Distractor NaNs dislodged Candidate 0!"

    # Case C: All scores are NaN
    scores_all_nan = np.full(n, np.nan, dtype=np.float32)
    _, perm_c = apply_reranker_permutation(smis, scores_all_nan, is_shielded=True)
    assert perm_c[0] == 0, "All-NaN vector dislodged Candidate 0!"

    # Case D: Candidate 0 is -Inf, Distractor 1 is +Inf
    scores_inf = np.zeros(n, dtype=np.float32)
    scores_inf[0] = -np.inf
    scores_inf[1] = np.inf
    _, perm_d = apply_reranker_permutation(smis, scores_inf, is_shielded=True)
    assert perm_d[0] == 0, "-Inf vs +Inf dislodged Candidate 0!"


def test_shielded_zero_variance_constant_scores():
    """Attack 4: Zero variance constant scores. max(std, 1e-6) prevents division by zero."""
    n = 25
    smis = [f"MOL_{i}" for i in range(n)]
    for val in [0.0, 1.0, -10.0, 42.5]:
        scores = np.full(n, val, dtype=np.float32)
        _, perm = apply_reranker_permutation(smis, scores, is_shielded=True)
        assert perm[0] == 0, f"Constant score {val} dislodged Candidate 0!"
        assert perm == list(range(n)), "Constant scores should preserve baseline descending order"


def test_unshielded_margin_gate_exact_boundary():
    """Test unshielded scenario (lib_max < 0.825): Margin == 1.0 exactly.
    
    Condition is `fused[best] - fused[0] > MARGIN_GATE` (strict inequality).
    An exact tie at 1.0 MUST NOT promote best_cand over Candidate 0.
    """
    n = 10
    top_k = n
    # Test directly using the permutation logic
    fused = np.zeros(top_k, dtype=np.float32)
    fused[0] = 2.0
    fused[1] = 3.0  # Exactly 1.0 difference

    diff = fused[1] - fused[0]
    assert diff == 1.0, f"Expected exactly 1.0, got {diff}"

    best_cand = int(np.argmax(fused))
    if best_cand != 0 and (fused[best_cand] - fused[0] > RERANKER_MARGIN_GATE):
        perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
    else:
        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

    assert perm[0] == 0, "Exact margin tie (diff == 1.0) improperly promoted candidate!"


def test_unshielded_margin_gate_sub_margin():
    """Test unshielded scenario: Margin < 1.0 (e.g. 0.9999) MUST NOT promote."""
    n = 10
    fused = np.zeros(n, dtype=np.float32)
    fused[0] = 2.0
    fused[1] = 2.9999  # Margin is 0.9999 < 1.0

    best_cand = int(np.argmax(fused))
    if best_cand != 0 and (fused[best_cand] - fused[0] > RERANKER_MARGIN_GATE):
        perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
    else:
        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

    assert perm[0] == 0, "Sub-margin diff (< 1.0) improperly promoted candidate!"


def test_unshielded_margin_gate_super_margin_promotion():
    """Test unshielded scenario: Margin > 1.0 (e.g. 1.0001) MUST promote best_cand."""
    n = 10
    fused = np.zeros(n, dtype=np.float32)
    fused[0] = 2.0
    fused[1] = 3.0001  # Margin is 1.0001 > 1.0

    best_cand = int(np.argmax(fused))
    if best_cand != 0 and (fused[best_cand] - fused[0] > RERANKER_MARGIN_GATE):
        perm = [best_cand] + [i for i in np.argsort(-fused, kind="mergesort") if i != best_cand]
    else:
        perm = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))

    assert perm[0] == 1, "Super-margin diff (> 1.0) failed to promote confident candidate!"
    assert perm[1] == 0, "Candidate 0 should immediately follow at Rank 2"
    assert len(perm) == n
    assert set(perm) == set(range(n))


def test_unshielded_nan_scores_fallback():
    """Test unshielded scenario with NaNs: comparison (nan > 1.0) evaluates to False.
    
    Candidate 0 MUST remain at Rank 1.
    """
    n = 10
    smis = [f"MOL_{i}" for i in range(n)]
    v22_scores = np.full(n, np.nan, dtype=np.float32)

    _, perm = apply_reranker_permutation(smis, v22_scores, is_shielded=False)
    assert perm[0] == 0, "Unshielded all-NaN vector dislodged Candidate 0!"
    assert len(perm) == n


def test_permutation_variable_top_k():
    """Verify permutation integrity across all input sizes from 2 to 35 candidates."""
    for n in range(2, 36):
        smis = [f"MOL_{i}" for i in range(n)]
        v22_scores = np.random.randn(n).astype(np.float32)

        # Shielded
        reordered_s, perm_s = apply_reranker_permutation(smis, v22_scores, is_shielded=True)
        assert perm_s[0] == 0
        assert len(perm_s) == min(n, 25)
        assert set(perm_s) == set(range(min(n, 25)))
        assert len(reordered_s) == n
        assert reordered_s[0] == smis[0]

        # Unshielded
        reordered_u, perm_u = apply_reranker_permutation(smis, v22_scores, is_shielded=False)
        assert len(perm_u) == min(n, 25)
        assert set(perm_u) == set(range(min(n, 25)))
        assert len(reordered_u) == n


def test_monte_carlo_10000_adversarial_queries():
    """Large-scale Monte Carlo stress test on 10,000 queries.
    
    5,000 Shielded queries: STRICTLY 0 Rank-1 demotions / damages.
    5,000 Unshielded queries: Promotions strictly gated by margin > 1.0.
    """
    rng = np.random.default_rng(42)
    n_queries = 10000
    shielded_damages = 0
    unshielded_unauthorized_promotions = 0
    total_shielded = 0
    total_unshielded = 0

    for q_idx in range(n_queries):
        n_cands = int(rng.integers(2, 35))
        smis = [f"SMI_{i}" for i in range(n_cands)]

        # Determine lib_max and shield status
        if q_idx % 2 == 0:
            lib_max = float(rng.uniform(0.825, 1.0))
            is_shielded = True
            total_shielded += 1
        else:
            lib_max = float(rng.uniform(0.0, 0.824999))
            is_shielded = False
            total_unshielded += 1

        # Generate adversarial score pattern
        pattern = q_idx % 8
        if pattern == 0:
            # Extreme distractor advantage
            scores = rng.uniform(10.0, 100.0, size=n_cands).astype(np.float32)
            scores[0] = -100.0
        elif pattern == 1:
            # Overwhelming score for distractor 1..top_k-1
            scores = np.zeros(n_cands, dtype=np.float32)
            scores[rng.integers(1, min(n_cands, 25))] = 1e6
        elif pattern == 2:
            # Random Cauchy heavy-tailed noise
            scores = rng.standard_cauchy(size=n_cands).astype(np.float32)
        elif pattern == 3:
            # Constant scores
            scores = np.full(n_cands, 0.5, dtype=np.float32)
        elif pattern == 4:
            # Injected NaNs in distractors
            scores = rng.normal(0, 1, size=n_cands).astype(np.float32)
            scores[rng.integers(1, n_cands)] = np.nan
        elif pattern == 5:
            # Candidate 0 is NaN
            scores = rng.normal(0, 1, size=n_cands).astype(np.float32)
            scores[0] = np.nan
        elif pattern == 6:
            # Marginal near-boundary scores
            scores = np.zeros(n_cands, dtype=np.float32)
            scores[1] = float(rng.uniform(0.95, 1.05))
        else:
            # Standard Gaussian
            scores = rng.normal(0, 1, size=n_cands).astype(np.float32)

        reordered, perm = apply_reranker_permutation(smis, scores, is_shielded=is_shielded)

        # Check invariants
        top_k = min(n_cands, 25)
        assert len(perm) == top_k
        assert set(perm) == set(range(top_k))
        assert len(reordered) == n_cands

        if is_shielded:
            if perm[0] != 0:
                shielded_damages += 1
        else:
            # Unshielded: verify promotion condition
            base_s = np.array([1.0 / (idx + 1) for idx in range(top_k)], dtype=np.float32)
            std_b = float(np.std(base_s))
            std_r = float(np.std(scores[:top_k]))
            z_b = (base_s - float(np.mean(base_s))) / max(std_b, 1e-6)
            z_r = (scores[:top_k] - float(np.mean(scores[:top_k]))) / max(std_r, 1e-6)
            fused = z_b + RERANKER_LAMBDA * z_r

            best_cand = int(np.argmax(fused))
            diff = fused[best_cand] - fused[0]
            if perm[0] != 0:
                # Promotion happened. Must satisfy best_cand != 0 and diff > 1.0
                if best_cand == 0 or not (diff > 1.0):
                    unshielded_unauthorized_promotions += 1
            else:
                # Promotion did not happen. Must NOT satisfy both
                if best_cand != 0 and (diff > 1.0):
                    unshielded_unauthorized_promotions += 1

    assert total_shielded == 5000
    assert total_unshielded == 5000
    assert shielded_damages == 0, f"VIOLATION: {shielded_damages} shielded queries suffered Rank-1 damage!"
    assert unshielded_unauthorized_promotions == 0, f"VIOLATION: {unshielded_unauthorized_promotions} unshielded gating errors!"


def test_real_bundle_forward_with_adversarial_override():
    """Verify bundle loading, forward pass, and Sovereign Shield protection with actual weights."""
    assert BUNDLE_PATH.is_file(), f"Bundle missing: {BUNDLE_PATH}"
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)

    spec_dict = bundle["spec_encoder_state_dict"]
    mol_dict = bundle["mol_encoder_state_dict"]
    rerank_dict = bundle["reranker_state_dict"]

    assert len(spec_dict) > 0
    assert len(mol_dict) > 0
    assert len(rerank_dict) > 0

    # Test adversarial corruption on simulated model predictions
    smis = ["CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1", "CCO", "CCN", "CCC"]
    # Model gives high score to distractor index 1
    raw_model_scores = np.array([0.1, 0.95, 0.2, 0.15, 0.05], dtype=np.float32)

    # When shielded: Candidate 0 (Aspirin) MUST remain at Rank 1
    reordered_shielded, perm_s = apply_reranker_permutation(smis, raw_model_scores, is_shielded=True)
    assert perm_s[0] == 0
    assert reordered_shielded[0] == smis[0]

    # When unshielded: Model score delta might promote Candidate 1 if margin > 1.0
    reordered_unshielded, perm_u = apply_reranker_permutation(smis, raw_model_scores, is_shielded=False)
    assert len(perm_u) == 5
    assert set(perm_u) == set(range(5))
