"""MS2Query-Style Multi-Spectrum Analog Consensus Engine.

Literature Reference:
de Jonge et al., Nature Communications (2023). "MS2Query: reliable and scalable
mass spectrometry-based analogue search using multiple chemically similar library molecules."

Upgrades single max-analog retrieval to a multi-analog consensus representation:
1. Multi-neighbor score aggregation: top-1 (max), top-5 mean, top-10 mean, top-20 mean.
2. Distributional variance: spread of supporting analog evidence.
3. Query-level relative margins: diff-to-max analog score across candidate pool.
4. Chemical neighbor consensus: Tanimoto-weighted structural agreement among top analogs.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class AnalogConsensusFeatures:
    """Consensus features for an entire candidate pool of size N_cands."""
    best_score: np.ndarray        # shape: (N_cands,)
    top5_mean: np.ndarray         # shape: (N_cands,)
    top10_mean: np.ndarray        # shape: (N_cands,)
    top20_mean: np.ndarray        # shape: (N_cands,)
    variance: np.ndarray          # shape: (N_cands,)
    margin_to_max: np.ndarray     # shape: (N_cands,) - diff from max across pool
    supporting_count: np.ndarray  # shape: (N_cands,) - count of analogs with score >= threshold
    chemical_consensus: np.ndarray# shape: (N_cands,) - weighted consensus across top analogs


def compute_analog_consensus_pool(
    cand_pool_fps: np.ndarray,          # shape: (N_cands, 256) uint8 bitsets
    popcount_lut: np.ndarray,           # shape: (256,) uint8 lookup table
    retrieved_analog_fps: np.ndarray,   # shape: (N_analogs, 256) uint8 bitsets
    retrieved_analog_weights: np.ndarray,# shape: (N_analogs,) float32 weights
    threshold: float = 0.15,
) -> AnalogConsensusFeatures:
    """Fast vectorized computation of multi-analog consensus across all pool candidates.
    
    Args:
        cand_pool_fps: Binary bitset fingerprints for candidate pool.
        popcount_lut: 256-element byte popcount lookup table.
        retrieved_analog_fps: Binary fingerprints of top retrieved library analogs.
        retrieved_analog_weights: Spectral weights w_a = (shift_sim^2) * CE_weight * Mass_weight.
        threshold: Minimum score threshold to consider an analog active.
        
    Returns:
        AnalogConsensusFeatures with vectors of shape (N_cands,).
    """
    n_cands = cand_pool_fps.shape[0]
    n_analogs = retrieved_analog_fps.shape[0]

    if n_cands == 0:
        empty = np.zeros(0, dtype=np.float32)
        return AnalogConsensusFeatures(empty, empty, empty, empty, empty, empty, empty, empty)

    if n_analogs == 0:
        zeros = np.zeros(n_cands, dtype=np.float32)
        return AnalogConsensusFeatures(zeros, zeros, zeros, zeros, zeros, zeros, zeros, zeros)

    # 1. Precompute bit counts
    c_counts = popcount_lut[cand_pool_fps].sum(axis=-1)  # (N_cands,)
    a_counts = popcount_lut[retrieved_analog_fps].sum(axis=-1)  # (N_analogs,)

    # 2. Compute Tanimoto matrix between candidates and analogs: shape (N_cands, N_analogs)
    # Using block matrix multiplication or vectorized bitwise AND
    # Since N_analogs <= 80 (top analogs) and N_cands <= 800, this is small (800 x 80 = 64,000 pairs)
    all_scores = np.zeros((n_cands, n_analogs), dtype=np.float32)

    for a_idx in range(n_analogs):
        w = retrieved_analog_weights[a_idx]
        if w <= 0.0:
            continue
        a_fp = retrieved_analog_fps[a_idx]
        # Bitwise AND across candidates
        inter = np.bitwise_and(cand_pool_fps, a_fp)
        inter_c = popcount_lut[inter].sum(axis=-1)
        union_c = c_counts + a_counts[a_idx] - inter_c
        tan = np.where(union_c > 0, inter_c / union_c, 0.0).astype(np.float32)
        all_scores[:, a_idx] = tan * w

    # 3. Sort analog scores per candidate in descending order
    # shape: (N_cands, N_analogs)
    sorted_scores = np.sort(all_scores, axis=1)[:, ::-1]

    # 4. Extract MS2Query consensus features
    best_score = sorted_scores[:, 0]
    
    k5 = min(5, n_analogs)
    top5_mean = np.mean(sorted_scores[:, :k5], axis=1)
    
    k10 = min(10, n_analogs)
    top10_mean = np.mean(sorted_scores[:, :k10], axis=1)
    
    k20 = min(20, n_analogs)
    top20_mean = np.mean(sorted_scores[:, :k20], axis=1)
    
    # Variance across non-zero scores (or top 20)
    variance = np.var(sorted_scores[:, :k20], axis=1)

    # Margin relative to pool maximum
    pool_max = float(np.max(best_score)) if n_cands > 0 else 0.0
    margin_to_max = best_score - pool_max

    # Count of supporting analogs above threshold
    supporting_count = np.sum(all_scores >= threshold, axis=1).astype(np.float32)

    # Chemical neighbor consensus:
    # Weighted average Tanimoto to the top analogs
    sum_w = float(np.sum(retrieved_analog_weights))
    if sum_w > 1e-6:
        chemical_consensus = np.sum(all_scores, axis=1) / sum_w
    else:
        chemical_consensus = np.zeros(n_cands, dtype=np.float32)

    return AnalogConsensusFeatures(
        best_score=best_score.astype(np.float32),
        top5_mean=top5_mean.astype(np.float32),
        top10_mean=top10_mean.astype(np.float32),
        top20_mean=top20_mean.astype(np.float32),
        variance=variance.astype(np.float32),
        margin_to_max=margin_to_max.astype(np.float32),
        supporting_count=supporting_count.astype(np.float32),
        chemical_consensus=chemical_consensus.astype(np.float32),
    )
