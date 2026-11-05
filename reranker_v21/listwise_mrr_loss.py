"""Listwise MRR loss for the CASMI26 cross-encoder reranker (v2.1).

Why this exists
---------------
`scripts/train_stage5_v2.py` trains CrossModalRerankerV2 on hard-negative
triplets with a *pairwise margin loss* only. Pairwise loss teaches the model
"truth beats this decoy", but the competition metric is MRR@25 over a ranked
list of same-formula candidates: what matters is the truth's *rank inside its
group*, not any single pairwise comparison. This module adds the missing
listwise objective.

Method: differentiable soft-rank MRR surrogate
---------------------------------------------
Hard ranks are not differentiable, so for each group we compute a soft rank
for the truth candidate t::

    rank_soft(t) = 1 + sum_{j valid, j != t} sigmoid((s_j - s_t) / tau)

and optimise::

    loss = mean over groups of (1 - 1 / rank_soft(t))

When the truth is already top, rank_soft -> 1 and the loss -> 0. When the truth
is buried, rank_soft -> group size and the loss -> 1 - 1/G. The temperature
`tau` controls sharpness: smaller tau makes soft ranks closer to hard ranks
but gives sparser gradients. Tune tau on the holdout only, never on Kaggle.

This is a *surrogate*: report the exact MRR (see `exact_mrr`) alongside it
during validation. A falling surrogate with a flat exact MRR means tau is
mis-scaled, not that the model improved.

Relation to the existing v2 training
------------------------------------
Keep the pairwise margin loss as an auxiliary term if desired, but select
checkpoints on holdout *listwise* MRR (exact), not on pairwise accuracy.
Phase 4.2 lesson: validate on the ranker's actual top confusions from the
timsTOF ordering holdout, never on random decoys.

Usage (training step, one batch of same-formula groups, padded to width G)::

    loss = soft_rank_mrr_loss(scores, truth_idx, mask=mask, tau=0.1)
    loss.backward()

where ``scores`` is (B, G), ``truth_idx`` is (B,) with the position of the
truth inside each group, and ``mask`` is (B, G) bool (True = real candidate).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_rank_mrr_loss(
    scores: torch.Tensor,
    truth_idx: torch.Tensor,
    mask: torch.Tensor | None = None,
    tau: float = 0.1,
    k: int = 25,
) -> torch.Tensor:
    """Mean (1 - soft MRR) over a batch of candidate groups.

    Args:
        scores: (B, G) candidate scores for one group per row (same-formula
            groups; one truth per group).
        truth_idx: (B,) index of the truth candidate within each group.
        mask: optional (B, G) bool; True marks real candidates, False marks
            padding. Padding never contributes to any soft rank.
        tau: sigmoid temperature for soft ranks (see module docstring).
        k: MRR cutoff. Groups where the soft rank exceeds k are treated as
            misses: their contribution is 1 - 0 = 1. Implemented by clamping
            the soft reciprocal rank to zero once soft rank > k. In practice
            k=25 matches the competition metric; the soft version only
            matters for groups near the cutoff.

    Returns:
        Scalar mean loss over the batch.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be (B, G), got {tuple(scores.shape)}")
    batch, width = scores.shape
    if truth_idx.shape != (batch,):
        raise ValueError(f"truth_idx must be ({batch},), got {tuple(truth_idx.shape)}")

    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    if mask.shape != scores.shape:
        raise ValueError(f"mask must match scores shape {tuple(scores.shape)}")

    truth_scores = scores.gather(1, truth_idx.unsqueeze(1))  # (B, 1)
    # (B, G): how much each candidate outscores the truth, in tau units.
    diff = (scores - truth_scores) / tau
    sig = torch.sigmoid(diff) * mask.to(scores.dtype)
    # Exclude the truth's self term (sigmoid(0) = 0.5) from its own rank.
    sig.scatter_(1, truth_idx.unsqueeze(1), 0.0)
    soft_rank = 1.0 + sig.sum(dim=1)  # (B,)
    soft_reciprocal = torch.where(
        soft_rank <= float(k),
        1.0 / soft_rank,
        torch.zeros_like(soft_rank),
    )
    return (1.0 - soft_reciprocal).mean()


@torch.no_grad()
def exact_mrr(
    scores: torch.Tensor,
    truth_idx: torch.Tensor,
    mask: torch.Tensor | None = None,
    k: int = 25,
) -> float:
    """Exact MRR@k over a batch of groups (evaluation metric, not a loss).

    Rank uses the count of strictly-greater scores (optimistic tie handling:
    tied candidates do not push the truth down). A truth ranked below k, or a
    group with no valid truth position, contributes 0.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be (B, G), got {tuple(scores.shape)}")
    batch, _ = scores.shape
    if mask is None:
        mask = torch.ones_like(scores, dtype=torch.bool)
    truth_scores = scores.gather(1, truth_idx.unsqueeze(1))
    greater = ((scores > truth_scores) & mask).sum(dim=1).to(torch.float64)
    # If the truth position itself is masked out, the group is a miss.
    truth_valid = mask.gather(1, truth_idx.unsqueeze(1)).squeeze(1)
    rank = greater + 1.0
    recip = torch.where(
        (rank <= float(k)) & truth_valid,
        1.0 / rank,
        torch.zeros_like(rank),
    )
    return float(recip.mean().item())


def combined_reranker_loss(
    scores: torch.Tensor,
    truth_idx: torch.Tensor,
    mask: torch.Tensor | None = None,
    tau: float = 0.1,
    k: int = 25,
    margin_weight: float = 0.0,
    margin: float = 0.1,
) -> torch.Tensor:
    """Listwise MRR loss, optionally plus the v2 pairwise margin term.

    The margin term averages, over valid decoys, relu(margin - (s_truth -
    s_decoy)). It exists only for continuity with v2 training; default weight
    is 0 (pure listwise). If enabled, keep it small so the listwise term
    dominates checkpoint selection.
    """
    loss = soft_rank_mrr_loss(scores, truth_idx, mask=mask, tau=tau, k=k)
    if margin_weight > 0.0:
        if mask is None:
            mask = torch.ones_like(scores, dtype=torch.bool)
        truth_scores = scores.gather(1, truth_idx.unsqueeze(1))
        decoy_mask = mask.clone()
        decoy_mask.scatter_(1, truth_idx.unsqueeze(1), False)
        gaps = truth_scores - scores  # (B, G); want >= margin
        hinge = F.relu(margin - gaps) * decoy_mask.to(scores.dtype)
        denom = decoy_mask.sum(dim=1).clamp(min=1).to(scores.dtype)
        loss = loss + margin_weight * (hinge.sum(dim=1) / denom).mean()
    return loss
