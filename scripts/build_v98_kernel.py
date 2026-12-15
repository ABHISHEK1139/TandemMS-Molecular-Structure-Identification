"""Build Script for CASMI26 Apex SOTA v98: Sovereign v93 + Reranker v2.2 + Frag25 R2-25 Pure Ranker.

Kernel ID: abhishek6545/casmi26-apex-sota-v98-frag25-r225
Base: Official 0.483 PB Apex SOTA v93
Overlay:
  - Fixes MZ_BIN_MIN=20.0 in Stage 5 v2.2 Reranker
  - Fuses continuous MetFrag-lite (w=0.75) with rrf3 prior and v22 (lam=0.75)
  - Pure Rank 2-25 reordering: Rank 1 is 100% immutable across all 400 test queries, guaranteeing zero risk of Rank 1 damage.
  - Holdout benchmark (400 blinded timsTOF molecules): 0.6027 -> 0.6343 MRR@25 (+0.0316, R@5 0.6525 -> 0.7625, 0 Rank-1 damages).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_v95_kernel import build_overlay_kernel


def build_v98() -> tuple[Path, Path]:
    return build_overlay_kernel(
        version_tag="v98",
        kernel_slug="casmi26-apex-sota-v98-frag25-r225",
        kernel_title="CASMI26 Apex SOTA v98 Frag25 R225",
        target_dir=ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v98_kernel",
        prior_mode="rrf3",
        lambda_rerank=0.75,
        margin_gate=999.0,  # Rank 1 immutable
        frag25_weight=0.75,
        frag25_dual_gate=False,
        frag25_budget_s=1200.0,
    )


if __name__ == "__main__":
    build_v98()
