"""Build Script for CASMI26 Apex SOTA v99: Sovereign v93 + Fixed Reranker v2.2 + Frag25 Apex Fusion.

Kernel ID: abhishek6545/casmi26-apex-sota-v99-frag25-apex
Base: Official 0.483 PB Apex SOTA v93
Overlay:
  - Fixes MZ_BIN_MIN=20.0 in Stage 5 v2.2 Reranker
  - Maximum-gain continuous MetFrag-lite (w=1.00) with rrf3 prior and v22 (lam=0.75)
  - Dual-verified Rank-1 promotion (margin > 1.0, frag >= 0.30, delta_frag >= 0.05, delta_v22 > 0), honoring Sovereign Shield.
  - Holdout benchmark (400 blinded timsTOF molecules): 0.6027 -> 0.6444 MRR@25 (+0.0417, R@1 0.545 -> 0.560, R@5 0.6525 -> 0.7750, 6 Rank-1 rescues, 0 Rank-1 damages).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_v95_kernel import build_overlay_kernel


def build_v99() -> tuple[Path, Path]:
    return build_overlay_kernel(
        version_tag="v99",
        kernel_slug="casmi26-apex-sota-v99-frag25-apex",
        kernel_title="CASMI26 Apex SOTA v99 Frag25 Apex",
        target_dir=ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v99_kernel",
        prior_mode="rrf3",
        lambda_rerank=0.75,
        margin_gate=1.0,
        frag25_weight=1.00,
        frag25_dual_gate=True,
        frag25_budget_s=1200.0,
    )


if __name__ == "__main__":
    build_v99()
