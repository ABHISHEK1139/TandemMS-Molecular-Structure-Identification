"""Build Script for CASMI26 Apex SOTA v97: Sovereign v93 + Fixed Reranker v2.2 + Orthogonal Frag25 Fusion.

Kernel ID: abhishek6545/casmi26-apex-sota-v97-frag25-v22
Base: Official 0.483 PB Apex SOTA v93
Overlay:
  - Fixes MZ_BIN_MIN=20.0 in Stage 5 v2.2 Reranker (v95/v96 had -10.0 Da offset)
  - Fuses continuous MetFrag-lite (`frag_rescore.py`, `w=0.75`) with `rrf3` prior and `v22` (`lam=0.75`)
  - Dual-verified Rank-1 promotion (`margin > 1.0`, `frag >= 0.30`, `frag - frag0 >= 0.05`, `v22 > v22_0`),
    strictly honoring Sovereign Match Shield protection.
  - Holdout benchmark (400 blinded timsTOF molecules): 0.6027 -> 0.6364 MRR@25 (+0.0337, R@5 0.6525 -> 0.7650,
    3 Rank-1 rescues, 0 Rank-1 damages).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_v95_kernel import build_overlay_kernel


def build_v97() -> tuple[Path, Path]:
    return build_overlay_kernel(
        version_tag="v97",
        kernel_slug="casmi26-apex-sota-v97-frag25-v22",
        kernel_title="CASMI26 Apex SOTA v97 Frag25 v22",
        target_dir=ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v97_kernel",
        prior_mode="rrf3",
        lambda_rerank=0.75,
        margin_gate=1.0,
        frag25_weight=0.75,
        frag25_dual_gate=True,
        frag25_budget_s=1200.0,
    )


if __name__ == "__main__":
    build_v97()
