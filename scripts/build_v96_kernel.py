"""Build Script for CASMI26 Apex SOTA v96: Sovereign v93 + TimsTOF Reranker v2.2 (RRF-3 Calibrated).

Kernel ID: abhishek6545/casmi26-apex-sota-v96-rrf3-rerank
Base: Official 0.483 PB Apex SOTA v93
Overlay: Stage 5 v2.2 Cross-Modal Listwise Reranker with sweep-optimal policy:
    prior_mode="rrf3", lambda_rerank=0.75, margin_gate=1.0
    (Verified on 400-molecule blinded timsTOF holdout: 0.6027 -> 0.6074, delta=+0.0047, 0 Rank-1 damages)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from build_v95_kernel import build_overlay_kernel


def build_v96() -> tuple[Path, Path]:
    return build_overlay_kernel(
        version_tag="v96",
        kernel_slug="casmi26-apex-sota-v96-rrf3-rerank",
        kernel_title="CASMI26 Apex SOTA v96 RRF3 Rerank",
        target_dir=ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v96_kernel",
        prior_mode="rrf3",
        lambda_rerank=0.75,
        margin_gate=1.0,
    )


if __name__ == "__main__":
    build_v96()
