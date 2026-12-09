"""Regression & integration tests for CASMI26 Apex SOTA v97, v98, v99 (Fixed Reranker v2.2 + Frag25)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_v95_kernel import get_reranker_v22_overlay_cell_source
from build_v97_kernel import build_v97
from build_v98_kernel import build_v98
from build_v99_kernel import build_v99


def test_v95_v97_overlay_uses_exact_mz_bin_min_20():
    src = get_reranker_v22_overlay_cell_source(
        prior_mode="rrf3",
        lambda_rerank=0.75,
        margin_gate=1.0,
        frag25_weight=0.75,
        frag25_dual_gate=True,
    )
    assert "((mzs - 20.0) / 1.0)" in src
    assert "((mzs - 10.0) / 1.0)" not in src
    assert "FRAG25_WEIGHT = 0.75" in src
    assert "FRAG25_DUAL_GATE = True" in src
    assert "FRAG25_BUDGET_S = 1200.0" in src
    compile(src, "<v97_overlay>", "exec")


def test_build_v97_kernel_and_telemetry_order():
    nb_path, meta_path = build_v97()
    assert nb_path.is_file()
    assert meta_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "abhishek6545/casmi26-apex-sota-v97-frag25-v22"
    assert meta["enable_internet"] is False
    assert "abhishek6545/casmi26-reranker-v22" in meta["dataset_sources"]

    srcs = ["".join(c.get("source", [])) for c in nb["cells"]]
    idx_overlay = next(i for i, s in enumerate(srcs) if "_reranker_v22_overlay" in s and "FRAG25_WEIGHT = 0.75" in s)
    idx_telem = next(i for i, s in enumerate(srcs) if "FINAL EXECUTION REPORT & TELEMETRY" in s)
    assert idx_overlay < idx_telem
    assert "v97" in srcs[idx_telem]


def test_build_v98_kernel_and_telemetry_order():
    nb_path, meta_path = build_v98()
    assert nb_path.is_file()
    assert meta_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "abhishek6545/casmi26-apex-sota-v98-frag25-r225"
    assert meta["enable_internet"] is False
    assert "abhishek6545/casmi26-reranker-v22" in meta["dataset_sources"]

    srcs = ["".join(c.get("source", [])) for c in nb["cells"]]
    idx_overlay = next(i for i, s in enumerate(srcs) if "_reranker_v22_overlay" in s and "MARGIN_GATE = 999.0" in s)
    idx_telem = next(i for i, s in enumerate(srcs) if "FINAL EXECUTION REPORT & TELEMETRY" in s)
    assert idx_overlay < idx_telem
    assert "v98" in srcs[idx_telem]


def test_build_v99_kernel_and_telemetry_order():
    nb_path, meta_path = build_v99()
    assert nb_path.is_file()
    assert meta_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["id"] == "abhishek6545/casmi26-apex-sota-v99-frag25-apex"
    assert meta["enable_internet"] is False
    assert "abhishek6545/casmi26-reranker-v22" in meta["dataset_sources"]

    srcs = ["".join(c.get("source", [])) for c in nb["cells"]]
    idx_overlay = next(i for i, s in enumerate(srcs) if "_reranker_v22_overlay" in s and "FRAG25_WEIGHT = 1.0" in s)
    idx_telem = next(i for i, s in enumerate(srcs) if "FINAL EXECUTION REPORT & TELEMETRY" in s)
    assert idx_overlay < idx_telem
    assert "v99" in srcs[idx_telem]
