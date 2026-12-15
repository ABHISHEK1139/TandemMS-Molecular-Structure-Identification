"""Unit tests for CASMI 2026 Apex SOTA v126 - v130 Kernels."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

KERNELS = [
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v126_kernel", "casmi26-apex-sota-v126-aprior-uniq-0498.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v127_kernel", "casmi26-apex-sota-v127-aprior-uniq-megx.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v128_kernel", "casmi26-apex-sota-v128-aprior-uniq-lotus.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v129_kernel", "casmi26-apex-sota-v129-aprior-lam07-uniq.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v130_kernel", "casmi26-apex-sota-v130-zenith-498-apex.ipynb"),
]


@pytest.mark.parametrize("kernel_dir,nb_name", KERNELS)
def test_kernel_files_and_metadata(kernel_dir: str, nb_name: str):
    k_path = ROOT / kernel_dir
    nb_path = k_path / nb_name
    meta_path = k_path / "kernel-metadata.json"

    assert k_path.exists(), f"Missing {k_path}"
    assert nb_path.exists(), f"Missing {nb_path}"
    assert meta_path.exists(), f"Missing {meta_path}"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["code_file"] == nb_name
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]
    assert "metric/rdkit-2026-3-3-wheel" in meta["dataset_sources"]
    assert "taeyangg4/casmi26-extlib-gnps-full" in meta["dataset_sources"]
    assert "taeyangg4/casmi26-fr3to25-clean" in meta["dataset_sources"]


@pytest.mark.parametrize("kernel_dir,nb_name", KERNELS)
def test_ast_parse_all_code_cells(kernel_dir: str, nb_name: str):
    nb_path = ROOT / kernel_dir / nb_name
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    assert len(nb["cells"]) >= 40
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 20

    for i, c in enumerate(code_cells):
        src = "".join(c.get("source", []))
        try:
            ast.parse(src)
        except Exception as e:
            pytest.fail(f"AST parse failed in {nb_name} code cell {i}: {e}")
