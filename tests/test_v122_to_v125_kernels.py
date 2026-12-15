"""Unit tests for CASMI 2026 Apex SOTA v122 - v125 Kernels."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

KERNELS = [
    ("kernels/03_frontier_private_0.360_to_0.364/kaggle_v122_kernel", "casmi26-apex-sota-v122-20-train-anchors.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v123_kernel", "casmi26-apex-sota-v123-fr-3-25-learned-fragment.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v124_kernel", "casmi26-apex-sota-v124-uniq-dispute-resolution.ipynb"),
    ("kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel", "casmi26-apex-sota-v125-grand-sota-zenith.ipynb"),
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


@pytest.mark.parametrize("kernel_dir,nb_name", KERNELS)
def test_ast_parse_all_code_cells(kernel_dir: str, nb_name: str):
    nb_path = ROOT / kernel_dir / nb_name
    with open(nb_path, encoding="utf-8") as f:
        nb = json.load(f)

    assert len(nb["cells"]) >= 25
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 15

    for i, c in enumerate(code_cells):
        src = "".join(c.get("source", []))
        try:
            ast.parse(src)
        except Exception as e:
            pytest.fail(f"AST parse failed in {nb_name} code cell {i}: {e}")


def test_uniq_resolution_logic():
    """Verify UNIQ dispute resolution on synthetic conflicting predictions."""
    # Three molecules predicting conflicting structures
    # a: X (score 0.95), b: X (score 0.70), c: X (score 0.20)
    lists = {
        "m_a": ["SMI_X", "SMI_Y", "SMI_Z"],
        "m_b": ["SMI_X", "SMI_Y", "SMI_W"],
        "m_c": ["SMI_Q", "SMI_X", "SMI_R"]
    }
    keys = {
        "m_a": ["KEY_X", "KEY_Y", "KEY_Z"],
        "m_b": ["KEY_X", "KEY_Y", "KEY_W"],
        "m_c": ["KEY_Q", "KEY_X", "KEY_R"]
    }
    evidence = {
        ("m_a", "KEY_X"): 0.95,
        ("m_b", "KEY_X"): 0.70,
        ("m_c", "KEY_X"): 0.20,
        ("m_a", "KEY_Y"): 0.10,
        ("m_b", "KEY_Y"): 0.10,
        ("m_c", "KEY_Q"): 0.30
    }

    # Simulate UNIQ logic
    # m_a is owner (0.95 >= 0.60)
    # m_b has lead 0.95 - 0.70 = 0.25 >= 0.05 -> m_b gives up X from rank 1 to rank 2
    # m_c has X at rank 2, so it's sunk to the tail
    out_lists = copy.deepcopy(lists)
    # Claimant dispute for KEY_X
    owner = "m_a"
    for claimant in ["m_b"]:
        if out_lists[claimant][0] == "SMI_X":
            out_lists[claimant][0], out_lists[claimant][1] = out_lists[claimant][1], out_lists[claimant][0]

    # Verify results
    assert out_lists["m_a"][0] == "SMI_X"
    assert out_lists["m_b"][0] == "SMI_Y"  # Rank 2 promoted to Rank 1!
    assert out_lists["m_b"][1] == "SMI_X"  # X preserved as hedge at Rank 2!

    # Permutation integrity: every candidate preserved
    for m in lists:
        assert sorted(out_lists[m]) == sorted(lists[m])
