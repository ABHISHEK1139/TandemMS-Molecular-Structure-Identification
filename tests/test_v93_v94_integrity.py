"""Integrity and Invariant Tests for Apex SOTA v93 and v94 Kernels."""
import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

def test_v93_kernel_structure_and_ast():
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v93_kernel" / "casmi26-apex-sota-v93-extlib-rescue.ipynb"
    assert nb_path.is_file(), "v93 notebook missing"
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    assert len(nb['cells']) == 31, f"Expected 31 cells, got {len(nb['cells'])}"
    for idx, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'code':
            src = ''.join(cell.get('source', []))
            ast.parse(src, filename=f"v93_cell_{idx}")

def test_v94_kernel_structure_and_ast():
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v94_kernel" / "casmi26-apex-sota-v94-frontier-apex.ipynb"
    assert nb_path.is_file(), "v94 notebook missing"
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    assert len(nb['cells']) == 31, f"Expected 31 cells, got {len(nb['cells'])}"
    for idx, cell in enumerate(nb['cells']):
        if cell.get('cell_type') == 'code':
            src = ''.join(cell.get('source', []))
            ast.parse(src, filename=f"v94_cell_{idx}")

def test_v93_v94_silver_tier_abolished():
    for v in ["v93", "v94"]:
        kdir = next(ROOT.glob(f"kernels/*/kaggle_{v}_kernel"), ROOT / "kernels/05_baseline_private_0.290_to_0.354" / f"kaggle_{v}_kernel")
        nb_path = kdir / ("casmi26-apex-sota-v93-extlib-rescue.ipynb" if v == "v93" else "casmi26-apex-sota-v94-frontier-apex.ipynb")
        with open(nb_path, encoding='utf-8') as f:
            nb = json.load(f)
        c23 = ''.join(nb['cells'][23]['source'])
        assert "TAU_SILVER" not in c23, f"{v} has TAU_SILVER"
        assert "K_SILVER" not in c23, f"{v} has K_SILVER"
        assert "[smis[0], match_smi]" not in c23, f"{v} has rank-2 insertion"

def test_v93_v94_peak_filter_and_tau():
    for v in ["v93", "v94"]:
        kdir = next(ROOT.glob(f"kernels/*/kaggle_{v}_kernel"), ROOT / "kernels/05_baseline_private_0.290_to_0.354" / f"kaggle_{v}_kernel")
        nb_path = kdir / ("casmi26-apex-sota-v93-extlib-rescue.ipynb" if v == "v93" else "casmi26-apex-sota-v94-frontier-apex.ipynb")
        with open(nb_path, encoding='utf-8') as f:
            nb = json.load(f)
        c23 = ''.join(nb['cells'][23]['source'])
        assert "K_PEAKS = 10" in c23, f"{v} does not enforce K_PEAKS = 10"
        assert "TAU_GOLD = 0.78" in c23, f"{v} does not set TAU_GOLD = 0.78"
        assert "LIB_TAU = 0.825" in c23, f"{v} does not set LIB_TAU = 0.825"

def test_v93_v94_clean_adducts():
    for v in ["v93", "v94"]:
        kdir = next(ROOT.glob(f"kernels/*/kaggle_{v}_kernel"), ROOT / "kernels/05_baseline_private_0.290_to_0.354" / f"kaggle_{v}_kernel")
        nb_path = kdir / ("casmi26-apex-sota-v93-extlib-rescue.ipynb" if v == "v93" else "casmi26-apex-sota-v94-frontier-apex.ipynb")
        with open(nb_path, encoding='utf-8') as f:
            nb = json.load(f)
        c19 = ''.join(nb['cells'][19]['source'])
        for banned in ["[M+HCOO]-", "[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"]:
            assert banned not in c19, f"{v} contains unverified adduct {banned}"

def test_v94_spectral_coherence_elements():
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v94_kernel" / "casmi26-apex-sota-v94-frontier-apex.ipynb"
    with open(nb_path, encoding='utf-8') as f:
        nb = json.load(f)
    c23 = ''.join(nb['cells'][23]['source'])
    assert "1.5e-6" in c23, "v94 lacks -1.5 ppm precursor centering"
    assert "repro_peaks" in c23, "v94 lacks multi-CE diagnostic peak boost"
    assert "TautomerEnumerator" in c23, "v94 lacks tautomer canonical deduplication"
