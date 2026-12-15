"""Unit tests for CASMI 2026 Apex SOTA v136 - v140 Suite (Nov 26 UTC)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

KERNELS = [
    ("v136", "kernels/04_strong_private_0.355_to_0.359/kaggle_v136_kernel", "casmi26-apex-sota-v136-vt509-e180x11.ipynb", "abhishek6545/casmi26-apex-sota-v136-vt509-e180x11"),
    ("v137", "kernels/04_strong_private_0.355_to_0.359/kaggle_v137_kernel", "casmi26-apex-sota-v137-vt509-aprior-smax.ipynb", "abhishek6545/casmi26-apex-sota-v137-vt509-aprior-smax"),
    ("v138", "kernels/04_strong_private_0.355_to_0.359/kaggle_v138_kernel", "casmi26-apex-sota-v138-vt509-npf-c125.ipynb", "abhishek6545/casmi26-apex-sota-v138-vt509-npf-c125"),
    ("v139", "kernels/04_strong_private_0.355_to_0.359/kaggle_v139_kernel", "casmi26-apex-sota-v139-vt509-axv-npf.ipynb", "abhishek6545/casmi26-apex-sota-v139-vt509-axv-npf"),
    ("v140", "kernels/05_baseline_private_0.290_to_0.354/kaggle_v140_kernel", "casmi26-apex-sota-v140-ozertuu-gold-apex.ipynb", "abhishek6545/casmi26-apex-sota-v140-ozertuu-gold-apex"),
]


@pytest.mark.parametrize("kid,kdir,kfile,kslug", KERNELS)
def test_kernel_files_and_metadata(kid, kdir, kfile, kslug):
    p_dir = ROOT / kdir
    assert p_dir.is_dir(), f"Kernel dir {kdir} missing"

    nb_path = p_dir / kfile
    assert nb_path.is_file(), f"Notebook {kfile} missing"
    assert nb_path.stat().st_size < 1_045_000, f"{kfile} exceeds safe 1MiB margin: {nb_path.stat().st_size}"

    meta_path = p_dir / "kernel-metadata.json"
    assert meta_path.is_file(), f"kernel-metadata.json missing in {kdir}"

    meta = json.load(open(meta_path, encoding="utf-8"))
    assert meta["id"] == kslug
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert meta["code_file"] == kfile
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]
    assert "ishankarnick/casmi26-vt0" in meta["dataset_sources"]
    assert "ishankarnick/casmi26-vtlp" in meta["dataset_sources"]
    assert "ishankarnick/casmi-scorer-x1full" in meta["dataset_sources"]
    assert "bgunshui/casmi26-scorer-v2-model" in meta["dataset_sources"]


@pytest.mark.parametrize("kid,kdir,kfile,kslug", KERNELS)
def test_notebook_syntax_and_components(kid, kdir, kfile, kslug):
    nb_path = ROOT / kdir / kfile
    nb = json.load(open(nb_path, encoding="utf-8"))

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 20, f"Too few code cells in {kid}"

    for i, c in enumerate(code_cells):
        src = "".join(c.get("source", []))
        try:
            ast.parse(src)
        except SyntaxError as e:
            pytest.fail(f"SyntaxError in {kid} code cell {i}: {e}")

    all_text = "".join("".join(c.get("source", [])) for c in code_cells)
    assert "casmi26-vt0" in all_text
    assert "_EX_COMMON_MIN = 2" in all_text, f"E180X 1.1 missing in {kid}"
    assert "_EX_SOLO_A" in all_text, f"E180X 1.1 solo check missing in {kid}"
    assert "npx_train" in all_text, f"NPX missing in {kid}"

    if kid in ("v137", "v140"):
        assert "_e270_smax_promotion" in all_text, f"E270 missing in {kid}"
    if kid in ("v138", "v139"):
        assert "npf_train" in all_text, f"NPF missing in {kid}"
    if kid == "v139":
        assert "_axv_merge" in all_text, f"AXV missing in {kid}"
    if kid == "v140":
        assert "_dual_mode_mass_sync" in all_text, f"Dual-mode mass sync missing in {kid}"
