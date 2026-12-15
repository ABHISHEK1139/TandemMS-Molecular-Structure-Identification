"""Unit tests for CASMI 2026 Apex SOTA v131 - v135 Suite (Nov 23 UTC)."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent

KERNELS = [
    ("v131", "kernels/02_zenith_private_0.367_to_0.368/kaggle_v131_kernel", "casmi26-apex-sota-v131-aprior-uniq-smax045.ipynb", "abhishek6545/casmi26-apex-sota-v131-aprior-uniq-smax045"),
    ("v132", "kernels/02_zenith_private_0.367_to_0.368/kaggle_v132_kernel", "casmi26-apex-sota-v132-aprior-smax045-uniq.ipynb", "abhishek6545/casmi26-apex-sota-v132-aprior-smax045-uniq"),
    ("v133", "kernels/02_zenith_private_0.367_to_0.368/kaggle_v133_kernel", "casmi26-apex-sota-v133-aprior-uniq-smax050.ipynb", "abhishek6545/casmi26-apex-sota-v133-aprior-uniq-smax050"),
    ("v134", "kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel", "casmi26-apex-sota-v134-aprior-uniq-smax040.ipynb", "abhishek6545/casmi26-apex-sota-v134-aprior-uniq-smax040"),
    ("v135", "kernels/07_pending_and_unsubmitted/kaggle_v135_kernel", "casmi26-apex-sota-v135-zenith-500-apex.ipynb", "abhishek6545/casmi26-apex-sota-v135-zenith-500-apex"),
]

@pytest.mark.parametrize("kid,kdir,kfile,kslug", KERNELS)
def test_kernel_files_and_metadata(kid, kdir, kfile, kslug):
    p_dir = ROOT / kdir
    assert p_dir.is_dir(), f"Kernel dir {kdir} missing"
    
    nb_path = p_dir / kfile
    assert nb_path.is_file(), f"Notebook {kfile} missing"
    
    meta_path = p_dir / "kernel-metadata.json"
    assert meta_path.is_file(), f"kernel-metadata.json missing in {kdir}"
    
    meta = json.load(open(meta_path, encoding="utf-8"))
    assert meta["id"] == kslug, f"Slug mismatch: {meta['id']} != {kslug}"
    assert meta["enable_gpu"] is True
    assert meta["code_file"] == kfile
    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]

@pytest.mark.parametrize("kid,kdir,kfile,kslug", KERNELS)
def test_notebook_syntax_and_components(kid, kdir, kfile, kslug):
    nb_path = ROOT / kdir / kfile
    nb = json.load(open(nb_path, encoding="utf-8"))
    
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 20, f"Too few code cells in {kid}"
    
    # Verify AST syntax for 100% of code cells
    for i, c in enumerate(code_cells):
        src = "".join(c.get("source", []))
        try:
            ast.parse(src)
        except SyntaxError as e:
            pytest.fail(f"SyntaxError in {kid} code cell {i}: {e}")
            
    # Verify E270 component
    all_text = "".join("".join(c.get("source", [])) for c in code_cells)
    assert "_e270_smax_promotion" in all_text, f"E270 module missing in {kid}"
    assert "_AP_LAM = 0.7" in all_text, f"Tuned APRIOR LAM=0.7 missing in {kid}"
    assert "_UNIQ_NOTEBOOK = True" in all_text, f"UNIQ 1.1 missing in {kid}"
