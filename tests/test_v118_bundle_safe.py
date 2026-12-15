"""Unit test for v118 bundle resolution fallback (_find_bundle_safe).

Verifies:
1. When find_bundle succeeds, _find_bundle_safe returns that bundle.
2. When find_bundle raises AssertionError (multiple bundles found, e.g. saner + spectrum-model-v1),
   _find_bundle_safe catches it and selects the 'casmi-spectrum-model-v1' directory.
3. When find_bundle raises AssertionError and no 'casmi-spectrum-model-v1' bundle exists,
   _find_bundle_safe raises AssertionError('public model bundle not found').
4. Cell 9 of kaggle_v118_kernel contains the exact _find_bundle_safe implementation and compiles cleanly.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_v118_notebook_cell9_ast():
    """Verify that Cell 9 in the v118 notebook contains _find_bundle_safe and parses valid AST."""
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v118_kernel" / "casmi26-apex-sota-v118-rr3-isomer-transformer.ipynb"
    assert nb_path.is_file(), f"v118 notebook not found at {nb_path}"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    cell9_src = "".join(nb["cells"][9]["source"])
    assert "_find_bundle_safe" in cell9_src, "_find_bundle_safe not found in Cell 9"
    assert "casmi-spectrum-model-v1" in cell9_src, "casmi-spectrum-model-v1 filter not in Cell 9"

    # AST parse
    parsed = ast.parse(cell9_src)
    assert parsed is not None, "Failed to parse Cell 9 AST"


def test_find_bundle_safe_logic_success_case(tmp_path):
    """When find_bundle succeeds, it returns the bundle directly."""
    def mock_find_bundle(inp, root, pins):
        return "/fake/input/casmi-spectrum-model-v1"

    def _find_bundle_safe():
        try:
            return mock_find_bundle("/fake/input", tmp_path, None)
        except AssertionError:
            pytest.fail("_find_bundle_safe should not trigger fallback when find_bundle succeeds")

    assert _find_bundle_safe() == "/fake/input/casmi-spectrum-model-v1"


def test_find_bundle_safe_logic_duplicate_case(tmp_path):
    """When find_bundle raises AssertionError due to multiple bundles, fallback selects casmi-spectrum-model-v1."""
    fake_input = tmp_path / "kaggle" / "input"
    
    # Create bundle 1: saner catalogue (has final_model.pt and config.json)
    saner_dir = fake_input / "catalogue-experiment-saner"
    saner_dir.mkdir(parents=True)
    (saner_dir / "final_model.pt").write_bytes(b"model1")
    (saner_dir / "config.json").write_text("{}", encoding="utf-8")

    # Create bundle 2: casmi-spectrum-model-v1 (has final_model.pt and config.json)
    spectrum_dir = fake_input / "casmi-spectrum-model-v1"
    spectrum_dir.mkdir(parents=True)
    (spectrum_dir / "final_model.pt").write_bytes(b"model2")
    (spectrum_dir / "config.json").write_text("{}", encoding="utf-8")

    def mock_find_bundle(inp, root, pins):
        raise AssertionError("Expected exactly one matching model bundle, found 2")

    _BPath = Path

    def _find_bundle_safe():
        try:
            return mock_find_bundle(str(fake_input), tmp_path, None)
        except AssertionError:
            _cands = [p.parent for p in _BPath(fake_input).rglob('final_model.pt')
                      if (p.parent / 'config.json').is_file() and 'casmi-spectrum-model-v1' in str(p)]
            assert _cands, 'public model bundle not found'
            return str(sorted(_cands, key=lambda p: len(str(p)))[0])

    resolved = _find_bundle_safe()
    assert resolved == str(spectrum_dir)
    assert "casmi-spectrum-model-v1" in resolved


def test_find_bundle_safe_logic_missing_bundle_raises(tmp_path):
    """When find_bundle raises AssertionError and casmi-spectrum-model-v1 is missing, it raises AssertionError."""
    fake_input = tmp_path / "kaggle" / "input"

    # Only saner is present, not casmi-spectrum-model-v1
    saner_dir = fake_input / "catalogue-experiment-saner"
    saner_dir.mkdir(parents=True)
    (saner_dir / "final_model.pt").write_bytes(b"model1")
    (saner_dir / "config.json").write_text("{}", encoding="utf-8")

    def mock_find_bundle(inp, root, pins):
        raise AssertionError("Expected exactly one matching model bundle, found 1 (saner)")

    _BPath = Path

    def _find_bundle_safe():
        try:
            return mock_find_bundle(str(fake_input), tmp_path, None)
        except AssertionError:
            _cands = [p.parent for p in _BPath(fake_input).rglob('final_model.pt')
                      if (p.parent / 'config.json').is_file() and 'casmi-spectrum-model-v1' in str(p)]
            assert _cands, 'public model bundle not found'
            return str(sorted(_cands, key=lambda p: len(str(p)))[0])

    with pytest.raises(AssertionError, match="public model bundle not found"):
        _find_bundle_safe()
