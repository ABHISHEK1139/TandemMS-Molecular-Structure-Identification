"""Empirical Challenger Test Suite for Milestone 1: Kernel Packaging Workflow Integrity."""
import ast
import json
import subprocess
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILDER_SCRIPT = ROOT / "scripts" / "build_sota_submission_kernel.py"
KERNEL_DIR = ROOT / "kaggle_submission_kernel"
SUBMISSION_SCRIPT = KERNEL_DIR / "submission_script.py"
METADATA_FILE = KERNEL_DIR / "kernel-metadata.json"
CANONICAL_PY = r"C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe"


def test_builder_execution():
    """Verify scripts/build_sota_submission_kernel.py runs cleanly with return code 0."""
    assert BUILDER_SCRIPT.is_file(), f"Builder script missing: {BUILDER_SCRIPT}"
    proc = subprocess.run(
        [CANONICAL_PY, str(BUILDER_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Builder failed with code {proc.returncode}:\n{proc.stderr}"
    assert "AST validation passed cleanly" in proc.stdout
    assert "Packaged kernel successfully" in proc.stdout


def test_submission_script_existence_and_size():
    """Verify generated submission_script.py exists and has expected size (>50KB)."""
    assert SUBMISSION_SCRIPT.is_file(), f"Generated script missing: {SUBMISSION_SCRIPT}"
    size_bytes = SUBMISSION_SCRIPT.stat().st_size
    assert size_bytes > 50_000, f"submission_script.py unexpectedly small: {size_bytes} bytes"


def test_submission_script_ast_and_bytecode():
    """Verify submission_script.py parses cleanly into an AST and compiles to bytecode."""
    content = SUBMISSION_SCRIPT.read_text(encoding="utf-8")
    parsed_ast = ast.parse(content, filename="submission_script.py")
    assert isinstance(parsed_ast, ast.Module)
    # Compile to bytecode to catch any late syntax/encoding errors
    code_obj = compile(content, filename="submission_script.py", mode="exec")
    assert code_obj is not None


def test_submission_script_top_level_imports():
    """Verify all top-level imports in submission_script.py are standard or container-expected."""
    content = SUBMISSION_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(content)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_modules.add(node.module.split(".")[0])

    expected_modules = {
        "glob", "json", "math", "multiprocessing", "numba", "numpy",
        "os", "pandas", "pickle", "pyarrow", "rdkit", "sklearn",
        "subprocess", "sys", "time", "torch", "traceback"
    }
    # All imported modules should be in expected set
    for mod in imported_modules:
        assert mod in expected_modules, f"Unexpected module import: {mod}"


def test_submission_script_critical_invariants():
    """Stress-test critical competition invariants and safeguards in submission_script.py."""
    content = SUBMISSION_SCRIPT.read_text(encoding="utf-8")

    # 1. Residual rule must stay abolished (reverted experiments guarded)
    assert "W_FPNET_RESIDUAL   = 0.00" in content
    assert "W_MS2DEEP_RESIDUAL = 0.00" in content

    # 2. Model feature architecture
    assert "N_FEAT = 31" in content

    # 3. Geometry parameters match AGENTS.md contract
    assert "PPM_OFFSET   = 1.4" in content
    assert "PPM_WIN      = 8.5" in content
    assert "PPM_FALLBACK = 30.0" in content
    assert "DIRECT_SEARCH_PPM = 20.0" in content

    # 4. Neural FPNet architecture & adduct list
    assert 'ADDUCT_LIST = ["' in content
    assert '"[M+H]+"' in content
    assert '"[M-H]-"' in content
    assert "ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}" in content

    # 5. Output format and assertions
    assert "submission.to_csv('submission.csv', index=False)" in content
    assert "assert len(submission) == len(sample_sub)" in content
    assert "assert submission.molecule_id.duplicated().sum() == 0" in content
    assert "assert submission.smiles.isnull().sum() == 0" in content
    assert "assert submission.smiles.str.split(';').map(len).max() <= 25" in content


def test_kernel_metadata_integrity():
    """Verify kernel-metadata.json schema, dataset sources, and settings."""
    assert METADATA_FILE.is_file(), f"Missing metadata file: {METADATA_FILE}"
    meta = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    assert meta["id"] == "abhishek6545/casmi26-sota-meta-ranker"
    assert meta["code_file"] == "submission_script.py"
    assert meta["kernel_type"] == "script"
    assert meta["language"] == "python"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False

    required_datasets = [
        "abhishek6545/casmi26-stage6-candidates",
        "abhishek6545/casmi26-v25-phase3-gbdt",
        "abhishek6545/casmi26-ms2deepscore",
        "abhishek6545/casmi26-coverage-pubchemlite",
        "prvsiyan/coconut-casmi26-candidates",
        "prvsiyan/casmi26-fp-models-v6",
        "prvsiyan/casmi26-ranker-features",
        "prvsiyan/chebi-lipidmaps-casmi26",
        "aidensong123/casmi26-offline-rdkit-2026033",
    ]
    for ds in required_datasets:
        assert ds in meta["dataset_sources"], f"Missing dataset source: {ds}"

    assert "enveda-CASMI26-molecule-id-mass-spectra" in meta["competition_sources"]


def test_builder_determinism():
    """Verify repeated builds produce bitwise identical submission_script.py and metadata."""
    script_before = SUBMISSION_SCRIPT.read_bytes()
    meta_before = METADATA_FILE.read_bytes()

    # Re-run builder
    proc = subprocess.run(
        [CANONICAL_PY, str(BUILDER_SCRIPT)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    script_after = SUBMISSION_SCRIPT.read_bytes()
    meta_after = METADATA_FILE.read_bytes()

    assert script_before == script_after, "Builder produced non-deterministic submission_script.py"
    assert meta_before == meta_after, "Builder produced non-deterministic kernel-metadata.json"
