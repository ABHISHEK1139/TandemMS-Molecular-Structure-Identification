"""Adversarial challenger stress testing for Milestone 2 bug fixes (Challenger 2).

Verifies:
1. Permutation invariance, symmetry, monotonicity, and range bounds on _rank_norm.
2. Python 3.12 AST compilation, bytecode generation, and undefined globals audit
   on kaggle_submission_kernel/submission_script.py.
3. Test suite discovery, warning cleanliness, and non-duplicate execution on
   tests/test_adversarial_challenger_gate1.py.
"""
import ast
import builtins
import importlib.util
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PY_CANONICAL = sys.executable

# Import _rank_norm implementations from all modules
from src.core.preprocessing import _rank_norm as core_rank_norm
from src.models.reranker import _rank_norm as reranker_rank_norm

# Also dynamically load from kaggle_submission_kernel/submission_script.py
if str(ROOT / "kaggle_submission_kernel") not in sys.path:
    sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))
import submission_script as sub_kernel


# ==============================================================================
# 1. Permutation Invariance & Boundary Stress Testing on _rank_norm
# ==============================================================================

@pytest.mark.parametrize("rank_fn", [core_rank_norm, reranker_rank_norm, sub_kernel._rank_norm])
def test_rank_norm_constant_vectors_symmetry_and_zero_bias(rank_fn):
    """Verify that equal-score candidates are treated symmetrically with zero index bias."""
    rng = np.random.default_rng(42)
    sizes = [0, 1, 2, 3, 5, 10, 50, 100, 500]
    constant_values = [0.0, 1.0, -50.0, 1e-15, 1e6, -1e7]

    for n in sizes:
        for c in constant_values:
            x = np.full(n, c, dtype=np.float32)
            res = rank_fn(x)
            assert len(res) == n
            assert res.dtype == np.float32 or res.dtype == np.float64
            # Must return exactly zero for all elements when spread is zero
            if n > 0:
                assert np.all(res == 0.0), f"Constant vector {c} of len {n} did not return 0.0: {res}"

            # Permutation test on constant vector: shuffling must yield identical zero array
            if n > 1:
                perm = rng.permutation(n)
                x_perm = x[perm]
                res_perm = rank_fn(x_perm)
                np.testing.assert_array_equal(res_perm, res)
                # Verify symmetry: mean rank of any subset equals mean rank of the whole
                assert np.mean(res_perm) == 0.0
                assert np.max(res_perm) == 0.0
                assert np.min(res_perm) == 0.0


@pytest.mark.parametrize("rank_fn", [core_rank_norm, reranker_rank_norm, sub_kernel._rank_norm])
def test_rank_norm_monotonicity_and_range_bounds(rank_fn):
    """Verify that strictly increasing/decreasing inputs preserve ordering and range bounds [0.0, 1.0]."""
    for n in [2, 3, 5, 20, 100]:
        # Case A: strictly increasing inputs [0, 1, ..., n-1]
        x_inc = np.arange(n, dtype=np.float32)
        res_inc = rank_fn(x_inc)
        # Highest value should get rank 0.0 (top rank), lowest should get rank 1.0
        assert res_inc[-1] == 0.0, f"Highest value at index {n-1} must have rank 0.0, got {res_inc[-1]}"
        assert res_inc[0] == 1.0, f"Lowest value at index 0 must have rank 1.0, got {res_inc[0]}"
        assert np.all(np.diff(res_inc) < 0.0), "Normalized ranks must be strictly decreasing for increasing inputs"
        assert np.min(res_inc) >= 0.0
        assert np.max(res_inc) <= 1.0

        # Case B: strictly decreasing inputs [n-1, n-2, ..., 0]
        x_dec = np.arange(n, dtype=np.float32)[::-1]
        res_dec = rank_fn(x_dec)
        assert res_dec[0] == 0.0, f"Highest value at index 0 must have rank 0.0, got {res_dec[0]}"
        assert res_dec[-1] == 1.0, f"Lowest value at index {n-1} must have rank 1.0, got {res_dec[-1]}"
        assert np.all(np.diff(res_dec) > 0.0), "Normalized ranks must be strictly increasing for decreasing inputs"
        assert np.min(res_dec) >= 0.0
        assert np.max(res_dec) <= 1.0


@pytest.mark.parametrize("rank_fn", [core_rank_norm, reranker_rank_norm, sub_kernel._rank_norm])
def test_rank_norm_permutation_equivariance_on_distinct_inputs(rank_fn):
    """Verify that for distinct inputs, permuting the input permutes the output identically."""
    rng = np.random.default_rng(2026)
    for n in [5, 25, 100]:
        x = rng.standard_normal(n).astype(np.float32)
        # Ensure distinct values
        while len(np.unique(x)) < n:
            x = rng.standard_normal(n).astype(np.float32)

        base_ranks = rank_fn(x)

        # Test 10 distinct random permutations
        for _ in range(10):
            perm = rng.permutation(n)
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(n)

            x_perm = x[perm]
            ranks_perm = rank_fn(x_perm)

            # Invariance property: permuting x then un-permuting output must match original output
            unpermuted_ranks = ranks_perm[inv_perm]
            np.testing.assert_allclose(
                unpermuted_ranks, base_ranks, atol=1e-6,
                err_msg=f"Permutation equivariance violated for size {n}"
            )


@pytest.mark.parametrize("rank_fn", [core_rank_norm, reranker_rank_norm, sub_kernel._rank_norm])
def test_rank_norm_subnormal_and_extreme_spread(rank_fn):
    """Stress test boundary numerical conditions: ptp threshold, tiny spread, and large spread."""
    # ptp just under 1e-12 threshold
    x_sub_thresh = np.array([1.0, 1.0 + 5e-13, 1.0 - 4e-13], dtype=np.float32)
    res_sub = rank_fn(x_sub_thresh)
    np.testing.assert_array_equal(res_sub, np.zeros(3, dtype=np.float32))

    # ptp well above 1e-12 threshold
    x_above_thresh = np.array([1.0, 1.0 + 1e-5, 1.0 - 1e-5], dtype=np.float32)
    res_above = rank_fn(x_above_thresh)
    assert res_above[1] == 0.0  # highest value
    assert res_above[2] == 1.0  # lowest value
    assert res_above[0] == 0.5  # middle value

    # Extremely large values
    x_large = np.array([0.0, 1e12, 2e12], dtype=np.float32)
    res_large = rank_fn(x_large)
    np.testing.assert_allclose(res_large, [1.0, 0.5, 0.0], atol=1e-5)


def test_rank_norm_implementation_cross_parity():
    """Verify that all _rank_norm implementations produce bit-identical results."""
    rng = np.random.default_rng(999)
    test_cases = [
        np.zeros(10, dtype=np.float32),
        np.ones(50, dtype=np.float32) * 42.5,
        np.arange(30, dtype=np.float32),
        rng.normal(size=64).astype(np.float32),
        np.array([10.0, 10.0, 5.0, 0.0], dtype=np.float32),
    ]
    for case in test_cases:
        r_core = core_rank_norm(case)
        r_reranker = reranker_rank_norm(case)
        r_kernel = sub_kernel._rank_norm(case)

        np.testing.assert_array_equal(r_core, r_reranker)
        np.testing.assert_array_equal(r_core, r_kernel)


# ==============================================================================
# 2. AST, Syntax, and Bytecode Compilation Stress on submission_script.py
# ==============================================================================

def test_submission_script_ast_clean_compile():
    """Verify AST tree compiles cleanly under Python 3.12 without syntax errors."""
    sub_path = ROOT / "kaggle_submission_kernel" / "submission_script.py"
    assert sub_path.exists(), f"Submission script missing at {sub_path}"

    with open(sub_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Parse AST
    parsed_ast = ast.parse(src, filename=str(sub_path))
    assert isinstance(parsed_ast, ast.Module), "Parsed AST is not an ast.Module"

    # Compile to bytecode
    code_obj = compile(parsed_ast, filename=str(sub_path), mode="exec")
    assert code_obj is not None, "Failed to compile AST to code object"


def test_submission_script_no_undefined_globals_in_functions():
    """AST visitor to audit functions for unresolvable global/builtin references."""
    sub_path = ROOT / "kaggle_submission_kernel" / "submission_script.py"
    with open(sub_path, "r", encoding="utf-8") as f:
        src = f.read()

    tree = ast.parse(src, filename=str(sub_path))

    # Collect top-level definitions
    toplevel_names = set(dir(builtins))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            toplevel_names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    toplevel_names.add(t.id)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for elt in t.elts:
                        if isinstance(elt, ast.Name):
                            toplevel_names.add(elt.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                toplevel_names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                toplevel_names.add(alias.asname or alias.name)

    # Specific whitelist for dynamically created / Kaggle env globals
    allowed_unresolved = {
        "__file__", "__name__", "submission_script",
    }

    # Verify key critical functions have all names resolved
    target_functions = ["_rank_norm", "_z", "assemble_features", "build_features"]
    found_functions = 0

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_functions:
            found_functions += 1
            # Gather local args and definitions
            local_names = set(arg.arg for arg in node.args.args)
            for subnode in ast.walk(node):
                if isinstance(subnode, ast.Name) and isinstance(subnode.ctx, ast.Store):
                    local_names.add(subnode.id)
            for subnode in ast.walk(node):
                if isinstance(subnode, ast.Name) and isinstance(subnode.ctx, ast.Load):
                    name = subnode.id
                    assert (
                        name in local_names
                        or name in toplevel_names
                        or name in allowed_unresolved
                    ), f"Undefined name '{name}' in function '{node.name}' at line {subnode.lineno}"

    assert found_functions >= 3, f"Expected at least 3 target functions audited, found {found_functions}"


# ==============================================================================
# 3. Test Suite Discovery & Warning Cleanliness
# ==============================================================================

def test_test_suite_discovery_cleanliness():
    """Verify test_adversarial_challenger_gate1.py discovery produces 3 items and zero warnings."""
    target_test = ROOT / "tests" / "test_adversarial_challenger_gate1.py"
    assert target_test.exists()

    cmd = [
        PY_CANONICAL,
        "-m", "pytest",
        "--collect-only", "-q", "-o", "addopts=", "-c", "pytest.ini", "--rootdir", ".",
        "--confcutdir", "tests", "--import-mode", "importlib",
        "-p", "no:cacheprovider",
        str(target_test),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"pytest --collect-only failed:\n{proc.stderr}\n{proc.stdout}"

    stdout = proc.stdout
    # Count collected tests (handle both Windows '\' and POSIX '/')
    test_lines = [
        l.strip() for l in stdout.splitlines()
        if "test_adversarial_challenger_gate1.py::" in l.replace("\\", "/")
    ]
    assert len(test_lines) == 3, f"Expected exactly 3 collected tests, found {len(test_lines)}: {test_lines}"

    # Confirm the 3 tests are the intended suite functions
    collected_names = [l.split("::")[-1].strip() for l in test_lines]
    expected_names = [
        "test_adversarial_suite_1_leakage",
        "test_adversarial_suite_2_factorization",
        "test_adversarial_suite_3_frontier_fleet",
    ]
    assert collected_names == expected_names, f"Unexpected test items: {collected_names}"

    # Verify no PytestReturnNotNoneWarning during collection
    assert "PytestReturnNotNoneWarning" not in proc.stderr
    assert "PytestReturnNotNoneWarning" not in stdout
    assert "warning" not in proc.stderr.lower()
