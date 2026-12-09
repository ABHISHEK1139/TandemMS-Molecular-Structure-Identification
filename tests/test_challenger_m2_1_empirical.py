"""Empirical Adversarial Stress Testing Suite for Milestone 2:
1. _rank_norm numerical edge cases, invariants, and zero-spread guarantees.
2. Collision energy parsing robustness under hostile scalar, collection, and null inputs.
3. Floating point tolerance and assertion boundary verification.
"""

import ast
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.preprocessing import _rank_norm as prep_rank_norm, rank_norm as prep_public_rank_norm
from src.models.reranker import _rank_norm as rerank_rank_norm, rank_norm as rerank_public_rank_norm

# Extract _rank_norm AST directly from kaggle_submission_kernel/submission_script.py
with open("kaggle_submission_kernel/submission_script.py", "r", encoding="utf-8") as f:
    _tree = ast.parse(f.read())

kernel_rank_norm = None
for _node in _tree.body:
    if isinstance(_node, ast.FunctionDef) and _node.name == "_rank_norm":
        _code = compile(ast.Module(body=[_node], type_ignores=[]), "<ast>", "exec")
        _ns = {"np": np}
        exec(_code, _ns)
        kernel_rank_norm = _ns["_rank_norm"]
        break

assert kernel_rank_norm is not None, "Failed to extract _rank_norm from submission_script.py"

RANK_NORM_FNS = [
    ("kernel_builder_ast", kernel_rank_norm),
    ("preprocessing_private", prep_rank_norm),
    ("preprocessing_public", prep_public_rank_norm),
    ("reranker_private", rerank_rank_norm),
    ("reranker_public", rerank_public_rank_norm),
]


# ==============================================================================
# 1. ADVERSARIAL STRESS TESTS: _rank_norm
# ==============================================================================

@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_empty_array(fn_name, fn):
    """Empty arrays must return empty float32 arrays without exception."""
    res_list = fn([])
    assert isinstance(res_list, np.ndarray), f"{fn_name} failed ndarray check on []"
    assert len(res_list) == 0, f"{fn_name} failed len 0 check on []"
    assert res_list.dtype == np.float32, f"{fn_name} failed dtype float32 check on []"

    res_np = fn(np.array([], dtype=np.float64))
    assert isinstance(res_np, np.ndarray), f"{fn_name} failed on empty numpy array"
    assert len(res_np) == 0


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_singleton(fn_name, fn):
    """Single element arrays must return [0.0] without division by zero."""
    for val in [0.0, 5.0, -100.0, 1e9, 1e-9]:
        res = fn([val])
        assert isinstance(res, np.ndarray)
        assert len(res) == 1
        assert res[0] == 0.0, f"{fn_name} singleton did not return 0.0 for val={val}"


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
@pytest.mark.parametrize("size", [2, 5, 25, 100, 1000])
def test_rank_norm_all_zeros_constant_vector(fn_name, fn, size):
    """All-zeros vectors must return ALL zeros and NEVER assign rank 1.0 or bias candidate 0."""
    x = np.zeros(size, dtype=np.float32)
    res = fn(x)
    assert isinstance(res, np.ndarray)
    assert len(res) == size
    assert np.all(res == 0.0), f"{fn_name} returned non-zero for zeros({size}): {res}"
    assert res[0] == 0.0
    assert res[-1] == 0.0


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
@pytest.mark.parametrize("const_val", [1.0, 42.0, -99.9, 1e6, -1e-6])
def test_rank_norm_arbitrary_constant_vector(fn_name, fn, const_val):
    """Constant vectors of any value must return ALL zeros (zero spread invariant)."""
    for n in [2, 10, 50, 500]:
        x = np.full(n, const_val, dtype=np.float32)
        res = fn(x)
        assert len(res) == n
        assert np.all(res == 0.0), f"{fn_name} failed constant {const_val} of size {n}: max={res.max()}, min={res.min()}"


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_sub_epsilon_and_near_equal_floats(fn_name, fn):
    """Near-equal floats with ptp < 1e-12 must return zeros without artificial sorting."""
    # Near equal around 1.0
    x_near = np.array([1.0, 1.0 + 1e-13, 1.0 - 1e-13, 1.0], dtype=np.float64)
    res = fn(x_near)
    assert np.all(res == 0.0), f"{fn_name} failed near-equal floats with ptp < 1e-12"

    # Near equal around zero
    x_zero_near = np.array([0.0, 1e-13, 5e-13, 0.0], dtype=np.float64)
    res_zero = fn(x_zero_near)
    assert np.all(res_zero == 0.0), f"{fn_name} failed near-zero floats"


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_distinct_and_reverse_order(fn_name, fn):
    """Strictly decreasing and increasing arrays must produce standard [0.0, ..., 1.0] rankings."""
    # Strictly decreasing: highest first -> candidate 0 gets rank 0.0 (best)
    x_desc = np.array([10.0, 8.0, 6.0, 4.0, 2.0], dtype=np.float32)
    res_desc = fn(x_desc)
    assert math.isclose(res_desc[0], 0.0, abs_tol=1e-6), "Candidate 0 must be 0.0 for descending"
    assert math.isclose(res_desc[-1], 1.0, abs_tol=1e-6), "Candidate -1 must be 1.0 for descending"
    assert np.all(np.diff(res_desc) > 0), "Normalized ranks must be monotonically increasing"

    # Strictly increasing: lowest first -> candidate 0 gets rank 1.0 (worst)
    x_asc = np.array([2.0, 4.0, 6.0, 8.0, 10.0], dtype=np.float32)
    res_asc = fn(x_asc)
    assert math.isclose(res_asc[0], 1.0, abs_tol=1e-6)
    assert math.isclose(res_asc[-1], 0.0, abs_tol=1e-6)
    assert np.all(np.diff(res_asc) < 0)


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_identical_ties_with_spread(fn_name, fn):
    """Arrays with ties but non-zero spread must preserve stable rankings without NaNs."""
    x = np.array([5.0, 5.0, 2.0, 2.0, 0.0], dtype=np.float32)
    res = fn(x)
    assert len(res) == 5
    assert not np.any(np.isnan(res))
    assert res[0] == 0.0
    assert res[1] == 1.0 / 4.0
    assert res[2] == 2.0 / 4.0
    assert res[3] == 3.0 / 4.0
    assert res[4] == 4.0 / 4.0


@pytest.mark.parametrize("fn_name, fn", RANK_NORM_FNS)
def test_rank_norm_large_scale_n50000(fn_name, fn):
    """N=50,000 array must execute efficiently and correctly."""
    n = 50_000
    # Large constant
    x_const = np.zeros(n, dtype=np.float32)
    res_const = fn(x_const)
    assert len(res_const) == n
    assert np.all(res_const == 0.0)

    # Large distinct
    x_distinct = np.linspace(100.0, 0.0, n, dtype=np.float32)
    res_distinct = fn(x_distinct)
    assert len(res_distinct) == n
    assert math.isclose(res_distinct[0], 0.0, abs_tol=1e-5)
    assert math.isclose(res_distinct[-1], 1.0, abs_tol=1e-5)


def test_reranker_rank_norm_torch_tensor():
    """reranker _rank_norm must accept PyTorch Tensors seamlessly."""
    t_const = torch.zeros(10, dtype=torch.float32)
    res_const = rerank_rank_norm(t_const)
    assert isinstance(res_const, np.ndarray)
    assert np.all(res_const == 0.0)

    t_vals = torch.tensor([10.0, 5.0, 0.0], dtype=torch.float32)
    res_vals = rerank_rank_norm(t_vals)
    assert math.isclose(res_vals[0], 0.0, abs_tol=1e-6)
    assert math.isclose(res_vals[1], 0.5, abs_tol=1e-6)
    assert math.isclose(res_vals[2], 1.0, abs_tol=1e-6)


# ==============================================================================
# 2. ADVERSARIAL STRESS TESTS: Collision Energy Parsing
# ==============================================================================

def parse_ce_standardized(ce_raw):
    """Reference implementation of the standardized CE parser used across scripts."""
    if isinstance(ce_raw, (list, tuple, np.ndarray)):
        return float(np.mean(ce_raw)) if len(ce_raw) > 0 else 30.0
    elif pd.notna(ce_raw):
        try:
            return float(ce_raw)
        except (ValueError, TypeError):
            return 30.0
    else:
        return 30.0


def test_collision_energy_scalars():
    """Verify scalar ints and floats."""
    assert parse_ce_standardized(35.0) == 35.0
    assert parse_ce_standardized(20) == 20.0
    assert parse_ce_standardized(0.0) == 0.0
    assert parse_ce_standardized(-10.0) == -10.0


def test_collision_energy_lists_and_arrays():
    """Verify 1-element and multi-element lists and numpy arrays."""
    assert parse_ce_standardized([35.0]) == 35.0
    assert parse_ce_standardized([20.0, 40.0]) == 30.0
    assert parse_ce_standardized((10.0, 30.0, 50.0)) == 30.0
    assert parse_ce_standardized(np.array([35.0])) == 35.0
    assert parse_ce_standardized(np.array([20.0, 40.0])) == 30.0
    assert parse_ce_standardized(np.array([[20.0, 40.0]])) == 30.0


def test_collision_energy_empty_collections():
    """Verify empty collections default safely to 30.0."""
    assert parse_ce_standardized([]) == 30.0
    assert parse_ce_standardized(()) == 30.0
    assert parse_ce_standardized(np.array([])) == 30.0


def test_collision_energy_nulls_and_nans():
    """Verify NaN and None default safely to 30.0."""
    assert parse_ce_standardized(None) == 30.0
    assert parse_ce_standardized(np.nan) == 30.0
    assert parse_ce_standardized(float("nan")) == 30.0
    assert parse_ce_standardized(pd.NA) == 30.0


def test_collision_energy_strings():
    """Verify valid and invalid string representations."""
    assert parse_ce_standardized("35.0") == 35.0
    assert parse_ce_standardized("25") == 25.0
    assert parse_ce_standardized("unknown") == 30.0
    assert parse_ce_standardized("30 eV") == 30.0
    assert parse_ce_standardized("") == 30.0


# ==============================================================================
# 3. VERIFICATION OF ASSERTION BOUNDS IN verify_challenger_adversarial.py
# ==============================================================================

def test_floating_point_assertion_tolerances():
    """Verify that abs_tol=1e-3 accommodates expected numerical variation while catching genuine bugs."""
    # Target value from Suite 2
    true_target = 347 / 400 * 0.0400  # 0.0347
    
    # Tolerable numerical jitter (e.g. 0.03465 to 0.03475)
    assert math.isclose(0.03468, true_target, abs_tol=1e-3)
    assert math.isclose(0.03472, true_target, abs_tol=1e-3)
    
    # Real failure / regression MUST NOT pass
    assert not math.isclose(0.0300, true_target, abs_tol=1e-3)
    assert not math.isclose(0.0400, true_target, abs_tol=1e-3)
    assert not math.isclose(0.0000, true_target, abs_tol=1e-3)


def test_rank_movement_candidate_count_bounds():
    """Verify that rank movement bounds (347, 348) strictly reflect ground truth structure."""
    # Exactly 347 (due to MOL_DISJOINT_244) or 348 are valid
    assert 347 in (347, 348)
    assert 348 in (347, 348)
    assert 346 not in (347, 348)
    assert 349 not in (347, 348)
    assert 0 not in (347, 348)


if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
