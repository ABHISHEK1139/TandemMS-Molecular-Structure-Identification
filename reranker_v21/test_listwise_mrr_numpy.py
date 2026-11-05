"""Numpy mirror validation for listwise_mrr_loss.py.

This VM has no torch, so the torch module itself cannot execute here. This
script re-implements the *same formulas* in numpy and checks the math:
soft-rank behaviour, exact-MRR cases, masking, monotonicity, and gradient
direction by finite differences. The torch module is additionally AST-parsed
for syntax. Torch execution validation happens on the PC / Kaggle, where
torch exists; if any check here fails, the torch module must not ship.

Run:  python3 test_listwise_mrr_numpy.py   (exit 0 = all checks pass)
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def soft_rank_mrr_loss(scores, truth_idx, mask=None, tau=0.1, k=25):
    """Numpy mirror of soft_rank_mrr_loss in listwise_mrr_loss.py."""
    scores = np.asarray(scores, dtype=np.float64)
    truth_idx = np.asarray(truth_idx, dtype=int)
    batch, _ = scores.shape
    if mask is None:
        mask = np.ones_like(scores, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    truth_scores = scores[np.arange(batch), truth_idx][:, None]
    sig = sigmoid((scores - truth_scores) / tau) * mask
    sig[np.arange(batch), truth_idx] = 0.0
    soft_rank = 1.0 + sig.sum(axis=1)
    soft_recip = np.where(soft_rank <= float(k), 1.0 / soft_rank, 0.0)
    return float(np.mean(1.0 - soft_recip))


def exact_mrr(scores, truth_idx, mask=None, k=25):
    """Numpy mirror of exact_mrr in listwise_mrr_loss.py."""
    scores = np.asarray(scores, dtype=np.float64)
    truth_idx = np.asarray(truth_idx, dtype=int)
    batch, _ = scores.shape
    if mask is None:
        mask = np.ones_like(scores, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    truth_scores = scores[np.arange(batch), truth_idx][:, None]
    greater = ((scores > truth_scores) & mask).sum(axis=1)
    truth_valid = mask[np.arange(batch), truth_idx]
    rank = greater + 1.0
    recip = np.where((rank <= float(k)) & truth_valid, 1.0 / rank, 0.0)
    return float(np.mean(recip))


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        check.failed = True


check.failed = False

# 1. Torch module parses (syntax validation without torch installed).
src = (HERE / "listwise_mrr_loss.py").read_text(encoding="utf-8")
try:
    ast.parse(src)
    check("torch module AST-parses", True)
except SyntaxError as e:
    check("torch module AST-parses", False, f"({e})")

# 2. Truth on top -> loss ~ 0.
loss = soft_rank_mrr_loss([[5.0, 1.0, 0.0, -1.0]], [0], tau=0.1)
check("truth top -> loss ~ 0", loss < 1e-3, f"(loss={loss:.2e})")

# 3. Truth last in a 4-group -> loss ~ 1 - 1/4.
loss = soft_rank_mrr_loss([[-1.0, 0.0, 1.0, 5.0]], [0], tau=0.1)
check("truth last of 4 -> loss ~ 0.75", abs(loss - 0.75) < 1e-3, f"(loss={loss:.4f})")

# 4. Monotonicity: raising the truth score lowers the loss.
base = np.array([[0.0, 1.0, 2.0]])
l0 = soft_rank_mrr_loss(base, [0], tau=0.1)
l1 = soft_rank_mrr_loss([[0.5, 1.0, 2.0]], [0], tau=0.1)
l2 = soft_rank_mrr_loss([[1.5, 1.0, 2.0]], [0], tau=0.1)
check("loss falls as truth score rises", l0 > l1 > l2, f"({l0:.4f} > {l1:.4f} > {l2:.4f})")

# 5. Exact MRR known cases.
cases = [
    ([[5.0, 1.0, 0.0]], [0], 1.0, "rank 1 -> 1.0"),
    ([[1.0, 5.0, 0.0]], [0], 0.5, "rank 2 -> 0.5"),
    ([[1.0, 2.0, 3.0, 5.0]], [0], 0.25, "rank 4 -> 0.25"),
]
for scores, tidx, want, label in cases:
    got = exact_mrr(scores, tidx)
    check(f"exact MRR {label}", abs(got - want) < 1e-9, f"(got={got})")
# Rank beyond k -> 0 (30 candidates, truth last).
scores = [[float(i) for i in range(30)]]
check("exact MRR rank 30 with k=25 -> 0", exact_mrr(scores, [0], k=25) == 0.0)
# Masked padding is ignored: truth top among 2 real + 3 pads.
scores = [[5.0, 1.0, 99.0, 99.0, 99.0]]
mask = [[True, True, False, False, False]]
check("padding masked out of exact MRR", exact_mrr(scores, [0], mask=mask) == 1.0)
check("padding masked out of soft loss",
      soft_rank_mrr_loss(scores, [0], mask=mask, tau=0.1) < 1e-3)
# Masked-out truth position -> miss.
mask2 = [[False, True, True]]
check("masked truth -> exact MRR 0", exact_mrr([[5.0, 1.0, 0.0]], [0], mask=mask2) == 0.0)
# Single-candidate group -> loss 0.
check("single-candidate group -> loss 0",
      soft_rank_mrr_loss([[3.0]], [0], tau=0.1) == 0.0)

# 6. Finite-difference gradient direction: dLoss/d(truth) < 0, dLoss/d(decoy) > 0.
eps = 1e-6
s0 = np.array([[0.0, 1.0, 2.0]])
f = lambda s: soft_rank_mrr_loss(s, [0], tau=0.1)
g_truth = (f([[eps, 1.0, 2.0]]) - f([[-eps, 1.0, 2.0]])) / (2 * eps)
g_decoy = (f([[0.0, 1.0 + eps, 2.0]]) - f([[0.0, 1.0 - eps, 2.0]])) / (2 * eps)
check("gradient w.r.t. truth score is negative", g_truth < 0, f"(g={g_truth:.4f})")
check("gradient w.r.t. decoy score is positive", g_decoy > 0, f"(g={g_decoy:.4f})")

# 7. Batch mean: two groups (rank 1 + rank 2) -> exact MRR 0.75.
batch = [[5.0, 1.0, 0.0], [1.0, 5.0, 0.0]]
check("batch exact MRR (1.0 + 0.5) / 2 = 0.75",
      abs(exact_mrr(batch, [0, 0]) - 0.75) < 1e-9)

print()
if check.failed:
    print("RESULT: FAIL — do not ship the torch module.")
    sys.exit(1)
print("RESULT: ALL CHECKS PASS (numpy mirror math + torch syntax).")
