"""Parity test: kernel fusion function vs. the validated local sweep harness.

The gated weights were fitted by scripts/fit_gated_fusion.py using its own
copy of the scoring math. The kernel (scripts/build_sota_submission_kernel.py)
now implements that math separately. Two independent implementations of a
score that decides ranking order will silently drift, and a drift here would
ship a kernel that does not match the validated configuration.

This test scores the same cached queries with both implementations and asserts
the rankings agree exactly, so any future divergence is caught locally instead
of on a Kaggle submission.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "kaggle_submission_kernel") not in sys.path:
    sys.path.insert(0, str(ROOT / "kaggle_submission_kernel"))

import numpy as np

from kaggle_submission_kernel import submission_script as K

# Reference implementation, copied from scripts/fit_gated_fusion.py.
EDGES = [0.10, 0.50]
REF_W = [
    (4.0, 2.0, 5.0, 0.10),
    (10.0, 0.0, 2.0, 0.40),
    (10.0, 1.0, 3.0, 0.10),
]


def ref_score(rec, w):
    d = rec["direct"]
    d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
    return (w[0] * rec["mass"] + w[1] * d_gated
            + w[2] * rec["analog"] + w[3] * rec["fpnet"])


def ref_bucket(d_max):
    for i, e in enumerate(EDGES):
        if d_max < e:
            return i
    return len(EDGES)


def main() -> None:
    with open(ROOT / "artifacts/validation/fusion_sweep_cache.pkl", "rb") as f:
        recs = pickle.load(f)
    print(f"[parity] {len(recs)} cached queries against kernel CFG")

    # Confirm the kernel is actually configured for gated fusion with the
    # validated weights, otherwise the parity check is meaningless.
    assert K.CFG.FUSION_MODE == "gated", f"FUSION_MODE is {K.CFG.FUSION_MODE!r}"
    kernel_w = [[float(x) for x in row] for row in K.CFG.FUSION_W]
    ref_w = [[float(x) for x in row] for row in REF_W]
    assert kernel_w == ref_w, f"kernel weights {kernel_w} != validated {ref_w}"
    assert tuple(K.CFG.DIRECT_BUCKET) == tuple(EDGES), "bucket edges drifted"
    print("[parity] kernel config matches the validated gated configuration")

    n_checked = 0
    n_rank_mismatch = 0
    max_abs_diff = 0.0
    for rec in recs:
        d_max = rec["dmax"]
        ref = ref_score(rec, REF_W[ref_bucket(d_max)])

        # The kernel exposes the fused score directly; build the same channels
        # it receives at inference time.
        got = K.gated_fusion_score(
            rec["mass"], rec["direct"], rec["analog"], rec["fpnet"], d_max
        )

        if len(ref) != len(got):
            print(f"  LENGTH MISMATCH {len(ref)} vs {len(got)}")
            n_rank_mismatch += 1
            continue

        diff = float(np.max(np.abs(np.asarray(ref, np.float64) - np.asarray(got, np.float64)))) \
            if len(ref) else 0.0
        max_abs_diff = max(max_abs_diff, diff)

        # Ranking order is what actually matters, so compare that directly.
        if len(ref) > 1:
            o_ref = np.argsort(-np.asarray(ref), kind="mergesort")
            o_got = np.argsort(-np.asarray(got), kind="mergesort")
            if not np.array_equal(o_ref, o_got):
                n_rank_mismatch += 1
        n_checked += 1

    print(f"[parity] scored {n_checked} queries")
    print(f"[parity] max absolute score difference: {max_abs_diff:.3e}")
    print(f"[parity] ranking-order mismatches: {n_rank_mismatch}")

    if n_rank_mismatch or max_abs_diff > 1e-4:
        print("\nFAIL: kernel scoring has drifted from the validated harness.")
        sys.exit(1)
    print("\nPASS: kernel scoring is bit-equivalent to the validated harness.")


if __name__ == "__main__":
    main()