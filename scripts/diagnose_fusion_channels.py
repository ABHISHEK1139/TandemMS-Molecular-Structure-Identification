"""Diagnose why the cross-validated fit zeroes the direct channel.

The hill-climb fit produced weights that assign zero weight to the direct
spectral channel while giving large weight to the mass term. That is
suspicious: direct matching is the single most physically meaningful signal.
This script decomposes performance by cohort (direct-similarity bucket) and
tests a constrained variant that forces a non-zero direct weight, so we can
tell whether the fit is exploiting a leaky artifact or reflecting reality.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


def coords(r):
    d = r["direct"]
    d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
    return np.column_stack([
        np.ones(len(d)), r["mass"], d_gated, r["analog"], r["fpnet"], r["frag"], r["ms2"],
    ]).astype(np.float64)


def evaluate(recs, w, idxs=None):
    idxs = range(len(recs)) if idxs is None else idxs
    rr, h1, h5, h25 = [], 0, 0, 0
    per_query = {}
    for i in idxs:
        r = recs[i]
        s = coords(r) @ w
        o = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, j in enumerate(o, 1):
            if r["keys"][int(j)] == r["truth"]:
                pos = rank
                break
        v = 1.0 / pos if 1 <= pos <= 25 else 0.0
        rr.append(v)
        per_query[i] = (pos, v)
        h1 += int(pos == 1); h5 += int(1 <= pos <= 5); h25 += int(1 <= pos <= 25)
    n = max(len(rr), 1)
    return float(np.mean(rr)), h1/n*100, h5/n*100, h25/n*100, per_query


def main() -> None:
    with open(ROOT / "artifacts/validation/fusion_sweep_cache.pkl", "rb") as f:
        recs = pickle.load(f)
    n = len(recs)
    print(f"[diag] {n} cached queries\n")

    # Cohort split by best direct similarity in the pool.
    buckets = {
        "no_match (<0.10)": lambda r: r["dmax"] < 0.10,
        "weak (0.10-0.50)": lambda r: 0.10 <= r["dmax"] < 0.50,
        "moderate (0.50-0.85)": lambda r: 0.50 <= r["dmax"] < 0.85,
        "strong (>=0.85)": lambda r: r["dmax"] >= 0.85,
    }
    cohort_idx = {k: [i for i, r in enumerate(recs) if fn(r)] for k, fn in buckets.items()}

    prod_w = np.array([0.0, 1.0, 1.0, 1.5, 0.10, 0.0, 0.0])
    fit_w = np.array([0.0, 4.0, 0.0, 1.0, 0.10, 0.0, 0.0])
    direct_forced = np.array([0.0, 4.0, 0.35, 1.0, 0.10, 0.0, 0.0])

    print("Overall MRR@25")
    for name, w in (("production", prod_w), ("fitted (direct=0)", fit_w),
                    ("fitted + forced direct", direct_forced)):
        mrr, h1, h5, h25, _ = evaluate(recs, w)
        print(f"  {name:<22} MRR {mrr:.4f}  H1 {h1:5.1f}%  H5 {h5:5.1f}%  H25 {h25:5.1f}%")

    print("\nPer-cohort MRR@25 (by best direct library match)")
    header = f"{'cohort':<24}{'n':>5}{'prod':>9}{'fitted':>9}{'forced':>9}"
    print(header)
    print("-" * len(header))
    for name, idxs in cohort_idx.items():
        if not idxs:
            continue
        p = evaluate(recs, prod_w, idxs)[0]
        f = evaluate(recs, fit_w, idxs)[0]
        d = evaluate(recs, direct_forced, idxs)[0]
        print(f"{name:<24}{len(idxs):>5}{p:>9.4f}{f:>9.4f}{d:>9.4f}")

    # Is mass dominating because of a narrow retrieval window artifact?
    widths = [int(r["n_cands"]) for r in recs]
    print(f"\nPool sizes: median {np.median(widths):.0f} mean {np.mean(widths):.0f} "
          f"min {np.min(widths)} max {np.max(widths)}")

    mrr_p, _, _, _, pq_p = evaluate(recs, prod_w)
    mrr_f, _, _, _, pq_f = evaluate(recs, fit_w)
    mrr_d, _, _, _, pq_d = evaluate(recs, direct_forced)
    better = worse = 0
    big_losses = []
    for i in pq_p:
        if pq_f[i][1] > pq_p[i][1] + 0.2:
            better += 1
        elif pq_f[i][1] < pq_p[i][1] - 0.2:
            worse += 1
            big_losses.append((i, pq_p[i][0], pq_f[i][0], recs[i]["dmax"]))
    print(f"\nFitted vs production: {better} queries improved >0.2 RR, {worse} degraded >0.2 RR")
    if big_losses:
        print("Largest regressions (idx, prod_rank, fitted_rank, dmax):")
        for row in sorted(big_losses, key=lambda x: x[1] - x[2])[:8]:
            print(f"  {row[0]:>4}  {row[1]:>4} -> {row[2]:>4}   dmax={row[3]:.3f}")

    out = ROOT / "artifacts/validation/fusion_channel_diagnosis.json"
    out.write_text(json.dumps({
        "n_queries": n,
        "cohorts": {k: {"n": len(v)} for k, v in cohort_idx.items()},
        "overall": {
            "production": evaluate(recs, prod_w)[0],
            "fitted_direct_zero": evaluate(recs, fit_w)[0],
            "forced_direct": evaluate(recs, direct_forced)[0],
        },
    }, indent=2), encoding="utf-8")
    print(f"\nSaved diagnosis to {out}")


if __name__ == "__main__":
    main()
