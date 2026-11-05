"""Regime-gated fusion: choose channel weights by query confidence bucket.

Motivation
----------
A single globally fitted weight vector improves the weak-direct cohort
(0.32 -> 0.72) but damages the strong-direct cohort (1.00 -> 0.82), because
mass error dominates when no strong library match exists but must yield to
direct evidence when one does. The published CASMI/local evidence supports the
same two-regime structure: direct matching is authoritative when a genuine
acquisition-compatible match exists, and is spurious noise otherwise.

This script fits weights per confidence bucket and validates them with
cross-validation, comparing against the single global vector and the current
production weights.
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

NAMES = ["bias", "mass", "direct", "analog", "fpnet", "frag", "ms2deep"]


def coords(r):
    d = r["direct"]
    d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
    return np.column_stack([
        np.ones(len(d)), r["mass"], d_gated, r["analog"], r["fpnet"], r["frag"], r["ms2"],
    ]).astype(np.float64)


def bucket_of(r, edges):
    d = r["dmax"]
    for i, e in enumerate(edges):
        if d < e:
            return i
    return len(edges)


def mr_on(recs, idxs, w):
    if not len(idxs):
        return 0.0
    rr = []
    for i in idxs:
        r = recs[i]
        s = coords(r) @ w
        o = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, j in enumerate(o, 1):
            if r["keys"][int(j)] == r["truth"]:
                pos = rank
                break
        rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
    return float(np.mean(rr))


def fit(recs, idxs, iters=60):
    w = np.array([0.0, 1.0, 2.0, 1.5, 0.10, 0.0, 0.0], dtype=np.float64)
    best = mr_on(recs, idxs, w)
    grids = [np.linspace(0, 2, 3), np.linspace(0, 40, 21), np.linspace(0, 12, 13),
             np.linspace(0, 8, 9), np.linspace(0, 2, 11), np.linspace(0, 3, 7),
             np.linspace(0, 4, 9)]
    for _ in range(iters):
        improved = False
        for k in range(7):
            for cand in grids[k]:
                trial = w.copy()
                trial[k] = cand
                sc = mr_on(recs, idxs, trial)
                if sc > best + 1e-9:
                    best, w, improved = sc, trial, True
        if not improved:
            break
    return w, best


def evaluate_gated(recs, edges, weights, idxs=None):
    idxs = range(len(recs)) if idxs is None else idxs
    rr, h1, h5, h25 = [], 0, 0, 0
    for i in idxs:
        r = recs[i]
        b = bucket_of(r, edges)
        w = weights[min(b, len(weights) - 1)]
        s = coords(r) @ w
        o = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, j in enumerate(o, 1):
            if r["keys"][int(j)] == r["truth"]:
                pos = rank
                break
        rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
        h1 += int(pos == 1); h5 += int(1 <= pos <= 5); h25 += int(1 <= pos <= 25)
    n = max(len(rr), 1)
    return float(np.mean(rr)), h1/n*100, h5/n*100, h25/n*100


def main() -> None:
    with open(ROOT / "artifacts/validation/fusion_sweep_cache.pkl", "rb") as f:
        recs = pickle.load(f)
    n = len(recs)
    print(f"[gated] {n} cached queries\n")

    configs = {
        "2-regime (<0.50 | >=0.50)": [0.50],
        "3-regime (<0.10|0.50|0.85)": [0.10, 0.50],
        "4-regime": [0.10, 0.50, 0.85],
    }

    prod = np.array([0.0, 1.0, 1.0, 1.5, 0.10, 0.0, 0.0])
    base = evaluate_gated(recs, [99.0], [prod])
    print(f"{'system':<34}{'MRR':>9}{'H1':>8}{'H5':>8}{'H25':>8}")
    print("-" * 67)
    print(f"{'production (global)':<34}{base[0]:>9.4f}{base[1]:>8.1f}{base[2]:>8.1f}{base[3]:>8.1f}")

    results = {"production": {"mrr": base[0], "h1": base[1], "h5": base[2], "h25": base[3]}}

    for label, edges in configs.items():
        # 3-fold CV: fit per-bucket weights on train, score held-out.
        rng = np.random.default_rng(11)
        order = rng.permutation(n)
        folds = np.array_split(order, 3)
        val_scores, fitted = [], []
        for f in range(3):
            tr = np.concatenate([folds[g] for g in range(3) if g != f])
            va = folds[f]
            ws = []
            for b in range(len(edges) + 1):
                tr_b = [i for i in tr if bucket_of(recs[i], edges) == b]
                if len(tr_b) >= 3:
                    w, _ = fit(recs, tr_b)
                else:
                    w = prod.copy()
                ws.append(w)
            val_scores.append(evaluate_gated(recs, edges, ws, va)[0])
            fitted.append(ws)
        cv = float(np.mean(val_scores))

        ws_full = []
        for b in range(len(edges) + 1):
            tb = [i for i in range(n) if bucket_of(recs[i], edges) == b]
            ws_full.append(fit(recs, tb)[0] if len(tb) >= 3 else prod.copy())
        ins = evaluate_gated(recs, edges, ws_full)

        print(f"{label:<34}{cv:>9.4f}{'':>8}{'':>8}{'':>8}   (CV)")
        print(f"{'  ^ same, in-sample':<34}{ins[0]:>9.4f}{ins[1]:>8.1f}{ins[2]:>8.1f}{ins[3]:>8.1f}")
        for b, w in enumerate(ws_full):
            rng_lo = edges[b - 1] if b > 0 else 0.0
            rng_hi = edges[b] if b < len(edges) else 1.01
            print(f"    bucket {b} [{rng_lo:.2f},{rng_hi:.2f}) "
                  f"w={ {k: round(float(v), 3) for k, v in zip(NAMES, w) if v > 1e-9} }")
        results[label] = {"cv_mrr": cv, "in_sample": ins[0],
                          "h1": ins[1], "h5": ins[2], "h25": ins[3],
                          "weights": [{k: float(v) for k, v in zip(NAMES, w)} for w in ws_full]}

    out = ROOT / "artifacts/validation/fusion_gated_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved gated results to {out}")


if __name__ == "__main__":
    main()
