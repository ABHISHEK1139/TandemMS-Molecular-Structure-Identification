"""Robustness check on the fitted mass weight.

The gated fit chose mass weights of 22 and 34, at the top of the search grid.
That is a red flag for two reasons:

1. The boundary was hit, so the true optimum may lie outside the grid.
2. The local candidate pool has a median of only ~52 members, so a large mass
   weight may be exploiting an unrealistically tight mass window. The Kaggle
   pool is far more crowded, where mass resolves far fewer candidates.

This script answers both questions: it maps the mass-weight response curve
(and checks whether it is a broad plateau or a spike), and it re-scores with
the mass channel progressively degraded to emulate a more crowded pool where
mass is less discriminative. A weight that only wins at zero degradation is
overfit to pool density and must not be promoted.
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

EDGES = [0.10, 0.50]
# Weights fitted by scripts/fit_gated_fusion.py (3-regime, CV 0.7773).
W0 = np.array([0.0, 4.0, 2.0, 5.0, 0.10, 0.0, 0.0])
W1 = np.array([0.0, 22.0, 0.0, 2.0, 0.40, 0.0, 0.0])
W2 = np.array([0.0, 34.0, 1.0, 3.0, 0.10, 0.0, 0.0])


def bucket_of(r):
    d = r["dmax"]
    return 0 if d < EDGES[0] else (1 if d < EDGES[1] else 2)


def score(recs, ws, noise_ppm=0.0, rng=None):
    """MRR@25 under the gated weights, optionally with extra mass uncertainty."""
    rr = []
    for r in recs:
        w = ws[bucket_of(r)]
        d = r["direct"]
        d_gated = np.where(d >= 0.10, 2.0 * d + np.where(d >= 0.70, 2.0, 0.0), 0.0)
        mass = r["mass"]
        if noise_ppm > 0.0:
            mass = mass - np.abs(rng.normal(0.0, noise_ppm, len(mass))) / 100.0
        # Weight vector layout: [bias, mass, direct, analog, fpnet, frag, ms2deep].
        s = (w[0] + w[1] * mass + w[2] * d_gated + w[3] * r["analog"]
             + w[4] * r["fpnet"] + w[5] * r["frag"] + w[6] * r["ms2"])
        o = np.argsort(-s, kind="mergesort")
        pos = 0
        for rank, j in enumerate(o, 1):
            if r["keys"][int(j)] == r["truth"]:
                pos = rank
                break
        rr.append(1.0 / pos if 1 <= pos <= 25 else 0.0)
    return float(np.mean(rr))


def main() -> None:
    with open(ROOT / "artifacts/validation/fusion_sweep_cache.pkl", "rb") as f:
        recs = pickle.load(f)
    print(f"[robust] {len(recs)} cached queries\n")

    print("Mass-weight response curve (buckets 1 and 2 share the sweep)")
    print(f"{'w_mass':>8}{'MRR':>9}{'H1':>8}{'H25':>8}")
    print("-" * 33)
    curve = []
    for wm in [0.5, 1, 2, 4, 6, 8, 10, 14, 18, 22, 26, 30, 34, 40, 50, 65, 85]:
        ws = [W0.copy(), W1.copy(), W2.copy()]
        ws[1][1] = wm
        ws[2][1] = wm
        mrr = score(recs, ws)
        curve.append((wm, mrr))
        print(f"{wm:>8.1f}{mrr:>9.4f}")

    best_wm = max(curve, key=lambda x: x[1])[0]
    print(f"\nBest mass weight on the clean pool: {best_wm}")

    print("\nRobustness: extra precursor-mass uncertainty (emulates a denser pool)")
    print(f"{'noise_ppm':>10}", end="")
    for wm in [4, 10, 22, 34]:
        print(f"{('w=' + str(wm)):>10}", end="")
    print()
    rng = np.random.default_rng(7)
    rows = []
    for noise in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
        vals = []
        for wm in [4, 10, 22, 34]:
            ws = [W0.copy(), W1.copy(), W2.copy()]
            ws[1][1] = wm
            ws[2][1] = wm
            vals.append(score(recs, ws, noise_ppm=noise, rng=np.random.default_rng(7)))
        rows.append([noise] + vals)
        print(f"{noise:>10.1f}" + "".join(f"{v:>10.4f}" for v in vals))

    # Choose the largest weight that is still near-optimal once mass is noisy.
    conservative = None
    for wm in [4, 10, 22, 34]:
        vals = [r[1:] for r in rows]
        clean = vals[0][[4, 10, 22, 34].index(wm)]
        noisy = float(np.mean([v[[4, 10, 22, 34].index(wm)] for v in vals[1:]]))
        rel = noisy / clean if clean > 0 else 0.0
        print(f"  w_mass={wm:>3}  clean {clean:.4f}  mean-noisy {noisy:.4f}  retention {rel:.3f}")

    out = ROOT / "artifacts/validation/fusion_mass_robustness.json"
    out.write_text(json.dumps({
        "curve": [{"w_mass": w, "mrr": m} for w, m in curve],
        "noise_table": [{"noise_ppm": r[0], "scores": r[1:]} for r in rows],
        "weights_tested": [4, 10, 22, 34],
        "best_clean": best_wm,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()