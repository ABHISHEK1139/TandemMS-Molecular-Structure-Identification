"""Why the holdout mis-validates: retrieval-difficulty mismatch.

Every change validated on the holdout has lost 0.05-0.08 on the competition:
union retrieval -0.076, posterior residuals -0.052, GBDT retune -0.059,
coverage expansion -0.060. A consistent magnitude across unrelated changes points
at a systematic error in the validation set rather than at four separate bugs.

This measures whether the holdout reproduces the competition's RETRIEVAL
DIFFICULTY, which is set by how many candidates share a mass window. If the
holdout's windows are systematically smaller, it under-penalises anything that
adds decoys and mis-ranks any pool-composition change.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
sys.path[:0] = [str(ROOT)]
from src.core.preprocessing_v3 import neutral_mass  # noqa: E402

PPM = 8.5
FALLBACK = 30.0

pool = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet",
                       columns=["exact_mass"])
pm = np.sort(pool.exact_mass.to_numpy(float))


def window_counts(masses):
    out = np.zeros(len(masses), dtype=int)
    for i, m in enumerate(masses):
        lo = np.searchsorted(pm, m * (1 - PPM / 1e6), side="left")
        hi = np.searchsorted(pm, m * (1 + PPM / 1e6), side="right")
        n = hi - lo
        if n == 0:
            lo = np.searchsorted(pm, m * (1 - FALLBACK / 1e6), side="left")
            hi = np.searchsorted(pm, m * (1 + FALLBACK / 1e6), side="right")
            n = hi - lo
        out[i] = n
    return out


def summarize(name, masses):
    c = window_counts(np.asarray(masses))
    print(f"{name:<46} n={len(c):>4}  median {np.median(c):>6.0f}  mean {c.mean():>6.1f}  "
          f"p90 {np.percentile(c,90):>6.0f}  max {c.max():>6}")
    return c


print("=== candidates per +/-8.5 ppm mass window (30 ppm fallback) ===\n")

test = pd.read_parquet(ROOT / "dataset/test.parquet",
                       columns=["molecule_id", "precursor_mz", "adduct"])
first = test.groupby("molecule_id").first().reset_index()
tm = [m for m in (neutral_mass(float(r.precursor_mz), str(r.adduct))
                  for _, r in first.iterrows()) if np.isfinite(m) and m > 0]
c_test = summarize("COMPETITION test set (400 molecules)", tm)

bench = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
bm = [m for m in (neutral_mass(float(r.observed_precursor_mz), str(r.observed_adduct))
                  for _, r in bench.iterrows()) if np.isfinite(m) and m > 0]
c_bench = summarize("old Layer A holdout (450 queries)", bm)

spec = pd.read_parquet(ROOT / "dataset/train.parquet",
                       columns=["ingest_lib", "precursor_mz", "adduct", "inchikey14"],
                       filters=[("ingest_lib", "in", ["enveda-np-examples", "masaryk"])])
g = spec.groupby("inchikey14").first().reset_index()
nm = [m for m in (neutral_mass(float(r.precursor_mz), str(r.adduct))
                  for _, r in g.iterrows()) if np.isfinite(m) and m > 0]
c_np = summarize("new NP holdout population (613 molecules)", nm)

print()
print(f"old Layer A vs competition : median ratio {np.median(c_bench)/np.median(c_test):.2f}x")
print(f"new NP holdout vs competition: median ratio {np.median(c_np)/np.median(c_test):.2f}x")
print()
print("fraction of molecules falling back to the 30 ppm window:")
for name, masses in (("competition", tm), ("old Layer A", bm), ("new NP holdout", nm)):
    m = np.asarray(masses)
    lo = np.searchsorted(pm, m * (1 - PPM / 1e6), side="left")
    hi = np.searchsorted(pm, m * (1 + PPM / 1e6), side="right")
    print(f"  {name:<22} {float(np.mean(hi-lo == 0)):.3f}")
print()
print("Interpretation: if the holdout's windows are materially smaller than the")
print("competition's, it systematically under-penalises decoy-adding changes, which is")
print("the exact failure mode of the coverage-expansion experiment.")