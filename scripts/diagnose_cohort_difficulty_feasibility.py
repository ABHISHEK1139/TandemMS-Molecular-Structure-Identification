"""Can any validation cohort reach the competition's retrieval difficulty?

The competition's 400 test molecules have a median of 99 candidates in their
+/-8.5 ppm window (mean 136, p90 316). Matching the holdout to that is only
possible if enough candidate molecules exist at every crowding level. This
measures, per source library, how many structures sit at or above the target
median, which bounds what any cohort drawn from that library can achieve.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".").resolve()
sys.path[:0] = [str(ROOT)]
from src.core.preprocessing_v3 import neutral_mass  # noqa: E402

PPM, FALLBACK = 8.5, 30.0

pool = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet",
                       columns=["exact_mass"])
pm = np.sort(pool.exact_mass.to_numpy(float))


def safe_mass(precursor_mz, adduct):
    """neutral_mass on untrusted training rows; some libraries have null adducts."""
    try:
        m = neutral_mass(float(precursor_mz), str(adduct))
    except Exception:
        return None
    if m is None:
        return None
    m = float(m)
    return m if np.isfinite(m) and m > 0 else None


def wsize(m):
    lo = np.searchsorted(pm, m * (1 - PPM / 1e6), side="left")
    hi = np.searchsorted(pm, m * (1 + PPM / 1e6), side="right")
    if hi == lo:
        lo = np.searchsorted(pm, m * (1 - FALLBACK / 1e6), side="left")
        hi = np.searchsorted(pm, m * (1 + FALLBACK / 1e6), side="right")
    return int(hi - lo)


test = pd.read_parquet(ROOT / "dataset/test.parquet",
                       columns=["molecule_id", "precursor_mz", "adduct"])
first = test.groupby("molecule_id").first().reset_index()
tgt = np.array([wsize(m) for m in (safe_mass(r.precursor_mz, r.adduct)
                                   for _, r in first.iterrows()) if m], dtype=float)
tmed = float(np.median(tgt))
print(f"COMPETITION: n={len(tgt)} median {tmed:.0f} mean {tgt.mean():.0f} "
      f"p90 {np.percentile(tgt,90):.0f} max {tgt.max():.0f}")
frac = float(np.mean(tgt >= tmed))
print(f"  fraction at or above its own median: {frac:.3f}\n")

spec = pd.read_parquet(ROOT / "dataset/train.parquet",
                       columns=["ingest_lib", "precursor_mz", "adduct", "inchikey14"])

print(f"{'source library':<24} {'structs':>7} {'median':>7} {'mean':>7} {'>=tmed':>7} {'%>=tmed':>8}")
for lib in sorted(spec.ingest_lib.unique()):
    g = spec[spec.ingest_lib == lib].groupby("inchikey14").first().reset_index()
    masses = [m for m in (safe_mass(r.precursor_mz, r.adduct)
                          for _, r in g.iterrows()) if m]
    if len(masses) < 20:
        continue
    w = np.array([wsize(m) for m in masses])
    n_ge = int((w >= tmed).sum())
    print(f"{lib:<24} {len(w):>7} {np.median(w):>7.0f} {w.mean():>7.1f} {n_ge:>7} "
          f"{100.0*n_ge/len(w):>7.1f}%")

print("\nCohort feasibility: to match the competition median you need enough molecules")
print(f"at every level. A cohort can only match if it has >= {int(frac*400)} molecules")
print("with window size at or above the target median.")

np_libs = ["masaryk", "enveda-np-examples", "gnps", "spectraverse", "riken",
           "massbank", "mona", "msdial"]
sub = spec[spec.ingest_lib.isin(np_libs)].groupby("inchikey14").first().reset_index()
masses = [m for m in (safe_mass(r.precursor_mz, r.adduct)
                      for _, r in sub.iterrows()) if m]
w = np.array([wsize(m) for m in masses])
n_ge = int((w >= tmed).sum())
print(f"\ncombined non-synthetic-screening libraries ({'+'.join(np_libs)}):")
print(f"  structures {len(w)}  median {np.median(w):.0f}  mean {w.mean():.1f}  "
      f">= target median {n_ge} ({100.0*n_ge/len(w):.1f}%)")
print(f"  -> can supply the {int(frac*400)} crowded molecules needed to match: "
      f"{'YES' if n_ge >= frac*400 else 'NO'}")