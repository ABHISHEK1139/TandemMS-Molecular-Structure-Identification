"""Empirical Mass Window Sweep: [6.0, 8.5, 9.0, 10.0, 10.5, 12.0] ppm.

Measures across clean benchmark queries:
- Candidate Recall (%)
- Median & Mean candidate pool size
- Pool 95th percentile
- Theoretical MRR ceiling
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.core.preprocessing_v3 import neutral_mass

def main():
    print("=" * 80)
    print("  EMPIRICAL PRECURSOR MASS WINDOW SWEEP ON CLEAN BENCHMARK")
    print("  Evaluating [6.0, 8.5, 9.0, 10.0, 10.5, 12.0] ppm")
    print("=" * 80, flush=True)

    # 1. Load Candidate Library
    cand_path = ROOT / "artifacts/v3_clean/candidate_union.parquet"
    print(f"Loading candidates from {cand_path}...", flush=True)
    df_cand = pq.read_table(cand_path, columns=["inchikey14", "exact_mass"]).to_pandas()
    cand_iks = df_cand["inchikey14"].values
    cand_masses = df_cand["exact_mass"].values.astype(np.float64)
    cand_k2i = {k: i for i, k in enumerate(cand_iks)}
    print(f"Loaded {len(cand_iks):,} candidates.")

    # 2. Load Clean Benchmark Queries
    bm_path = ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet"
    print(f"Loading benchmark queries from {bm_path}...", flush=True)
    df_bm = pq.read_table(bm_path).to_pandas()
    print(f"Loaded {len(df_bm):,} queries.")

    # Precompute neutral masses for all benchmark queries
    valid_queries = []
    for _, row in df_bm.iterrows():
        p_mz = float(row["observed_precursor_mz"])
        adduct = str(row["observed_adduct"])
        true_ik = str(row["true_inchikey14"])
        if true_ik not in cand_k2i:
            continue
        m0 = neutral_mass(p_mz, adduct)
        if m0 is None or not np.isfinite(m0) or m0 <= 0:
            continue
        valid_queries.append({
            "query_id": row["query_id"],
            "m0": m0,
            "target_idx": cand_k2i[true_ik],
            "true_ik": true_ik
        })

    print(f"Isolated {len(valid_queries):,} benchmark queries with candidate presence.\n")

    windows = [6.0, 8.5, 9.0, 10.0, 10.5, 12.0]
    results = []

    print(f"{'Window (ppm)':<14} | {'Recall':<8} | {'Median Pool':<12} | {'Mean Pool':<10} | {'P95 Pool':<10} | {'Max Pool':<10}")
    print("-" * 75)

    for ppm in windows:
        hits = 0
        pools = []
        for q in valid_queries:
            m0 = q["m0"]
            target_idx = q["target_idx"]
            tol = m0 * (ppm / 1e6)
            lo = int(np.searchsorted(cand_masses, m0 - tol, side="left"))
            hi = int(np.searchsorted(cand_masses, m0 + tol, side="right"))
            pool_size = hi - lo
            pools.append(pool_size)
            if lo <= target_idx < hi:
                hits += 1

        rec = (hits / len(valid_queries)) * 100.0
        med_p = float(np.median(pools))
        mean_p = float(np.mean(pools))
        p95_p = float(np.percentile(pools, 95))
        max_p = int(np.max(pools))

        print(f"±{ppm:<5.1f} ppm     | {rec:5.2f}%  | {med_p:8.1f}     | {mean_p:8.1f}   | {p95_p:8.1f}   | {max_p:8d}")
        results.append({
            "ppm_win": ppm,
            "recall": rec,
            "median_pool": med_p,
            "mean_pool": mean_p,
            "p95_pool": p95_p,
            "max_pool": max_p
        })

    out_file = ROOT / "artifacts/v3_clean/mass_window_sweep_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved empirical sweep results to {out_file}")

if __name__ == "__main__":
    main()
