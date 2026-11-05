"""Inspect peaks and neutral losses for Query 6.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scripts.benchmark_gbdt_meta_ranker import _clean_numba

b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
q6 = b_df[b_df["query_id"] == 6].iloc[0]

p_mz = float(q6["observed_precursor_mz"])
adduct = str(q6["observed_adduct"])
mzs = np.asarray(q6["observed_ms2_mzs"], dtype=np.float32)
ints = np.asarray(q6["observed_ms2_intensities"], dtype=np.float32)

qm, qp = _clean_numba(mzs, ints, 0.005, 128)
losses = p_mz - qm

print(f"Query 6: Precursor m/z = {p_mz:.4f}, adduct = {adduct}")
print(f"Cleaned peaks count: {len(qm)}")
print("\nTop 15 most intense peaks and their neutral losses from precursor:")
top_idx = np.argsort(-qp)[:15]
for idx in top_idx:
    print(f"  Peak m/z: {qm[idx]:8.4f} (rel_int: {qp[idx]:.3f}) | Neutral Loss: {losses[idx]:8.4f} Da")
