import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scripts.benchmark_gbdt_meta_ranker import _clean_numba

b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")

for qid in [2, 12, 33]:
    q = b_df[b_df["query_id"] == qid].iloc[0]
    p_mz = float(q["observed_precursor_mz"])
    adduct = str(q["observed_adduct"])
    mzs = np.asarray(q["observed_ms2_mzs"], dtype=np.float32)
    ints = np.asarray(q["observed_ms2_intensities"], dtype=np.float32)
    qm, qp = _clean_numba(mzs, ints, 0.01, 128)
    losses = p_mz - qm
    print(f"\nQuery {qid}: Precursor m/z = {p_mz:.4f}, adduct = {adduct}, n_peaks = {len(qm)}")
    top_idx = np.argsort(-qp)[:5]
    for idx in top_idx:
        print(f"  Peak m/z: {qm[idx]:8.4f} (int: {qp[idx]:.3f}) | Neutral Loss: {losses[idx]:8.4f} Da")
