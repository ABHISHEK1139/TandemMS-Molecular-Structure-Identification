"""Precompute Candidate Fragmentation Cache in Parallel using all CPU cores.

Saves cache to artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl
for instant loading across all subsequent Phase II experiments.
"""
from __future__ import annotations

import sys, time, pickle, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.preprocessing_v3 import neutral_mass
from scripts.benchmark_gbdt_meta_ranker import fragment_masses_single


def _compute_chunk(smiles_chunk):
    return [(idx, fragment_masses_single(smi)) for idx, smi in smiles_chunk]


def main():
    print("=" * 80)
    print("  PARALLEL CANDIDATE FRAGMENTATION PRECOMPUTATION (14 WORKERS)")
    print("=" * 80, flush=True)

    t0 = time.time()
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet", columns=["canonical_smiles", "exact_mass"])
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)

    # Clean-v4 benchmark queries
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    all_cand_indices = []
    for _, row in b_df.iterrows():
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) > 0:
            all_cand_indices.append(cands_idx)

    unique_cand_idx = np.unique(np.concatenate(all_cand_indices))
    print(f"Total unique candidates to fragment: {len(unique_cand_idx):,} (found in {time.time()-t0:.1f}s)")

    # Prepare chunks
    items = [(int(c_idx), str(cand_smiles[c_idx])) for c_idx in unique_cand_idx]
    chunk_size = 500
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    print(f"Splitting into {len(chunks)} chunks across 14 workers...", flush=True)

    t_pool = time.time()
    cache = {}
    with ProcessPoolExecutor(max_workers=14) as executor:
        for res_chunk in executor.map(_compute_chunk, chunks):
            for idx, fm in res_chunk:
                cache[idx] = fm

    print(f"All {len(cache):,} fragmentations computed in {time.time()-t_pool:.1f}s!")

    out_path = ROOT / "artifacts/v3_clean/candidate_frag_cache_clean_v4.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Successfully saved cache to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)!")


if __name__ == "__main__":
    main()
