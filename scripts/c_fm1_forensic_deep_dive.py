import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df_v20 = pd.read_parquet(ROOT / 'artifacts/fm1/v20_ranks.parquet')
df_eval = pd.read_parquet(ROOT / 'artifacts/fm1/eval_results_b.parquet')
benchmark = pd.read_parquet(ROOT / 'artifacts/v3_clean/benchmark_v4_queries.parquet')
benchmark['query_id'] = benchmark['query_id'].astype(str)

df = pd.merge(df_eval, df_v20, on='query_id', how='left')
df = pd.merge(df, benchmark[['query_id', 'true_inchikey14', 'true_smiles']], on='query_id', how='left')

rescues = df[(df['v20_rank'] > 1) & (df['rank'] == 1)]

print(f'Deep Analysis of {len(rescues)} Rescued Cases:')
for idx, row in rescues.iterrows():
    print(f"Query: {row['query_id']} | Pool: {row['pool_size']} | V20 Rank: {row['v20_rank']} | C-FM1 Rank: 1")
    print(f"   Target InChIKey: {row['true_inchikey14']}")
    print(f"   SMILES: {row['true_smiles'][:60]}...")
