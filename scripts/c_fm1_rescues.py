import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df_v20 = pd.read_parquet(ROOT / "artifacts/fm1/v20_ranks.parquet")
df_eval = pd.read_parquet(ROOT / "artifacts/fm1/eval_results_b.parquet")

df = pd.merge(df_eval, df_v20, on='query_id', how='left')

v20_errors = df[df['v20_rank'] > 1]
rescues = df[(df['v20_rank'] > 1) & (df['rank'] == 1)]

print("--- Overall Rescues ---")
print(f"Total V20 Rank-1 Errors (in evaluation set): {len(v20_errors)}")
print(f"Rescued by MSAlign (Rank 1): {len(rescues)}")

layer_c = df[df['group'] == 'Layer C']
layer_c_damage = layer_c[(layer_c['v20_rank'] == 1) & (layer_c['rank'] > 1)]
print("\n--- Layer C Integrity ---")
print(f"V20 Rank-1 cases damaged by MSAlign: {len(layer_c_damage)}")

# Let's see how much rank improved for dense isomers.
# Define dense isomers roughly as pool_size > 30 and v20_rank > 1
dense = df[(df['pool_size'] > 30) & (df['v20_rank'] > 1)].copy()
dense['rank_imp'] = dense['v20_rank'] - dense['rank']
avg_imp = dense['rank_imp'].mean()
print("\n--- Dense Isomers (Pool > 30) ---")
print(f"Total dense errors: {len(dense)}")
print(f"Average rank improvement: {avg_imp:.1f} positions")

print("\n--- Layer A & B Exact MRRs ---")
for grp in ['Layer A', 'Layer B', 'Layer C']:
    sub = df[df['group'] == grp]
    if len(sub) > 0:
        mrr = (1.0 / sub['rank']).mean()
        v20_mrr = (1.0 / sub['v20_rank']).mean()
        print(f"{grp}: V20 MRR = {v20_mrr:.4f} | MSAlign MRR = {mrr:.4f}")
