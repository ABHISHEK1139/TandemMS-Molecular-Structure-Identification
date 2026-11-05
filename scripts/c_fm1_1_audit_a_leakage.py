import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')

df_meta = pd.read_parquet(ROOT / 'artifacts/fm1/query_meta_split.parquet')

train_meta = df_meta[~df_meta['is_val']]
val_meta = df_meta[df_meta['is_val']]

# Extract Layer A, B, C directly from val_meta
layer_a = val_meta[val_meta['group'] == 'Layer A']
layer_b = val_meta[val_meta['group'] == 'Layer B']
layer_c = val_meta[val_meta['group'] == 'Layer C']

train_iks = set(train_meta['true_inchikey14'].dropna().unique()) - {''}
train_ids = set(train_meta['query_id'].unique())

a_iks = set(layer_a['true_inchikey14'].dropna().unique()) - {''}
b_iks = set(layer_b['true_inchikey14'].dropna().unique()) - {''}
c_iks = set(layer_c['true_inchikey14'].dropna().unique()) - {''}

a_ids = set(layer_a['query_id'].unique())
b_ids = set(layer_b['query_id'].unique())
c_ids = set(layer_c['query_id'].unique())

print("--- AUDIT A: LEAKAGE ---")
print(f"TRAIN InChIKey14 intersect Layer A: {len(train_iks.intersection(a_iks))}")
print(f"TRAIN InChIKey14 intersect Layer B: {len(train_iks.intersection(b_iks))}")
print(f"TRAIN InChIKey14 intersect Layer C: {len(train_iks.intersection(c_iks))}")

print(f"TRAIN Spectrum ID intersect Layer A: {len(train_ids.intersection(a_ids))}")
print(f"TRAIN Spectrum ID intersect Layer B: {len(train_ids.intersection(b_ids))}")
print(f"TRAIN Spectrum ID intersect Layer C: {len(train_ids.intersection(c_ids))}")

# If leakage exists, purge it
overlap_iks = train_iks.intersection(a_iks | b_iks | c_iks)
overlap_ids = train_ids.intersection(a_ids | b_ids | c_ids)

if len(overlap_iks) > 0 or len(overlap_ids) > 0:
    print(f"\nFound {len(overlap_iks)} leaking molecules and {len(overlap_ids)} leaking spectrum IDs.")
    
    # Fix the split
    fixed_train_mask = (~df_meta['is_val']) & (~df_meta['true_inchikey14'].isin(a_iks | b_iks | c_iks)) & (~df_meta['query_id'].isin(a_ids | b_ids | c_ids))
    df_meta['is_train_strict'] = fixed_train_mask
    
    purged_count = (~df_meta['is_val']).sum() - df_meta['is_train_strict'].sum()
    print(f"Purged {purged_count} queries from training set to achieve strict molecule-level separation.")
    df_meta.to_parquet(ROOT / 'artifacts/fm1/query_meta_split.parquet')
    print("Updated query_meta_split.parquet with 'is_train_strict' flag.")
else:
    df_meta['is_train_strict'] = ~df_meta['is_val']
    df_meta.to_parquet(ROOT / 'artifacts/fm1/query_meta_split.parquet')
    print("\nNo leakage detected. Added is_train_strict flag.")
