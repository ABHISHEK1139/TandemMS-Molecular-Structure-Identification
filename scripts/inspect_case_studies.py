import pandas as pd
import numpy as np

df = pd.read_parquet('artifacts/validation/diagnostics_198_unresolved_errors.parquet')

for cat in df['category'].unique():
    sub = df[df['category'] == cat]
    print(f"================================================================================")
    print(f"CATEGORY: {cat} (N={len(sub)})")
    print(f"================================================================================")
    for idx, row in sub.head(2).iterrows():
        print(f"Query {row['query_id']} [{row['cohort']}] (m0={row['m0']:.3f}, pool={row['n_cands']}, peaks={row['n_peaks']}):")
        print(f"  True:   {row['ik']} | SMILES: {row['true_smiles'][:60]}")
        print(f"  Decoy:  {row['top1_ik']} | SMILES: {str(row['top1_smiles'])[:60]}")
        print(f"  Tanimoto: {row['tanimoto_to_top1']:.3f} | Isomer: {row['is_isomer']}")
        print(f"  Signals: d_direct={row['delta_direct']:+.3f}, d_fpnet={row['delta_fpnet']:+.3f}, d_frag={row['delta_frag']:+.3f}, d_analog={row['delta_analog']:+.3f}")
        print(f"  V20 Rank: {row['v20_rank']}, S2V Rank: {row['s2v_rank']}, MS2D Rank: {row['ms2d_rank']}")
        print(f"  Sub-reason: {row['sub_reason']}")
        print()
