import pandas as pd
import numpy as np

df = pd.read_parquet('artifacts/validation/diagnostics_198_unresolved_errors.parquet')
print("=== ERROR TAXONOMY ANALYSIS ===")
print("Total rows:", len(df))

cats = df['category'].unique()
for c in cats:
    sub = df[df['category'] == c]
    c1 = int((sub['cohort'] == 'C1').sum())
    c2 = int((sub['cohort'] == 'C2').sum())
    c3 = int((sub['cohort'] == 'C3').sum())
    n_iso = int(sub['is_isomer'].sum())
    print(f"Category: {c}")
    print(f"  Count: {len(sub)} ({len(sub)/len(df)*100:.1f}%) | C1={c1}, C2={c2}, C3={c3}")
    print(f"  Isomers: {n_iso}/{len(sub)} ({n_iso/len(sub)*100:.1f}%)")
    print(f"  Mean cands: {sub['n_cands'].mean():.1f}")
    print(f"  Mean Tanimoto to Top1: {sub['tanimoto_to_top1'].mean():.3f}")
    print(f"  Mean delta_fpnet: {sub['delta_fpnet'].mean():.3f}")
    print(f"  Mean delta_direct: {sub['delta_direct'].mean():.3f}")
    print(f"  Mean delta_frag: {sub['delta_frag'].mean():.3f}")
    print(f"  Mean delta_analog: {sub['delta_analog'].mean():.3f}")
    print()
