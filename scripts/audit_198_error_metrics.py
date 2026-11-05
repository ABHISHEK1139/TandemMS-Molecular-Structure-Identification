import pandas as pd
import numpy as np

df = pd.read_parquet('artifacts/validation/diagnostics_198_unresolved_errors.parquet')
df198 = df[df['v20_rank'] > 1]

print("=== DEEP METRIC AUDIT ACROSS THE 198 UNRESOLVED ERRORS ===")
print(f"Total evaluated with ground truth in candidate pool: {len(df198)}")

# 1. Direct match collisions
n_direct_collision = (df198['delta_direct'] >= 0.20).sum()
n_direct_any = (df198['delta_direct'] > 0.05).sum()
print(f"1. Decoy has direct library match >= 0.20 higher than true: {n_direct_collision} ({n_direct_collision/len(df198)*100:.1f}%)")
print(f"   Decoy has direct match > 0.05 higher than true: {n_direct_any} ({n_direct_any/len(df198)*100:.1f}%)")

# 2. FPNet misdirection
n_fpnet_strong = (df198['delta_fpnet'] >= 1.0).sum()
n_fpnet_any = (df198['delta_fpnet'] > 0).sum()
print(f"2. Decoy has FPNet z-score >= 1.0 higher than true: {n_fpnet_strong} ({n_fpnet_strong/len(df198)*100:.1f}%)")
print(f"   Decoy has FPNet z-score higher than true (any amount): {n_fpnet_any} ({n_fpnet_any/len(df198)*100:.1f}%)")

# 3. MetFrag behavior
n_frag_favors_true = (df198['delta_frag'] < -0.20).sum()
n_frag_favors_decoy = (df198['delta_frag'] > 0.20).sum()
n_frag_tie = ((df198['delta_frag'] >= -0.20) & (df198['delta_frag'] <= 0.20)).sum()
print(f"3. In-Silico Fragmentation (MetFrag) Signals:")
print(f"   MetFrag favored TRUE molecule (delta_frag < -0.20): {n_frag_favors_true} ({n_frag_favors_true/len(df198)*100:.1f}%)")
print(f"   MetFrag favored DECOY (delta_frag > 0.20): {n_frag_favors_decoy} ({n_frag_favors_decoy/len(df198)*100:.1f}%)")
print(f"   MetFrag inconclusive / tied (|delta_frag| <= 0.20): {n_frag_tie} ({n_frag_tie/len(df198)*100:.1f}%)")

# 4. Analog Misdirection
n_analog_favors_decoy = (df198['delta_analog'] >= 0.05).sum()
print(f"4. Shifted Analog favored DECOY (delta_analog >= 0.05): {n_analog_favors_decoy} ({n_analog_favors_decoy/len(df198)*100:.1f}%)")

# 5. Isomer and Isobaric breakdown
n_isomers = df198['is_isomer'].sum()
n_isobars = ((~df198['is_isomer']) & (~df198['is_same_formula'])).sum()
print(f"5. Structural Relationship:")
print(f"   Exact Formula Constitutional / Stereoisomers: {n_isomers} ({n_isomers/len(df198)*100:.1f}%)")
print(f"   Isobaric Formula Overlap (Different formula within 8.5 ppm): {n_isobars} ({n_isobars/len(df198)*100:.1f}%)")
print(f"   Sum of Isomers + Isobars: {n_isomers + n_isobars} ({(n_isomers + n_isobars)/len(df198)*100:.1f}%)")

# 6. Candidate Pool Crowding
print(f"6. Candidate Pool Density in the 198 Errors:")
print(f"   Median pool size: {df198['n_cands'].median():.0f}")
print(f"   Mean pool size: {df198['n_cands'].mean():.1f}")
print(f"   Pool size >= 50: {(df198['n_cands'] >= 50).sum()} ({(df198['n_cands'] >= 50).mean()*100:.1f}%)")
print(f"   Pool size >= 100: {(df198['n_cands'] >= 100).sum()} ({(df198['n_cands'] >= 100).mean()*100:.1f}%)")
print(f"   Pool size >= 200: {(df198['n_cands'] >= 200).sum()} ({(df198['n_cands'] >= 200).mean()*100:.1f}%)")
