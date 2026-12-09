import pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')

ev = pd.read_parquet('artifacts/kernel_out_v85_extlib/frozen_candidate_evidence.parquet')
lib_max = ev.groupby('molecule_id')['library_max'].first()
print(f"Total molecules: {len(lib_max)}")
print(f"lib_max > 0: {(lib_max > 0).sum()}")
print(f"lib_max >= 0.50: {(lib_max >= 0.50).sum()}")
print(f"lib_max >= 0.75: {(lib_max >= 0.75).sum()}")
print(f"lib_max >= 0.80: {(lib_max >= 0.80).sum()}")
print(f"lib_max >= 0.825: {(lib_max >= 0.825).sum()}")
print(f"lib_max >= 0.85: {(lib_max >= 0.85).sum()}")
print(f"lib_max >= 0.90: {(lib_max >= 0.90).sum()}")
print(f"lib_max == 1.0: {(lib_max == 1.0).sum()}")
print("\nMolecules with lib_max > 0:")
for mid, val in lib_max[lib_max > 0].items():
    print(f"  {mid}: {val:.4f}")
