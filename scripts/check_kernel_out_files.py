import pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')

eq = pd.read_parquet('artifacts/kernel_out_v85_extlib/effective_query_spectra.parquet')
ev = pd.read_parquet('artifacts/kernel_out_v85_extlib/frozen_candidate_evidence.parquet')
print(f"eq rows: {len(eq)}, unique molecules: {eq['molecule_id'].nunique()}")
print(f"ev rows: {len(ev)}, unique molecules: {ev['molecule_id'].nunique()}")
print(f"ev columns: {list(ev.columns)}")
print("ev library_max summary:")
print(ev.groupby('molecule_id')['library_max'].first().describe())
