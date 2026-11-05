import json, os, sys, hashlib, glob
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# Mock paths using artifacts/kernel_out_v50
root = Path('artifacts/kernel_out_v50')
input_root = Path('artifacts/ref_datasets')

ev_path = root / 'frozen_candidate_evidence.parquet'
q_path = root / 'effective_query_spectra.parquet'

print('Testing evidence loading...')
ev = pd.read_parquet(ev_path)
print(f'Loaded evidence: {len(ev)} rows, cols={ev.columns.tolist()}')

# Verify lib_hits for sovereign shield
lib_hits = set()
if 'library_max' in ev.columns:
    lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())
print(f'Sovereign shield lib_hits: {len(lib_hits)} molecules')

# Verify query polarity mapping
pol_map = {}
if q_path.is_file():
    q_df = pd.read_parquet(q_path)
    for mid, g in q_df.groupby('molecule_id'):
        modes = set(g['ionization_mode'].astype(str))
        pol_map[str(mid)] = 'positive' if 'positive' in modes else ('negative' if 'negative' in modes else 'unknown')
print(f'Query polarity mapping: {len(pol_map)} molecules mapped')

# Test cinfo build
evidence_by_mid = {}
# Build map of (baseline_rank, neural_rank, k14, library_max, engine2_rank)
ev_by_mid = {}
for mid, g in ev.groupby('molecule_id', sort=False):
    c_dict = {}
    for r in g.itertuples():
        # smiles, metric_key, baseline_rank, library_max, engine2_rank
        k14 = getattr(r, 'metric_key', '') or ''
        br = getattr(r, 'baseline_rank', 25)
        lmax = getattr(r, 'library_max', 0.0) or 0.0
        e2r = getattr(r, 'engine2_rank', 0) or 0
        c_dict[r.smiles] = (int(br), int(br), k14, float(lmax), int(e2r))
    ev_by_mid[str(mid)] = c_dict

print(f'Evidence dict built for {len(ev_by_mid)} molecules.')
print('Test passed successfully!')
