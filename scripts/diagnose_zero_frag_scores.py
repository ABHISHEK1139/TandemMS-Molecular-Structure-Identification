"""Diagnose why TruthFrag was 0.0000 for specific molecules."""
import json
import os
import sys
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
from casmi import frag

holdout = 'artifacts/timstoof_holdout'
q = pd.read_parquet(f'{holdout}/queries.parquet')
recs = [json.loads(l) for l in open(f'{holdout}/records.jsonl')]
recs_dict = {r['key14']: r for r in recs}

zero_mids = [
    'AJNKWAOXAORSRU_17',
    'AYDPECUOCCTWKL_17',
    'BKAWKEHLZRWHMQ_17',
    'CHPTVUYVEFXZFG_17',
    'CNCZVEAFHKNHAP_17',
    'CSFJOEAGQKDBLU_17'
]

for mid in zero_mids:
    sub = q[q['molecule_id'] == mid]
    rec = recs_dict.get(mid.rsplit('_', 1)[0])
    tsmi = rec.get('smiles', '')
    print(f"\nAnalyzing {mid}:")
    print(f"Truth SMILES: {tsmi}")
    
    # 1. Mol graph and bond count
    g = frag.mol_graph(tsmi)
    if g is None:
        print("  ERROR: mol_graph returned None!")
        continue
    w, bonds = g
    print(f"  Atom count: {len(w)}, Bond count: {len(bonds)}")
    
    # 2. Fragments generated
    frags = frag.fragments_for_smiles(tsmi, max_depth=2)
    print(f"  Fragments generated: {len(frags)} (min mass: {frags.min():.2f}, max mass: {frags.max():.2f})")
    
    # 3. Spectra check
    for r in sub.itertuples():
        mzs = np.asarray(r.ms2_mzs, np.float64)
        its = np.asarray(r.ms2_normalized_intensities, np.float64)
        adduct = r.adduct
        prec = float(r.precursor_mz)
        print(f"  Spectrum: adduct={adduct}, prec={prec:.4f}, peaks={len(mzs)}")
        if len(mzs) > 0:
            print(f"    Top 5 peaks m/z: {mzs[:5]}")
            print(f"    Top 5 peaks int: {its[:5]}")
            
            # Check explain_peaks
            w_arr = np.asarray(its, np.float64)
            for d in frag.ion_deltas(adduct):
                ok = frag.explain_peaks(frags, mzs, w_arr, d, hshift_max=2, tol_da=0.005, tol_ppm=10.0)
                explained_int = w_arr[ok].sum() / max(w_arr.sum(), 1e-12)
                print(f"    Ion delta: {d:.4f} -> Explained peaks: {ok.sum()}/{len(mzs)}, Explained intensity: {explained_int:.4f}")
