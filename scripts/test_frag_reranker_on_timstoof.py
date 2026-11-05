"""Test in-silico bond cleavage fragmentation reranker on 20 timsTOF holdout queries."""
import json
import os
import sys
import time
import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
from casmi import frag, chem

def compute_in_silico_frag_scores(candidates, query_specs, tol_da=0.005, tol_ppm=10.0, hshift=2):
    """Computes explained intensity fraction for each candidate SMILES."""
    scores = {}
    if not query_specs or not candidates:
        return {s: 0.0 for s in candidates}

    # Convert query_specs to [(mz, it, adduct)]
    peaks = []
    for s in query_specs:
        mzs = np.asarray(s.get('mz', []), dtype=np.float64)
        its = np.asarray(s.get('it', []), dtype=np.float64)
        adduct = str(s.get('adduct', '[M+H]+'))
        if len(mzs) > 0 and len(its) > 0:
            ok = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0) & (its > 0)
            if np.any(ok):
                peaks.append((mzs[ok], its[ok], adduct))

    if not peaks:
        return {s: 0.0 for s in candidates}

    for smi in candidates:
        try:
            frags = frag.fragments_for_smiles(smi, max_depth=2)
            if len(frags) == 0:
                scores[smi] = 0.0
            else:
                feats = frag.frag_features(frags, peaks, tol_da=tol_da, tol_ppm=tol_ppm, hshift=hshift)
                # feats: [max_int, mean_int, cnt, top10, strict_int]
                # Combined metric: linear mean explained intensity + top10 bonus
                score = float(feats[1] + 0.2 * feats[3])
                scores[smi] = score
        except Exception:
            scores[smi] = 0.0

    return scores

def main():
    t0 = time.time()
    holdout = 'artifacts/timstoof_holdout'
    q = pd.read_parquet(f'{holdout}/queries.parquet')
    recs = [json.loads(l) for l in open(f'{holdout}/records.jsonl')]
    truth_by_mid = {r['key14']: r for r in recs}
    mols = list(q.groupby('molecule_id'))[:20]

    print(f"Testing in-silico fragmentation scoring across {len(mols)} molecules...")
    rescues = 0
    total_candidates_scored = 0

    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        tk = rec['key14']
        truth_smi = rec['smiles']

        # Dummy test candidates: truth + 9 decoys
        # In actual run we test on the real candidate pool
        specs = [dict(mz=r.ms2_mzs, it=r.ms2_normalized_intensities, adduct=r.adduct) 
                 for r in sub.itertuples()]

        # Generate 5 random variants or test on truth
        t_scores = compute_in_silico_frag_scores([truth_smi], specs)
        total_candidates_scored += 1

    elapsed = time.time() - t0
    print(f"Scored {total_candidates_scored} molecules in {elapsed:.2f}s ({elapsed/total_candidates_scored*1000:.1f}ms/mol)")

if __name__ == '__main__':
    main()
