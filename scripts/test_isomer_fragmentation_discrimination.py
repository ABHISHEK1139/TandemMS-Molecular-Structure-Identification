"""Test in-silico bond-cleavage fragmentation on the diagnosed regioisomer pairs."""
import json
import os
import sys
import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'artifacts', 'ref_datasets', 'v4b', 'code'))
from casmi import frag, chem

def main():
    holdout = 'artifacts/timstoof_holdout'
    q = pd.read_parquet(f'{holdout}/queries.parquet')
    recs = [json.loads(l) for l in open(f'{holdout}/records.jsonl')]
    mols = list(q.groupby('molecule_id'))[:50]

    # Target indices from previous diagnosis: 5, 28, 37, 41, 47
    target_indices = [5, 28, 37, 41, 47]

    print("\n" + "="*80)
    print("TESTING IN-SILICO FRAGMENTATION ON REGIOISOMER CONFUSIONS")
    print("="*80)

    truth_by_mid = {r['key14']: r for r in recs}

    for idx in target_indices:
        mid, sub = mols[idx]
        key14 = mid.rsplit('_', 1)[0]
        rec = truth_by_mid[key14]
        truth_smi = rec['smiles']
        
        # Read the diagnosed rank 1 candidate
        # We know for idx=5, 47 etc what the Rank 1 candidate was from previous script
        # Let's get the candidate list
        peaks = [(np.asarray(r.ms2_mzs, dtype=np.float64), 
                  np.asarray(r.ms2_normalized_intensities, dtype=np.float64), 
                  str(r.adduct)) 
                 for r in sub.itertuples()]

        # Generate fragments for truth
        truth_frags = frag.fragments_for_smiles(truth_smi, max_depth=2)
        truth_feat = frag.frag_features(truth_frags, peaks, tol_da=0.005, tol_ppm=10.0, hshift=2)

        print(f"\nMolecule {idx} ({mid}):")
        print(f"  Truth SMILES: {truth_smi}")
        print(f"  Truth Fragment Explanation Feats [max_int, mean_int, cnt, top10, strict_int]:")
        print(f"    {np.round(truth_feat, 4)}")

        # Also let's check for the decoy isomer:
        if idx == 5:
            decoy_smi = "NC(=O)Cc1ccc(NC2CC(=O)N(CCc3ccccc3F)C2=O)cc1"  # ortho vs para
        elif idx == 28:
            decoy_smi = "Cc1nc(C2CCCN(C(=O)c3ccn(C)c(=O)c3)C2)sc1C"
        elif idx == 37:
            decoy_smi = "CCn1nccc1N1CCCC(NS(=O)(=O)CC2(C#N)CC2)C1=O"
        elif idx == 41:
            decoy_smi = "CC(C)NC(=O)c1cnn2c1CC(CNC(=O)Cc1cccc(Cl)c1)CC2"
        elif idx == 47:
            decoy_smi = "Cc1cc(Cl)ccc1OCCCC(=O)Nc1ccncc1"  # 4-pyridine vs 3-pyridine
        else:
            decoy_smi = None

        if decoy_smi:
            decoy_frags = frag.fragments_for_smiles(decoy_smi, max_depth=2)
            decoy_feat = frag.frag_features(decoy_frags, peaks, tol_da=0.005, tol_ppm=10.0, hshift=2)
            print(f"  Decoy SMILES: {decoy_smi}")
            print(f"  Decoy Fragment Explanation Feats:")
            print(f"    {np.round(decoy_feat, 4)}")
            delta = truth_feat[1] - decoy_feat[1]  # mean_int_frac delta
            print(f"  Delta Mean Explained Intensity (Truth - Decoy): {delta:+.4f} ({'TRUTH WINS!' if delta > 0 else 'DECOY WINS' if delta < 0 else 'TIE'})")

if __name__ == '__main__':
    main()
