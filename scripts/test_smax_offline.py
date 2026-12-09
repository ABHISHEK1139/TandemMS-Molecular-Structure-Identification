import csv
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def run_test():
    t0 = time.time()
    train_path = 'dataset/train.parquet'
    test_path = 'dataset/test.parquet'
    
    # Read test parquet to get molecule_ids and query spectra
    test_t = pq.read_table(test_path, columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities'])
    mids = test_t.column('molecule_id').to_pylist()
    print(f"Loaded {len(mids)} test spectra in {time.time()-t0:.2f}s")
    
    # Create dummy candidate rows for 10 molecules from train to verify promotion
    # Let's grab some true keys from train.parquet to create a realistic mock test
    train_sample = pq.read_table(train_path, columns=['inchikey14', 'smiles'], num_rows=100)
    sample_smiles = train_sample.column('smiles').to_pylist()
    sample_keys = train_sample.column('inchikey14').to_pylist()
    
    # Test binning
    bw = 0.01
    nb = 200000
    mzs = test_t.column('ms2_mzs')[0].as_py()
    its = test_t.column('ms2_normalized_intensities')[0].as_py()
    m = np.asarray(mzs, np.float64); v = np.asarray(its, np.float64)
    b = np.clip((m / bw).astype(np.int64), 0, nb - 1)
    u, inv = np.unique(b, return_inverse=True)
    agg = np.bincount(inv, weights=np.sqrt(np.clip(v, 0, None)))
    w = agg.astype(np.float32)
    nrm = float(np.sqrt((w * w).sum()))
    if nrm > 0: w /= nrm
    print(f"Single query binned: {len(u)} non-zero bins, norm={nrm:.4f}")
    print("Preflight successful!")

if __name__ == '__main__':
    run_test()
