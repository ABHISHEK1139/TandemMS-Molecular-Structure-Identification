import sys
import os
import time
sys.path.append('vendor/DreaMS')

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm import tqdm
from dreams.api import dreams_embeddings

def to_mgf(spectra_list, filename):
    with open(filename, 'w') as f:
        for spec in spectra_list:
            f.write("BEGIN IONS\n")
            f.write(f"PEPMASS={spec['precursor_mz']}\n")
            if 'charge' in spec:
                f.write(f"CHARGE={spec['charge']}\n")
            if 'smiles' in spec:
                f.write(f"SMILES={spec['smiles']}\n")
            if 'title' in spec:
                f.write(f"TITLE={spec['title']}\n")
            
            mzs = spec['peaks_mz']
            ints = spec['peaks_intensity']
            for mz, inty in zip(mzs, ints):
                f.write(f"{mz} {inty}\n")
            f.write("END IONS\n")

if __name__ == '__main__':
    print("Loading GNPS subset...")
    gnps_df = pd.read_parquet("artifacts/external/gnps_spectra.parquet").head(10)

    spectra_list = []
    for i, row in gnps_df.iterrows():
        spectra_list.append({
            'title': str(row['spectrum_id']),
            'precursor_mz': float(row['precursor_mz']),
            'peaks_mz': row['peaks_mz'],
            'peaks_intensity': row['peaks_intensity']
        })
    
    print("Writing to MGF...")
    to_mgf(spectra_list, 'test_gnps.mgf')
    
    print("Running dreams_embeddings...")
    t0 = time.time()
    preds = dreams_embeddings('test_gnps.mgf', store_embs=False)
    t1 = time.time()
    print(f"DreaMS embeddings computed in {t1 - t0:.2f}s!")
    print(f"Predictions shape: {preds.shape}")
