import sys
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'vendor/DreaMS'))

# 1. Alias legacy msml namespaces
import dreams
import dreams.models
import dreams.models.dreams
import dreams.models.dreams.dreams
import dreams.utils
import dreams.utils.spectra
import dreams.utils.data
import dreams.utils.dformats
import dreams.utils.mols
import dreams.utils.io

sys.modules['msml'] = dreams
sys.modules['msml.models'] = dreams.models
sys.modules['msml.models.dreams'] = dreams.models.dreams
sys.modules['msml.models.dreams.dreams'] = dreams.models.dreams.dreams
sys.modules['msml.utils'] = dreams.utils
sys.modules['msml.utils.spectra'] = dreams.utils.spectra
sys.modules['msml.utils.data'] = dreams.utils.data
sys.modules['msml.utils.dformats'] = dreams.utils.dformats
sys.modules['msml.utils.mols'] = dreams.utils.mols
sys.modules['msml.utils.io'] = dreams.utils.io

from dreams.api import dreams_predictions, DreaMSModel

# 2. Setup paths and parameters
CKPT_PATH = ROOT / "vendor/DreaMS/dreams/models/pretrained/ssl_model.ckpt"

def to_mgf(spectra_list, filename):
    with open(filename, 'w') as f:
        for spec in spectra_list:
            f.write("BEGIN IONS\n")
            f.write(f"PEPMASS={spec['precursor_mz']}\n")
            if 'charge' in spec:
                f.write(f"CHARGE={spec['charge']}\n")
            
            mzs = spec['peaks_mz']
            ints = spec['peaks_intensity']
            for mz, inty in zip(mzs, ints):
                f.write(f"{mz} {inty}\n")
            f.write("END IONS\n")

if __name__ == '__main__':
    print("="*60)
    print(" C-FM0: DreaMS Foundation Representation Audit")
    print("="*60)

    # A. Load Queries
    print("Loading queries...")
    eval_queries = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet").to_dict('records')
    gnps_df = pd.read_parquet(ROOT / "artifacts/external/gnps_spectra.parquet")
    gnps_queries = []
    for _, row in gnps_df.head(70).iterrows(): # Just take 70 for representation test
        gnps_queries.append({
            "spectrum_id": row.get("spectrum_id", "GNPS"),
            "precursor_mz": row["precursor_mz"],
            "peaks_mz": row["peaks_mz"],
            "peaks_intensity": row["peaks_intensity"]
        })
    all_queries = eval_queries + gnps_queries
    # Just take a subset (e.g. 50 queries) to test extraction speed
    all_queries = all_queries[:50]
    print(f"Testing extraction on {len(all_queries)} queries.")

    to_mgf(all_queries, "artifacts/temp_queries.mgf")
    
    t0 = time.time()
    # 1024-d backbone extraction
    preds = dreams_predictions(
        model_ckpt=str(CKPT_PATH),
        spectra="artifacts/temp_queries.mgf",
        model_cls=DreaMSModel,
        store_preds=False
    )
    if torch.is_tensor(preds):
        preds = preds.cpu().numpy()
    
    t1 = time.time()
    print(f"Extracted {preds.shape} DreaMS embeddings in {t1 - t0:.2f}s!")
    
    np.save("artifacts/c_fm0_query_embeddings.npy", preds)
    print("Saved query embeddings to artifacts/c_fm0_query_embeddings.npy")
    print("Audit environment is fully functional!")
