import sys
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import pyarrow.parquet as pq
from rdkit import Chem
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'vendor/DreaMS'))

# Alias msml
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

from dreams.api import dreams_predictions, PreTrainedModel, DreaMSModel

CKPT_PATH = ROOT / "vendor/DreaMS/dreams/models/pretrained/ssl_model.ckpt"

def to_mgf(spectra_list, filename):
    with open(filename, 'w') as f:
        for spec in spectra_list:
            f.write("BEGIN IONS\n")
            p_mz = spec.get('precursor_mz', 0.0)
            f.write(f"PEPMASS={p_mz}\n")
            if 'charge' in spec:
                f.write(f"CHARGE={spec['charge']}\n")
            mzs = spec['peaks_mz']
            ints = spec['peaks_intensity']
            for mz, inty in zip(mzs, ints):
                f.write(f"{mz} {inty}\n")
            f.write("END IONS\n")

if __name__ == '__main__':
    print("Loading queries and candidates...")
    eval_queries = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    
    # Process queries
    queries_sub = []
    for _, row in eval_queries.head(20).iterrows():
        queries_sub.append({
            "inchikey14": row["true_inchikey14"],
            "precursor_mz": row["observed_precursor_mz"],
            "adduct": row["observed_adduct"],
            "peaks_mz": row["observed_ms2_mzs"],
            "peaks_intensity": row["observed_ms2_intensities"]
        })
    
    query_iks = [q["inchikey14"] for q in queries_sub]
    
    # Load candidate union
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    
    from src.core.preprocessing_v3 import neutral_mass
    cand_mass = cands_df["exact_mass"].values
    cand_iks = cands_df["inchikey14"].values
    
    cands_to_embed = set()
    query_to_cands = []
    
    for q in queries_sub:
        m0 = neutral_mass(float(q['precursor_mz']), q["adduct"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
        q_cands = cand_iks[cands_idx]
        query_to_cands.append(q_cands)
        cands_to_embed.update(q_cands)
        
    print(f"Extracted {len(cands_to_embed)} unique candidate InChIKeys for {len(queries_sub)} queries.")
    
    # Load reference spectra
    print("Loading reference spectra...")
    ref_df = pd.read_parquet(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    ref_sub = ref_df[ref_df["inchikey14"].isin(cands_to_embed)]
    print(f"Found {len(ref_sub)} reference spectra.")
    
    ref_sub = ref_sub.sort_values("n_supporting_spectra", ascending=False).drop_duplicates(subset=["inchikey14"])
    print(f"Unique candidate reference spectra: {len(ref_sub)}")
    
    ref_records = ref_sub.to_dict('records')
    ref_ik_list = [r["inchikey14"] for r in ref_records]
    
    # Write to MGF
    print("Writing MGFs...")
    os.makedirs("artifacts", exist_ok=True)
    to_mgf(queries_sub, "artifacts/c_fm0_queries.mgf")
    to_mgf(ref_records, "artifacts/c_fm0_refs.mgf")
    
    # Extract Embeddings
    print("Extracting DreaMS embeddings...")
    import warnings
    warnings.filterwarnings('ignore')
    t0 = time.time()
    
    model = PreTrainedModel.from_ckpt(CKPT_PATH, DreaMSModel, n_highest_peaks=100)
    
    q_embs = dreams_predictions(model_ckpt=model, spectra="artifacts/c_fm0_queries.mgf", model_cls=DreaMSModel, store_preds=False)
    r_embs = dreams_predictions(model_ckpt=model, spectra="artifacts/c_fm0_refs.mgf", model_cls=DreaMSModel, store_preds=False)
    
    if torch.is_tensor(q_embs): q_embs = q_embs.cpu().numpy()[:, 0, :]
    if torch.is_tensor(r_embs): r_embs = r_embs.cpu().numpy()[:, 0, :]
    if q_embs.ndim == 3: q_embs = q_embs[:, 0, :]
    if r_embs.ndim == 3: r_embs = r_embs[:, 0, :]
    
    print(f"Extraction complete in {time.time()-t0:.2f}s")
    
    # Evaluate
    print("\n--- DreaMS Zero-Shot Ranking ---")
    correct_top1 = 0
    correct_top10 = 0
    total = 0
    for i, q in enumerate(queries_sub):
        target_ik = query_iks[i]
        cands = query_to_cands[i]
        
        cand_indices = [j for j, ik in enumerate(ref_ik_list) if ik in cands]
        if len(cand_indices) == 0:
            continue
            
        c_embs = r_embs[cand_indices]
        c_iks = [ref_ik_list[j] for j in cand_indices]
        
        q_vec = q_embs[i:i+1]
        sims = cosine_similarity(q_vec, c_embs)[0]
        
        sort_idx = np.argsort(sims)[::-1]
        ranked_iks = [c_iks[idx] for idx in sort_idx]
        
        if target_ik in ranked_iks:
            total += 1
            rank = ranked_iks.index(target_ik) + 1
            if rank == 1: correct_top1 += 1
            if rank <= 10: correct_top10 += 1
            print(f"Query {i+1:02d} Target: {target_ik} | Rank: {rank}/{len(ranked_iks)} | Sim: {sims[sort_idx[rank-1]]:.3f}")
        else:
            print(f"Query {i+1:02d} Target: {target_ik} NOT IN CANDIDATE REFS")

    print(f"\nZero-Shot Summary: Top-1: {correct_top1}/{total}, Top-10: {correct_top10}/{total}")
    print("="*60)
    print("DreaMS Representation Audit Complete.")
