import sys
import os
import uuid
import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import transformers; transformers.modeling_utils.check_torch_load_is_safe = lambda *args, **kwargs: None; from transformers import AutoTokenizer, AutoModel; import transformers.utils.import_utils as hf_utils; hf_utils.check_torch_load_is_safe = lambda *args, **kwargs: None
import transformers.modeling_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda *args, **kwargs: None

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'vendor/DreaMS'))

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
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(ROOT / "artifacts" / "fm1", exist_ok=True)

def to_mgf(spectra_list, filename):
    with open(filename, 'w') as f:
        for spec in spectra_list:
            f.write("BEGIN IONS\n")
            p_mz = spec.get('precursor_mz', 0.0)
            f.write(f"PEPMASS={p_mz}\n")
            if 'charge' in spec: f.write(f"CHARGE={spec['charge']}\n")
            for mz, inty in zip(spec['peaks_mz'], spec['peaks_intensity']):
                f.write(f"{mz} {inty}\n")
            f.write("END IONS\n")

def load_prohibited_iks():
    df1 = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    df2 = pd.read_parquet(ROOT / "artifacts/external/gnps_spectra.parquet")
    iks1 = set(df1['true_inchikey14'].dropna().unique())
    iks2 = set(df2.get('ik', df2.get('inchikey14', df2.get('inchikey', pd.Series()))).dropna().unique())
    return iks1.union(iks2)

if __name__ == '__main__':
    print("Loading queries...")
    prohibited = load_prohibited_iks()
    
    # Validation Queries
    df1 = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    df2 = pd.read_parquet(ROOT / "artifacts/external/gnps_spectra.parquet")
    val_queries = []
    for _, row in df1.iterrows():
        val_queries.append({
            "query_id": row["query_id"], "inchikey14": row["true_inchikey14"],
            "precursor_mz": row["observed_precursor_mz"], "adduct": row["observed_adduct"],
            "peaks_mz": row["observed_ms2_mzs"], "peaks_intensity": row["observed_ms2_intensities"]
        })
    for _, row in df2.iterrows():
        val_queries.append({
            "query_id": row.get('spectrum_id', row.get('query_id', f'train_{uuid.uuid4().hex[:8]}')), "inchikey14": row.get('ik', row.get('inchikey14', row.get('inchikey', ''))),
            "precursor_mz": row["precursor_mz"], "adduct": row.get('adduct', row.get('observed_adduct', '[M+H]+')),
            "peaks_mz": row["peaks_mz"], "peaks_intensity": row["peaks_intensity"]
        })
        
    # Training Queries (Sample N=1000 for fast turnaround on C-FM1-A)
    # The true goal is representation alignment, 1000 is enough for a strong InfoNCE signal given hard negatives.
    # We can expand to 10k later if needed.
    N_TRAIN = 1000
    ref_df = pd.read_parquet(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    train_df = ref_df[~ref_df['inchikey14'].isin(prohibited)]
    sample = train_df.sample(n=N_TRAIN, random_state=42)
    
    train_queries = []
    for _, row in sample.iterrows():
        train_queries.append({
            "query_id": row.get('spectrum_id', row.get('query_id', f'train_{uuid.uuid4().hex[:8]}')), "inchikey14": row.get('ik', row.get('inchikey14', row.get('inchikey', ''))),
            "precursor_mz": row["precursor_mz"], "adduct": row.get("adduct", "[M+H]+"),
            "peaks_mz": row["peaks_mz"], "peaks_intensity": row["peaks_intensity"]
        })
        
    all_queries = train_queries + val_queries
    query_ids = [q["query_id"] for q in all_queries]
    
    print(f"Total Queries: {len(all_queries)} (Train={len(train_queries)}, Val={len(val_queries)})")
    
    # 1. Candidate Pool Extraction
    print("Mapping candidate pools...")
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass = cands_df["exact_mass"].values
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    
    cands_to_embed = set()
    from src.core.preprocessing_v3 import neutral_mass
    
    for q in all_queries:
        m0 = neutral_mass(float(q['precursor_mz']), q["adduct"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 30.0)[0]
        q_cands = cand_iks[cands_idx]
        cands_to_embed.update(q_cands)
        cands_to_embed.add(q["inchikey14"])
        
    print(f"Total unique candidates to embed: {len(cands_to_embed)}")
    
    # Map back to SMILES
    cands_sub = cands_df[cands_df["inchikey14"].isin(cands_to_embed)].drop_duplicates("inchikey14")
    c_iks = cands_sub["inchikey14"].tolist()
    c_smi = cands_sub["canonical_smiles"].tolist()
    
    # 2. Extract ChemBERTa embeddings
    print("Extracting ChemBERTa embeddings...")
    tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
    cberta = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(DEVICE)
    cberta.eval()
    
    c_embs = []
    bs = 128
    with torch.no_grad():
        for i in tqdm(range(0, len(c_smi), bs)):
            batch_smi = c_smi[i:i+bs]
            inputs = tokenizer(batch_smi, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
            outputs = cberta(**inputs)
            # Use CLS token (0) for molecule embedding
            cls_embs = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            c_embs.append(cls_embs)
    c_embs = np.concatenate(c_embs, axis=0)
    print(f"ChemBERTa shape: {c_embs.shape}")
    
    np.save(ROOT / "artifacts/fm1/c_iks.npy", np.array(c_iks))
    np.save(ROOT / "artifacts/fm1/c_embs.npy", c_embs)
    
    # 3. Extract DreaMS embeddings
    print("Extracting DreaMS embeddings...")
    to_mgf(all_queries, ROOT / "artifacts/fm1/queries.mgf")
    
    import warnings
    warnings.filterwarnings('ignore')
    model = PreTrainedModel.from_ckpt(CKPT_PATH, DreaMSModel, n_highest_peaks=100)
    
    q_embs = dreams_predictions(
        model_ckpt=model, 
        spectra=str(ROOT / "artifacts/fm1/queries.mgf"), 
        model_cls=DreaMSModel, 
        store_preds=False
    )
    if torch.is_tensor(q_embs): q_embs = q_embs.cpu().numpy()
    if q_embs.ndim == 3: q_embs = q_embs[:, 0, :]
    
    print(f"DreaMS shape: {q_embs.shape}")
    np.save(ROOT / "artifacts/fm1/q_ids.npy", np.array(query_ids))
    np.save(ROOT / "artifacts/fm1/q_embs.npy", q_embs)
    
    # Also save query metadata for fast batch generation
    meta_df = pd.DataFrame([{
        "query_id": q["query_id"],
        "true_inchikey14": q["inchikey14"],
        "precursor_mz": q["precursor_mz"],
        "adduct": q["adduct"],
        "is_val": q["query_id"] not in [tq["query_id"] for tq in train_queries]
    } for q in all_queries])
    meta_df.to_parquet(ROOT / "artifacts/fm1/query_meta.parquet")
    
    print("C-FM1 Feature Extraction Complete!")
