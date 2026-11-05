import sys
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import pickle
from pyteomics import mass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def neutral_mass(mz, adduct):
    proton = mass.calculate_mass(formula='H+')
    if adduct == '[M+H]+': return mz - proton
    elif adduct == '[M-H]-': return mz + proton
    elif adduct == '[M+Na]+': return mz - 22.989769
    elif adduct == '[M]+': return mz
    else: return mz - proton

class MSAlign(nn.Module):
    def __init__(self, d_spec=1024, d_mol=384, d_proj=256):
        super().__init__()
        self.spec_proj = nn.Sequential(
            nn.Linear(d_spec, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, d_proj)
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(d_mol, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, d_proj)
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, spec_embs, mol_embs):
        z_s = F.normalize(self.spec_proj(spec_embs), p=2, dim=-1)
        z_m = F.normalize(self.mol_proj(mol_embs), p=2, dim=-1)
        return z_s, z_m

if __name__ == '__main__':
    print("Loading features and metadata...")
    q_embs = np.load(ROOT / "artifacts/fm1/q_embs.npy")
    q_ids = np.load(ROOT / "artifacts/fm1/q_ids.npy", allow_pickle=True)
    c_embs = np.load(ROOT / "artifacts/fm1/c_embs.npy")
    c_iks = np.load(ROOT / "artifacts/fm1/c_iks.npy", allow_pickle=True)
    
    query_meta = pd.read_parquet(ROOT / "artifacts/fm1/query_meta_split.parquet")
    
    model = MSAlign().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "artifacts/fm1/fm1_b_weights.pt", map_location=DEVICE))
    model.eval()
    
    print("Computing molecular projections...")
    c_embs_tensor = torch.tensor(c_embs, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        c_proj = F.normalize(model.mol_proj(c_embs_tensor), p=2, dim=-1).cpu().numpy()
        
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass_map = dict(zip(cands_df["inchikey14"], cands_df["exact_mass"]))
    cand_mass = np.array([cand_mass_map.get(ik, 0) for ik in c_iks])
    
    bench_a = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    bench_a['query_id'] = bench_a['query_id'].astype(str)
    
    val_meta = query_meta[query_meta['is_val'] == True].copy()
    val_meta = pd.merge(val_meta, bench_a[['query_id', 'observed_adduct']], on='query_id', how='left')
    
    q_id_map = {qid: i for i, qid in enumerate(q_ids)}
    
    results = []
    dump_data = []
    print(f"Evaluating {len(val_meta)} validation queries...")
    for idx, row in tqdm(val_meta.iterrows(), total=len(val_meta)):
        target_ik = row['true_inchikey14']
        q_idx = q_id_map[row['query_id']]
        q_emb = q_embs[q_idx]
        
        adduct = row.get('observed_adduct')
        if pd.isna(adduct): adduct = '[M+H]+'
        
        m0 = neutral_mass(row['precursor_mz'], adduct)
        if not np.isfinite(m0) or m0 <= 0: continue
            
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0:
            cands_idx = np.where(diffs <= 30.0)[0]
            
        # Do not force target inject!
        
        if len(cands_idx) == 0:
            results.append({'query_id': row['query_id'], 'group': row['group'], 'rank': 9999, 'pool_size': 0, 'target_found': False})
            continue
            
        c_subset = c_proj[cands_idx]
        c_iks_subset = c_iks[cands_idx]
        
        with torch.no_grad():
            q_t = torch.tensor(q_emb, dtype=torch.float32).to(DEVICE).unsqueeze(0)
            z_s = F.normalize(model.spec_proj(q_t), p=2, dim=-1).cpu().numpy()[0]
            
        sims = np.dot(c_subset, z_s)
        
        sort_idx = np.argsort(sims)[::-1]
        ranked_iks = c_iks_subset[sort_idx].tolist()
        
        try:
            rank = ranked_iks.index(target_ik) + 1
            found = True
        except ValueError:
            rank = 9999
            found = False
            
        results.append({
            'query_id': row['query_id'],
            'group': row['group'],
            'rank': rank,
            'pool_size': len(cands_idx),
            'target_found': found
        })
        dump_data.append({
            'query_id': row['query_id'],
            'c_iks': c_iks_subset,
            'sims': sims
        })
        
    df_res = pd.DataFrame(results)
    df_res.to_parquet(ROOT / 'artifacts/fm1/eval_results_c.parquet')
    
    with open(ROOT / 'artifacts/fm1/c_fm1_sim_cache_c.pkl', 'wb') as f:
        pickle.dump(dump_data, f)
        
    print("\nFM1.1 Evaluate Complete. Cache saved.")
