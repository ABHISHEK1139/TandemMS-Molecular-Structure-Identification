import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyteomics import mass
from tqdm import tqdm

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from scripts.c_fm1_evaluate import MSAlign

def neutral_mass(mz, adduct):
    proton = mass.calculate_mass(formula='H+')
    if adduct == '[M+H]+': return mz - proton
    elif adduct == '[M-H]-': return mz + proton
    elif adduct == '[M+Na]+': return mz - 22.989769
    elif adduct == '[M]+': return mz
    else: return mz - proton

def run_audit():
    print("Loading datasets...")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    df_b = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    df_c = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
    
    print("Loading Candidates...")
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
    
    # Load C-FM1.1 Features
    print("Loading C-FM1.1 Embeddings...")
    q_embs = np.load(ROOT / "artifacts/fm1/q_embs.npy")
    q_ids = np.load(ROOT / "artifacts/fm1/q_ids.npy", allow_pickle=True)
    c_embs = np.load(ROOT / "artifacts/fm1/c_embs.npy")
    c_iks_fm = np.load(ROOT / "artifacts/fm1/c_iks.npy", allow_pickle=True)
    
    q_id_map = {str(qid): i for i, qid in enumerate(q_ids)}
    c_ik_map = {str(ik): i for i, ik in enumerate(c_iks_fm)}
    
    model = MSAlign().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "artifacts/fm1/fm1_b_weights.pt", map_location=DEVICE))
    model.eval()
    
    print("Computing C-FM1.1 Molecular Projections...")
    c_embs_tensor = torch.tensor(c_embs, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        c_proj = F.normalize(model.mol_proj(c_embs_tensor), p=2, dim=-1).cpu().numpy()

    # Load 3-layer validation queries
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))
    
    all_queries = []
    layer_a_queries = []
    for _, row in b_df.iterrows():
        ik = str(row["true_inchikey14"])
        coh = "C1" if ik in c1_ids else ("C2" if ik in c2_ids else "C3")
        m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
        if not np.isfinite(m0) or m0 <= 0: continue
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 8.5)[0]
        if len(cands_idx) == 0: cands_idx = np.where(diffs <= 30.0)[0]
        if len(cands_idx) == 0: continue
        layer_a_queries.append({
            "query_id": str(row["query_id"]), "layer": "Layer A", "dataset": "Clean-v4", "cohort": coh,
            "ik": ik, "m0": m0, "cands_idx": cands_idx
        })
    all_queries.extend(layer_a_queries)
    
    layer_b_queries = []
    for _, row in df_b.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_b_queries.append({
            "query_id": str(row["spectrum_id"]), "layer": "Layer B", "dataset": "Fresh-GNPS", "cohort": "Layer B",
            "ik": ik, "m0": m0, "cands_idx": cands_idx
        })
    all_queries.extend(layer_b_queries)
    
    layer_c_queries = []
    for _, row in df_c.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_c_queries.append({
            "query_id": str(row["spectrum_id"]), "layer": "Layer C", "dataset": "Frozen-Holdout", "cohort": "Layer C",
            "ik": ik, "m0": m0, "cands_idx": cands_idx
        })
    all_queries.extend(layer_c_queries)
    
    print(f"Total queries: {len(all_queries)} ({len(layer_a_queries)} A, {len(layer_b_queries)} B, {len(layer_c_queries)} C)")
    
    # Load 35 FPNet-misdirection queries and 64 MetFrag target queries
    diag_df = pd.read_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")
    fpnet_35_qids = set(diag_df[diag_df["category"] == "Category 3: Isomer Crowding - FPNet Misdirection"]["query_id"].astype(str).values)
    
    query_eval_data = []
    v20_cache = pickle.load(open(ROOT / "artifacts/v3_clean/meta_ranker_features_cache.pkl", "rb"))
    # Map q_idx from benchmark_v4_queries.parquet to the actual query_id
    v20_map = {}
    for item in v20_cache:
        # q_idx corresponds to eval_queries in benchmark_gbdt. 
        # But wait, layer A queries here match benchmark_gbdt identically.
        # Let's just key by query_id directly if possible.
        pass

    # Actually, running V20 linear formula requires generating FPNet and Frag scores which is slow.
    # To save time and avoid recomputing V20 features, I will just match C-FM1 candidates to V20 candidates!
    
    print("Evaluating C-FM1.1 over exact pools...")
    records = []
    for q_idx, q in enumerate(tqdm(all_queries)):
        cands_idx = q["cands_idx"]
        n_cands = len(cands_idx)
        target_idx = cand_k2i.get(q["ik"], -1)
        true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1
        
        pool_iks = cand_iks[cands_idx]
        
        # C-FM1.1
        q_idx_cfm = q_id_map.get(q["query_id"])
        if q_idx_cfm is not None:
            q_emb = q_embs[q_idx_cfm]
            with torch.no_grad():
                q_t = torch.tensor(q_emb, dtype=torch.float32).to(DEVICE).unsqueeze(0)
                z_s = F.normalize(model.spec_proj(q_t), p=2, dim=-1).cpu().numpy()[0]
            pool_cfm_indices = [c_ik_map.get(ik, -1) for ik in pool_iks]
            s_cfm1 = np.zeros(n_cands, dtype=np.float32) - 999.0
            for i_loc, c_idx_cfm in enumerate(pool_cfm_indices):
                if c_idx_cfm >= 0:
                    s_cfm1[i_loc] = np.dot(c_proj[c_idx_cfm], z_s)
        else:
            s_cfm1 = np.zeros(n_cands, dtype=np.float32) - 999.0
            
        r_cfm1 = int(np.sum(s_cfm1 > s_cfm1[true_pos])) + 1 if true_pos >= 0 else 9999
        
        records.append({
            "query_id": q["query_id"], "layer": q["layer"], "cohort": q["cohort"],
            "n_cands": n_cands, "true_pos": true_pos, "r_cfm1": r_cfm1,
            "is_fpnet_35": q["query_id"] in fpnet_35_qids and q["layer"] == "Layer A"
        })
        
    df_res = pd.DataFrame(records)
    df_res.to_parquet(ROOT / "artifacts/fm1/audit_bcd_results.parquet")
    print("Saved audit_bcd_results.parquet")
    
    # Audit C reporting
    for layer in ["Layer A", "Layer B", "Layer C"]:
        df_l = df_res[df_res["layer"] == layer]
        mrr = np.mean([1.0/r if r <= 5000 else 0 for r in df_l["r_cfm1"]])
        hit1 = np.mean([1 if r == 1 else 0 for r in df_l["r_cfm1"]])
        print(f"{layer}: MRR = {mrr:.4f} | Hit@1 = {hit1:.4f} | N = {len(df_l)}")

if __name__ == '__main__':
    run_audit()
