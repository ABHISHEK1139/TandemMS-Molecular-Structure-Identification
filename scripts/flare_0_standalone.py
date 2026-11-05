import sys, torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from torch_geometric.data import Batch

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEVICE = torch.device('cuda')

from scripts.flare_0_train import FLARE0, smiles_to_graph, extract_peaks

print("Loading model...")
model = FLARE0().to(DEVICE)
model.load_state_dict(torch.load(ROOT / "artifacts/flare/flare0_weights.pt", map_location=DEVICE))
model.eval()

print("Loading data...")
bench_a = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
cand_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
cand_mass = cand_df["exact_mass"].values
cand_iks = cand_df["inchikey14"].values
cand_smis = cand_df["canonical_smiles"].values

ranks = []

for q_idx in tqdm(range(len(bench_a))):
    row = bench_a.iloc[q_idx]
    
    mz = row["observed_ms2_mzs"]
    intensity = row["observed_ms2_intensities"]
    p_mz = row["observed_precursor_mz"]
    target_ik = row["true_inchikey14"]
    
    m0 = float(row["observed_precursor_mz"])
    adduct = str(row["observed_adduct"])
    if adduct == "[M+H]+": m0 -= 1.007276
    elif adduct == "[M-H]-": m0 += 1.007276
    elif adduct == "[M+Na]+": m0 -= 22.989769
    
    diffs = np.abs(cand_mass - m0) / m0 * 1e6
    cands_idx = np.where(diffs <= 8.5)[0]
    if len(cands_idx) == 0:
        cands_idx = np.where(diffs <= 30.0)[0]
        
    if len(cands_idx) == 0:
        continue
        
    pool_iks = cand_iks[cands_idx]
    pool_smis = cand_smis[cands_idx]
    
    true_pos = -1
    for i, ik in enumerate(pool_iks):
        if ik == target_ik:
            true_pos = i
            break
            
    if true_pos < 0:
        ranks.append(9999)
        continue
        
    p_feat, p_mask = extract_peaks(mz, intensity, p_mz)
    p_feat = torch.tensor(p_feat).unsqueeze(0).to(DEVICE).expand(len(cands_idx), -1, -1)
    p_mask = torch.tensor(p_mask).unsqueeze(0).to(DEVICE).expand(len(cands_idx), -1)
    
    graphs = [smiles_to_graph(s) for s in pool_smis]
    b_g = Batch.from_data_list(graphs).to(DEVICE)
    
    with torch.no_grad():
        scores = model(p_feat, p_mask, b_g).cpu().numpy()
        
    rank = int(np.sum(scores > scores[true_pos])) + 1
    ranks.append(rank)

valid_ranks = [r for r in ranks if r < 9999]
mrr = np.mean([1.0/r for r in valid_ranks])
print(f"Standalone FLARE-0 MRR (Layer A): {mrr:.4f} over {len(valid_ranks)} valid queries")
