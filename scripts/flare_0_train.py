import os, sys, json, time, pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
from rdkit import Chem

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv
from torch_geometric.utils import to_dense_batch
from pyteomics import mass

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ATOM_TYPES = [1, 6, 7, 8, 9, 15, 16, 17, 35]

def smiles_to_graph(smi: str) -> Data:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return Data(x=torch.zeros((1, 9), dtype=torch.float32), edge_index=torch.zeros((2, 0), dtype=torch.long))
    
    atom_feats = []
    for atom in m.GetAtoms():
        z = atom.GetAtomicNum()
        deg = atom.GetDegree()
        charge = atom.GetFormalCharge()
        aromatic = 1.0 if atom.GetIsAromatic() else 0.0
        num_h = atom.GetTotalNumHs()
        z_idx = ATOM_TYPES.index(z) if z in ATOM_TYPES else 9
        feat = [
            float(z_idx), float(deg), float(charge), float(aromatic), float(num_h),
            float(atom.GetMass()), float(atom.GetHybridization()), float(atom.IsInRing()), 1.0
        ]
        atom_feats.append(feat)
    
    x = torch.tensor(atom_feats, dtype=torch.float32)
    edges = []
    edge_feats = []
    for bond in m.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        b_type = float(bond.GetBondTypeAsDouble())
        aromatic = 1.0 if bond.GetIsAromatic() else 0.0
        conj = 1.0 if bond.GetIsConjugated() else 0.0
        ring = 1.0 if bond.IsInRing() else 0.0
        ef = [b_type, aromatic, conj, ring]
        edges.append([i, j])
        edge_feats.append(ef)
        edges.append([j, i])
        edge_feats.append(ef)
        
    if len(edges) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 4), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
        
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def extract_peaks(mzs, ints, p_mz, max_peaks=64):
    if len(mzs) == 0:
        return np.zeros((max_peaks, 5), dtype=np.float32), np.ones(max_peaks, dtype=bool)
    sort_idx = np.argsort(ints)[::-1][:max_peaks]
    mzs = mzs[sort_idx]
    ints = ints[sort_idx]
    
    sort_mz_idx = np.argsort(mzs)
    mzs = mzs[sort_mz_idx]
    ints = ints[sort_mz_idx]
    
    norm_ints = ints / (np.max(ints) + 1e-6)
    sqrt_ints = np.sqrt(norm_ints)
    rel_mzs = mzs / (p_mz + 1e-6)
    nl_mzs = p_mz - mzs
    
    valid_len = len(mzs)
    feats = np.zeros((max_peaks, 5), dtype=np.float32)
    mask = np.ones(max_peaks, dtype=bool)
    
    feats[:valid_len, 0] = mzs
    feats[:valid_len, 1] = norm_ints
    feats[:valid_len, 2] = sqrt_ints
    feats[:valid_len, 3] = rel_mzs
    feats[:valid_len, 4] = nl_mzs
    mask[:valid_len] = False
    
    return feats, mask

class FLARE0Dataset(Dataset):
    def __init__(self, df_ref, cands_df):
        self.df_ref = df_ref
        self.cands_df = cands_df
        
        print("Sorting candidates by mass for fast negative mining...")
        cands_df = cands_df.sort_values(by="exact_mass")
        self.cand_masses = cands_df["exact_mass"].values
        self.cand_iks = cands_df["inchikey14"].values
        self.cand_smiles = cands_df["canonical_smiles"].values
        
        self.mzs = df_ref["peaks_mz"].values
        self.ints = df_ref["peaks_intensity"].values
        self.p_mzs = df_ref["precursor_mz"].values
        self.iks = df_ref["inchikey14"].values
        self.smiles = df_ref["normalized_smiles"].values
        self.neutral_masses = df_ref["neutral_mass"].values

    def __len__(self):
        return len(self.df_ref)
        
    def __getitem__(self, idx):
        mz = self.mzs[idx]
        intensity = self.ints[idx]
        p_mz = self.p_mzs[idx]
        target_ik = self.iks[idx]
        target_smi = self.smiles[idx]
        nm = self.neutral_masses[idx]
        
        peaks_feat, peaks_mask = extract_peaks(mz, intensity, p_mz)
        g_pos = smiles_to_graph(target_smi)
        
        # Hard Negative Mining (15 ppm)
        low_m = nm * (1 - 15e-6)
        high_m = nm * (1 + 15e-6)
        idx_start = np.searchsorted(self.cand_masses, low_m, side='left')
        idx_end = np.searchsorted(self.cand_masses, high_m, side='right')
        
        neg_smi = None
        if idx_end > idx_start:
            hard_cands_idx = np.arange(idx_start, idx_end)
            if len(hard_cands_idx) > 10:
                hard_cands_idx = np.random.choice(hard_cands_idx, 10, replace=False)
            
            valid_negs = [i for i in hard_cands_idx if self.cand_iks[i] != target_ik]
            if len(valid_negs) > 0:
                chosen_neg = np.random.choice(valid_negs)
                neg_smi = self.cand_smiles[chosen_neg]
                
        if neg_smi is None:
            # Random fallback
            rand_idx = np.random.randint(len(self.cand_masses))
            neg_smi = self.cand_smiles[rand_idx]
            
        g_neg = smiles_to_graph(neg_smi)
        
        return {
            "peaks_feat": torch.tensor(peaks_feat),
            "peaks_mask": torch.tensor(peaks_mask),
            "g_pos": g_pos,
            "g_neg": g_neg
        }

def collate_fn(batch):
    peaks_feat = torch.stack([x["peaks_feat"] for x in batch])
    peaks_mask = torch.stack([x["peaks_mask"] for x in batch])
    g_pos = Batch.from_data_list([x["g_pos"] for x in batch])
    g_neg = Batch.from_data_list([x["g_neg"] for x in batch])
    return peaks_feat, peaks_mask, g_pos, g_neg

class SpectrumEncoder(nn.Module):
    def __init__(self, in_dim=5, d_model=256, n_heads=4, n_layers=2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, peaks, pad_mask=None):
        x = self.proj(peaks)
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        return x

class MoleculeEncoder(nn.Module):
    def __init__(self, node_in_dim=9, edge_in_dim=4, d_model=256, n_layers=3):
        super().__init__()
        self.node_proj = nn.Linear(node_in_dim, d_model)
        self.edge_proj = nn.Linear(edge_in_dim, d_model)
        
        self.convs = nn.ModuleList()
        for _ in range(n_layers):
            nn_func = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model)
            )
            self.convs.append(GINEConv(nn_func))
            
    def forward(self, x, edge_index, edge_attr):
        x = self.node_proj(x)
        if edge_attr is not None and edge_attr.size(0) > 0:
            edge_attr = self.edge_proj(edge_attr)
        else:
            edge_attr = None
            
        for conv in self.convs:
            if edge_attr is not None:
                x = conv(x, edge_index, edge_attr)
            else:
                x = conv(x, edge_index)
            
        return x

class FLARE0(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.spec_enc = SpectrumEncoder(d_model=d_model)
        self.mol_enc = MoleculeEncoder(d_model=d_model)
        self.scale = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, peaks_feat, peaks_mask, mol_batch):
        # peaks_feat: (B, P, 5)
        P_emb = self.spec_enc(peaks_feat, peaks_mask) # (B, P, d)
        
        A_emb_flat = self.mol_enc(mol_batch.x, mol_batch.edge_index, mol_batch.edge_attr)
        A_emb, atom_mask = to_dense_batch(A_emb_flat, mol_batch.batch) # (B, A, d)
        
        P_emb = F.normalize(P_emb, p=2, dim=-1)
        A_emb = F.normalize(A_emb, p=2, dim=-1)
        
        sim = torch.bmm(P_emb, A_emb.transpose(1, 2)) * self.scale
        
        # peak -> atom maxsim
        sim_pa = sim.clone()
        sim_pa.masked_fill_(~atom_mask.unsqueeze(1), -1e4)
        max_pa, _ = sim_pa.max(dim=2)
        valid_peaks = (~peaks_mask).float()
        score_pa = (max_pa * valid_peaks).sum(dim=1) / (valid_peaks.sum(dim=1) + 1e-6)
        
        # atom -> peak maxsim
        sim_ap = sim.clone()
        sim_ap.masked_fill_(peaks_mask.unsqueeze(2), -1e4)
        max_ap, _ = sim_ap.max(dim=1)
        valid_atoms = atom_mask.float()
        score_ap = (max_ap * valid_atoms).sum(dim=1) / (valid_atoms.sum(dim=1) + 1e-6)
        
        return score_pa + score_ap

def train():
    print("Loading datasets...")
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    val_a = set(split_data.get("c1_inchikey14", []) + split_data.get("c2_inchikey14", []) + split_data.get("c3_inchikey14", []))
    df_b = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    val_b = set(df_b["inchikey14"].unique())
    df_c = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
    val_c = set(df_c["inchikey14"].unique())
    all_val_iks = val_a | val_b | val_c

    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    df_ref = df_ref[~df_ref["inchikey14"].isin(all_val_iks)].reset_index(drop=True)
    # Subset for faster iteration if needed, but 1.3M is fine for dataloader (we only do 1 epoch)
    # Let's take a 100k subset for rapid testing and stability
    df_ref = df_ref.sample(n=min(len(df_ref), 100000), random_state=42).reset_index(drop=True)
    
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    
    dataset = FLARE0Dataset(df_ref, cands_df)
    # Num workers > 0 can hang on Windows with large pandas DataFrames in Dataset, so use 0.
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn, num_workers=0)
    
    model = FLARE0().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.MarginRankingLoss(margin=0.2)
    
    print("Starting FLARE-0 Training...")
    model.train()
    
    epochs = 1
    for epoch in range(epochs):
        total_loss = 0.0
        n_batches = 0
        t0 = time.time()
        
        pbar = tqdm(loader)
        for peaks_feat, peaks_mask, g_pos, g_neg in pbar:
            peaks_feat, peaks_mask = peaks_feat.to(DEVICE), peaks_mask.to(DEVICE)
            g_pos, g_neg = g_pos.to(DEVICE), g_neg.to(DEVICE)
            
            optimizer.zero_grad()
            
            score_pos = model(peaks_feat, peaks_mask, g_pos)
            score_neg = model(peaks_feat, peaks_mask, g_neg)
            
            target = torch.ones_like(score_pos)
            loss = criterion(score_pos, score_neg, target)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
            pbar.set_description(f"Loss: {loss.item():.4f} | Avg: {total_loss/n_batches:.4f}")
            
    os.makedirs(ROOT / "artifacts/flare", exist_ok=True)
    torch.save(model.state_dict(), ROOT / "artifacts/flare/flare0_weights.pt")
    print("Training complete! Model saved to artifacts/flare/flare0_weights.pt")

if __name__ == "__main__":
    train()
