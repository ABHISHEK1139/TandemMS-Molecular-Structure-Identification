import sys
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

class MSAlignDataset(Dataset):
    def __init__(self, q_embs, q_ids, c_embs, c_iks, query_meta, cand_mass, train=True):
        self.q_embs = q_embs
        self.c_embs = c_embs
        
        self.q_id_map = {qid: i for i, qid in enumerate(q_ids)}
        self.c_ik_map = {ik: i for i, ik in enumerate(c_iks)}
        self.c_iks_arr = c_iks
        
        sorted_idx = np.argsort(cand_mass)
        self.cand_mass_sorted = cand_mass[sorted_idx]
        self.c_iks_sorted = c_iks[sorted_idx]
        self.c_embs_idx_sorted = sorted_idx
        
        mask = query_meta['is_train_strict'].values if train else query_meta['is_val'].values
        self.meta = query_meta[mask].to_dict('records')
        
    def __len__(self):
        return len(self.meta)
        
    def __getitem__(self, idx):
        row = self.meta[idx]
        q_idx = self.q_id_map[row['query_id']]
        q_emb = self.q_embs[q_idx]
        
        target_ik = row['true_inchikey14']
        pos_idx = self.c_ik_map.get(target_ik, -1)
        if pos_idx == -1:
            pos_idx = np.random.randint(0, len(self.c_embs))
            
        m0 = row['precursor_mz']
        if m0 <= 0: m0 = 100.0
        
        low_mass = m0 - (15.0 * m0 / 1e6)
        high_mass = m0 + (15.0 * m0 / 1e6)
        idx_start = np.searchsorted(self.cand_mass_sorted, low_mass, side='left')
        idx_end = np.searchsorted(self.cand_mass_sorted, high_mass, side='right')
        
        if idx_end > idx_start:
            hard_cands = self.c_embs_idx_sorted[idx_start:idx_end]
            if len(hard_cands) > 10:
                hard_cands = np.random.choice(hard_cands, 10, replace=False)
            neg_indices = [i for i in hard_cands if self.c_iks_arr[i] != target_ik]
        else:
            neg_indices = []
            
        while len(neg_indices) < 10:
            neg_indices.append(np.random.randint(0, len(self.c_embs)))
            
        neg_indices = neg_indices[:10]
        mol_indices = [pos_idx] + neg_indices
        mol_embs = self.c_embs[mol_indices]
        
        return torch.tensor(q_emb, dtype=torch.float32), torch.tensor(mol_embs, dtype=torch.float32)

def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    margin_loss_fn = nn.MarginRankingLoss(margin=0.1)
    
    for q_emb, mol_embs in loader:
        q_emb = q_emb.to(DEVICE)
        mol_embs = mol_embs.to(DEVICE)
        
        bs, num_mols, d_mol = mol_embs.shape
        mol_embs_flat = mol_embs.view(bs * num_mols, d_mol)
        
        z_s, z_m_flat = model(q_emb, mol_embs_flat)
        z_m = z_m_flat.view(bs, num_mols, -1)
        
        sim = torch.bmm(z_s.unsqueeze(1), z_m.transpose(1, 2)).squeeze(1)
        
        scaled_sim = sim * model.logit_scale.exp()
        target = torch.zeros(bs, dtype=torch.long, device=DEVICE)
        loss_nce = F.cross_entropy(scaled_sim, target)
        
        pos_sim = sim[:, 0].unsqueeze(1).expand(-1, num_mols - 1)
        neg_sim = sim[:, 1:]
        
        y = torch.ones_like(pos_sim)
        loss_margin = margin_loss_fn(pos_sim, neg_sim, y)
        
        loss = loss_nce + 2.0 * loss_margin
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

if __name__ == '__main__':
    print("Loading extracted features...")
    q_embs = np.load(ROOT / "artifacts/fm1/q_embs.npy")
    q_ids = np.load(ROOT / "artifacts/fm1/q_ids.npy", allow_pickle=True)
    c_embs = np.load(ROOT / "artifacts/fm1/c_embs.npy")
    c_iks = np.load(ROOT / "artifacts/fm1/c_iks.npy", allow_pickle=True)
    
    query_meta = pd.read_parquet(ROOT / "artifacts/fm1/query_meta_split.parquet")
    
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass_map = dict(zip(cands_df["inchikey14"], cands_df["exact_mass"]))
    cand_mass = np.array([cand_mass_map.get(ik, 0) for ik in c_iks])
    
    train_ds = MSAlignDataset(q_embs, q_ids, c_embs, c_iks, query_meta, cand_mass, train=True)
    
    # Preload batches using num_workers
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    
    print(f"Training on {len(train_ds)} queries...")
    
    model = MSAlign().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "artifacts/fm1/fm1_a_weights.pt"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    
    print("Starting FM1-B (Margin Ranking) Training...")
    for epoch in range(1, 11):
        t0 = time.time()
        loss = train_epoch(model, train_loader, optimizer)
        print(f"Epoch {epoch} | Loss: {loss:.4f} | Time: {time.time()-t0:.1f}s")
        
    torch.save(model.state_dict(), ROOT / "artifacts/fm1/fm1_b_weights.pt")
    print("FM1-B Complete.")
