"""C0: Lightweight JESTR-Style Direct Spectrum <-> Molecule Compatibility.

Trains and evaluates a dual-encoder architecture:
- Spectrum: Peak Set Transformer (m/z, sqrt(int), rel_int, neutral loss) -> 256-d L2 embedding
- Molecule: 3-layer GIN Molecular Graph Encoder -> 256-d L2 embedding
- Contrastive InfoNCE objective on clean reference spectra (strictly purged of all 556 validation molecules)
- Evaluates across Layer A (Clean-v4, N=450), Fresh Layer B (GNPS, N=70), and Frozen Layer C (Holdout, N=36)
- Diagnoses the 35 FPNet-misdirection queries and 64 MetFrag target queries.
"""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem, RDLogger
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool

RDLogger.DisableLog("rdApp.*")

from src.core.preprocessing_v3 import neutral_mass
from src.models.fpnet import FPNetEnsemble
from scripts.benchmark_gbdt_meta_ranker import (
    _clean_numba, entropy_sim_numba, search_shift_numba, get_candidate_6930_fp
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ATOM_TYPES = [6, 7, 8, 9, 15, 16, 17, 35, 53] # C, N, O, F, P, S, Cl, Br, I


def _z(x):
    s = float(np.std(x))
    return (x - float(np.mean(x))) / s if s > 1e-9 else np.zeros_like(x)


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
    for bond in m.GetBonds():
        i = bond.GetBeginAtomIdx(); j = bond.GetEndAtomIdx()
        edges.append((i, j)); edges.append((j, i))
    
    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index)


def extract_peaks_tensor(mzs: np.ndarray, ints: np.ndarray, p_mz: float, max_peaks: int = 64) -> tuple[np.ndarray, np.ndarray]:
    qm, qp = _clean_numba(mzs, ints, 0.005, max_peaks)
    n = len(qm)
    peaks_feat = np.zeros((max_peaks, 4), dtype=np.float32)
    pad_mask = np.ones(max_peaks, dtype=bool)
    
    if n > 0:
        order = np.argsort(qm)
        qm = qm[order]
        qp = qp[order]
        mx_int = float(np.max(qp)) if np.max(qp) > 0 else 1.0
        
        peaks_feat[:n, 0] = qm / 1000.0
        peaks_feat[:n, 1] = np.sqrt(qp)
        peaks_feat[:n, 2] = qp / mx_int
        peaks_feat[:n, 3] = (p_mz - qm) / 1000.0
        pad_mask[:n] = False
        
    return peaks_feat, pad_mask


class MoleculeGIN(nn.Module):
    def __init__(self, in_dim=9, hidden_dim=128, out_dim=256):
        super().__init__()
        self.node_embed = nn.Linear(in_dim, hidden_dim)
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv3 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
        ))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim)
        )
        
    def forward(self, x, edge_index, batch):
        h = F.relu(self.node_embed(x))
        h = F.relu(self.conv1(h, edge_index)) + h
        h = F.relu(self.conv2(h, edge_index)) + h
        h = F.relu(self.conv3(h, edge_index)) + h
        h_pool = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        z = self.head(h_pool)
        return F.normalize(z, p=2, dim=-1)


class SpectrumPeakTransformer(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=128, out_dim=256, n_heads=4, n_layers=2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 2,
            batch_first=True, activation="gelu", dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim)
        )
        
    def forward(self, peaks, pad_mask=None):
        h = F.gelu(self.in_proj(peaks))
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        if pad_mask is not None:
            valid_mask = (~pad_mask).unsqueeze(-1).float()
            h_pool = (h * valid_mask).sum(dim=1) / torch.clamp(valid_mask.sum(dim=1), min=1.0)
        else:
            h_pool = h.mean(dim=1)
        z = self.head(h_pool)
        return F.normalize(z, p=2, dim=-1)


class JESTRDualEncoder(nn.Module):
    def __init__(self, mol_net: MoleculeGIN, spec_net: SpectrumPeakTransformer, tau: float = 0.07):
        super().__init__()
        self.mol_net = mol_net
        self.spec_net = spec_net
        self.log_tau = nn.Parameter(torch.tensor(np.log(tau), dtype=torch.float32))
        
    def forward(self, peaks, pad_mask, x, edge_index, batch):
        z_spec = self.spec_net(peaks, pad_mask)
        z_mol = self.mol_net(x, edge_index, batch)
        return z_spec, z_mol


class SpectralMoleculeDataset(Dataset):
    def __init__(self, peaks_list, mask_list, graphs_list):
        self.peaks_list = peaks_list
        self.mask_list = mask_list
        self.graphs_list = graphs_list
        
    def __len__(self):
        return len(self.peaks_list)
        
    def __getitem__(self, idx):
        return {
            "peaks": torch.from_numpy(self.peaks_list[idx]),
            "mask": torch.from_numpy(self.mask_list[idx]),
            "graph": self.graphs_list[idx]
        }


def collate_fn(batch_items):
    peaks = torch.stack([item["peaks"] for item in batch_items])
    masks = torch.stack([item["mask"] for item in batch_items])
    graphs = Batch.from_data_list([item["graph"] for item in batch_items])
    return peaks, masks, graphs


def calc_metrics(preds_list, data_list, filter_key=None, filter_val=None):
    rr, h1, h5, h25 = [], [], [], []
    for d in data_list:
        if filter_key and d[filter_key] != filter_val:
            continue
        tp = d["true_pos"]
        if tp < 0:
            rr.append(0.0); h1.append(0.0); h5.append(0.0); h25.append(0.0)
        else:
            sc = preds_list[d["query_idx"]]
            rank = int(np.sum(sc > sc[tp])) + 1
            rr.append(1.0 / rank if rank <= 25 else 0.0)
            h1.append(1.0 if rank == 1 else 0.0)
            h5.append(1.0 if rank <= 5 else 0.0)
            h25.append(1.0 if rank <= 25 else 0.0)
    return {
        "MRR": float(np.mean(rr)) if len(rr) else 0.0,
        "Hit@1": float(np.mean(h1)) if len(h1) else 0.0,
        "Hit@5": float(np.mean(h5)) if len(h5) else 0.0,
        "Hit@25": float(np.mean(h25)) if len(h25) else 0.0,
        "Count": len(rr)
    }


def main():
    print("=" * 115)
    print("  STEP C0: LIGHTWEIGHT JESTR-STYLE SPECTRUM <-> MOLECULE COMPATIBILITY MODEL")
    print("  Direct Graph Contrastive Training Against FPNet Fingerprint Bottleneck")
    print(f"  Execution Device: {DEVICE}")
    print("=" * 115, flush=True)

    t0 = time.time()
    out_dir = ROOT / "artifacts/c0_jestr"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Identify Prohibited Validation InChIKeys
    with open(ROOT / "artifacts/v3_clean/clean_v4_split.json", "r") as f:
        split_data = json.load(f)
    val_a = set(split_data.get("c1_inchikey14", []) + split_data.get("c2_inchikey14", []) + split_data.get("c3_inchikey14", []))
    df_b = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    val_b = set(df_b["inchikey14"].unique())
    df_c = pd.read_parquet(ROOT / "artifacts/validation/layer_c_frozen_holdout_100.parquet")
    val_c = set(df_c["inchikey14"].unique())
    all_val_iks = val_a | val_b | val_c
    print(f"Total prohibited validation molecules: {len(all_val_iks)} (A={len(val_a)}, B={len(val_b)}, C={len(val_c)}).")

    # Load FLARE
    from scripts.flare_0_train import FLARE0
    model = FLARE0().to(DEVICE)
    import torch
    model.load_state_dict(torch.load(ROOT / "artifacts/flare/flare0_weights.pt", map_location=DEVICE))
    model.eval()
    # 2. Build Clean Training Dataset
    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    mzc = tbl_ref.column("peaks_mz").combine_chunks()
    itc = tbl_ref.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_ces = df_ref["collision_energy"].to_numpy(dtype=np.float32)
    ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
    ref_smis = df_ref["normalized_smiles"].to_numpy(dtype=object)

    train_mask = ~df_ref["inchikey14"].isin(all_val_iks)
    clean_indices = np.where(train_mask)[0]
    print(f"Available clean library entries: {len(clean_indices):,} (100% purged of holdouts).")

    # 3. Instantiate C0 JESTR Dual Encoder
    if True:
        pass
        pass
    else:
        # Select 40,000 diverse training spectra
        np.random.seed(42)
        selected_idx = np.random.choice(clean_indices, size=min(40000, len(clean_indices)), replace=False)
        print(f"Selected {len(selected_idx):,} training spectra. Precomputing graphs and peak tensors...", flush=True)

        t_prep = time.time()
        train_peaks = []
        train_masks = []
        train_graphs = []

        for r_idx in selected_idx:
            a = ref_off[r_idx]; b = ref_off[r_idx + 1]
            mzs = ref_allmz[a:b]
            ints = ref_allin[a:b]
            p_mz = ref_nms[r_idx] + 1.007276
            smi = ref_smis[r_idx]

            
            # FLARE-0 EVALUATION
            from torch_geometric.data import Batch
            from scripts.flare_0_train import smiles_to_graph, extract_peaks, FLARE0
            import torch
            
            p_feat, p_mask = extract_peaks(q["q_mzs"], q["q_ints"], q["p_mz"])
            p_feat = torch.tensor(p_feat).unsqueeze(0).to(DEVICE).expand(len(cands_idx), -1, -1)
            p_mask = torch.tensor(p_mask).unsqueeze(0).to(DEVICE).expand(len(cands_idx), -1)
            
            graphs = []
            for smi in cand_smis[cands_idx]:
                graphs.append(smiles_to_graph(smi))
                
            b_g = Batch.from_data_list(graphs).to(DEVICE)
            
            with torch.no_grad():
                scores = model(p_feat, p_mask, b_g).cpu().numpy()
                
            s_c0_raw = scores
            z_c0 = _z(s_c0_raw)


            s_v20_continuous = score_mass + d_gated + 1.50 * analog_sim + 1.20 * z_fpnet

            query_eval_data.append({
                "query_idx": q_idx, "query_id": q["query_id"], "layer": q["layer"], "dataset": q["dataset"],
                "cohort": q["cohort"], "true_pos": true_pos, "n_cands": n_cands, "direct_sim": direct_sim,
                "d_max": d_max, "s_v20_continuous": s_v20_continuous, "s_c0_raw": s_c0_raw,
                "z_c0": z_c0, "z_fpnet": z_fpnet,
                "is_fpnet_35": (q["query_id"] in fpnet_35_qids) and (q["layer"] == "Layer A"),
                "is_metfrag_64": (q["query_id"] in metfrag_64_qids) and (q["layer"] == "Layer A")
            })

            if (q_idx + 1) % 100 == 0:
                print(f"Evaluated {q_idx+1}/{len(all_queries)} queries ({time.time()-t_eval:.1f}s)...", flush=True)

    pass

    # 6. Construct Comparative Models
    p_V20 = []
    p_C0_pure = []
    
    p_F0 = []
    p_F1 = []
    p_F2 = []
    
    for d in query_eval_data:
        sc_v20 = d["s_v20_continuous"].copy()
        if d["d_max"] >= 0.85:
            sc_v20[int(np.argmax(d["direct_sim"]))] += 10.0
            
        p_F0.append(d["s_c0_raw"])
        
        # F1
        p_F1.append(sc_v20 + 0.5 * d["z_c0"])
        
        # F2
        s_f2 = sc_v20.copy()
        sorted_v20 = np.sort(sc_v20)[::-1]
        margin = sorted_v20[0] - sorted_v20[1] if len(sorted_v20) > 1 else 10.0
        if margin < 1.0:
            s_f2 += 0.5 * d["z_c0"]
        p_F2.append(s_f2)

    models = {
        "V20": p_V20,
        "FLARE-0": p_F0,
        "V20 + F1": p_F1,
        "V20 + F2": p_F2
    }


    # 7. Print Comparative Results Table
    print("=" * 135)
    print(f"{'Variant / Configuration':<35} | {'Layer A MRR':<11} | {'C1 MRR':<8} | {'C2 MRR':<8} | {'C3 MRR':<8} | {'Layer B MRR':<11} | {'Layer C MRR':<11} | {'Hit@1':<8}")
    print("-" * 135)

    summary = {}
    
    print("=" * 135)
    print(f"{'Variant / Configuration':<20} | {'A MRR':<6} | {'B MRR':<6} | {'C MRR':<6} | {'Rescues (R,D,N)':<15} | {'Hit@1':<6} | {'H@25':<6}")
    print("-" * 135)
    
    for name, preds in models.items():
        mA = calc_metrics(preds, query_eval_data, "layer", "Layer A")
        mB = calc_metrics(preds, query_eval_data, "layer", "Layer B")
        mC = calc_metrics(preds, query_eval_data, "layer", "Layer C")
        
        h1 = np.mean([1 if r == 1 else 0 for r in mA["r"]]) if len(mA["r"]) > 0 else 0
        h25 = np.mean([1 if r <= 25 else 0 for r in mA["r"]]) if len(mA["r"]) > 0 else 0
        
        # Calculate Rescues for Layer A specifically against V20
        rescues = 0
        damages = 0
        if name != "V20":
            v20_ranks = calc_metrics(models["V20"], query_eval_data, "layer", "Layer A")["r"]
            curr_ranks = mA["r"]
            for r_v, r_c in zip(v20_ranks, curr_ranks):
                if r_v > 1 and r_c == 1: rescues += 1
                elif r_v == 1 and r_c > 1: damages += 1
                
        print(f"{name:<20} | {mA['mrr']:.4f} | {mB['mrr']:.4f} | {mC['mrr']:.4f} | R:{rescues} D:{damages} N:{rescues-damages} | {h1:.4f} | {h25:.4f}")
        
    import sys; sys.exit(0)

if __name__ == '__main__':
    main()
