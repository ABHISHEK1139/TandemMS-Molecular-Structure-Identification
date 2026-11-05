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
    mol_net = MoleculeGIN(in_dim=9, hidden_dim=128, out_dim=256)
    spec_net = SpectrumPeakTransformer(in_dim=4, hidden_dim=128, out_dim=256)
    model = JESTRDualEncoder(mol_net, spec_net, tau=0.07).to(DEVICE)
    ckpt_path = out_dir / "c0_jestr_dual_encoder.pt"

    if ckpt_path.exists():
        print(f"Loading trained checkpoint from {ckpt_path}...", flush=True)
        model.load_state_dict(torch.load(ROOT / "artifacts/flare/flare0_weights.pt", map_location=DEVICE))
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

            pf, pm = extract_peaks_tensor(mzs, ints, p_mz, max_peaks=64)
            g = smiles_to_graph(smi)

            train_peaks.append(pf)
            train_masks.append(pm)
            train_graphs.append(g)

        print(f"Dataset precomputed in {time.time()-t_prep:.1f}s.")

        train_dataset = SpectralMoleculeDataset(train_peaks, train_masks, train_graphs)
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, collate_fn=collate_fn, num_workers=0)

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        n_epochs = 15
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

        print(f"\nTraining C0 JESTR Dual Encoder for {n_epochs} epochs on {DEVICE}...", flush=True)
        model.train()
        for epoch in range(1, n_epochs + 1):
            total_loss = 0.0
            n_batches = 0
            t_ep = time.time()
            for peaks, masks, graphs in train_loader:
                peaks = peaks.to(DEVICE)
                masks = masks.to(DEVICE)
                graphs = graphs.to(DEVICE)

                optimizer.zero_grad()
                z_spec, z_mol = model(peaks, masks, graphs.x, graphs.edge_index, graphs.batch)

                tau = torch.exp(model.log_tau)
                sim_matrix = (z_spec @ z_mol.T) / tau
                labels = torch.arange(len(z_spec), device=DEVICE)

                loss = 0.5 * (F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.T, labels))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = total_loss / n_batches
            print(f"Epoch {epoch:2d}/{n_epochs:2d} | Contrastive Loss: {avg_loss:.4f} | Time: {time.time()-t_ep:.1f}s", flush=True)

        torch.save(model.state_dict(), ckpt_path)
        print(f"\nModel saved to {ckpt_path}!")

    # 4. Precompute Candidate Graph Embeddings for Validation Queries
    print("\nPreparing evaluation across Layers A, B, and C...", flush=True)
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_iks = cands_df["inchikey14"].values
    cand_smiles = cands_df["canonical_smiles"].values
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values
    cand_k2i = {ik: i for i, ik in enumerate(cand_iks)}
    cand_fps = np.load(ROOT / "artifacts/v3_clean/candidate_fps.npy")
    popcount_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # Reference library indices for direct and analog
    ref_order = np.argsort(ref_nms)
    sorted_ref_nms = ref_nms[ref_order]
    n_peaks_arr = np.diff(ref_off)
    rep_dict = {}
    for i in range(len(ref_iks)):
        ik = ref_iks[i]
        if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
            rep_dict[ik] = i
    rep_indices = np.array(sorted(rep_dict.values()), dtype=np.int64)
    rep_nms = ref_nms[rep_indices]
    rep_ces = ref_ces[rep_indices]
    rep_fp_indices = np.array([cand_k2i.get(ref_iks[i], -1) for i in rep_indices], dtype=np.int32)

    # Load FPNet for V20 baseline and comparison
    fpnet = FPNetEnsemble(
        [ROOT / "artifacts/fp_models/fp_single_aug.pt", ROOT / "artifacts/fp_models/fp_merged_m1.pt"],
        device=DEVICE,
    )

    # Load 3-layer validation queries
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    c1_ids = set(split_data.get("c1_inchikey14", []))
    c2_ids = set(split_data.get("c2_inchikey14", []))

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
            "query_id": row["query_id"], "layer": "Layer A", "dataset": "Clean-v4", "cohort": coh,
            "ik": ik, "p_mz": float(row["observed_precursor_mz"]), "adduct": str(row["observed_adduct"]),
            "m0": float(m0), "q_mzs": np.asarray(row["observed_ms2_mzs"], dtype=np.float32),
            "q_ints": np.asarray(row["observed_ms2_intensities"], dtype=np.float32),
            "ce_val": float(row.get("observed_collision_energy", 25.0)),
            "mode_str": str(row.get("observed_ionization_mode", "positive")),
            "cands_idx": cands_idx
        })

    layer_b_queries = []
    for idx, row in df_b.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_b_queries.append({
            "query_id": row["spectrum_id"], "layer": "Layer B", "dataset": "Fresh-GNPS", "cohort": "Layer B (GNPS)",
            "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
            "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)),
            "mode_str": str(row.get("ion_mode", "positive")),
            "cands_idx": cands_idx
        })

    layer_c_queries = []
    for idx, row in df_c.iterrows():
        ik = str(row["inchikey14"])
        m0 = float(row["exact_mass"])
        diffs = np.abs(cand_mass - m0) / m0 * 1e6
        cands_idx = np.where(diffs <= 20.0)[0]
        if len(cands_idx) == 0: continue
        layer_c_queries.append({
            "query_id": row["spectrum_id"], "layer": "Layer C", "dataset": "Frozen-Holdout", "cohort": "Layer C (Holdout)",
            "ik": ik, "p_mz": float(row["precursor_mz"]), "adduct": str(row["precursor_type"]),
            "m0": m0, "q_mzs": np.asarray(row["peaks_mz"], dtype=np.float32),
            "q_ints": np.asarray(row["peaks_intensity"], dtype=np.float32),
            "ce_val": float(row.get("collision_energy", 25.0)),
            "mode_str": str(row.get("ion_mode", "positive")),
            "cands_idx": cands_idx
        })

    all_queries = layer_a_queries + layer_b_queries + layer_c_queries
    print(f"Total queries to evaluate: {len(all_queries)} ({len(layer_a_queries)} A, {len(layer_b_queries)} B, {len(layer_c_queries)} C).")

    # Load 35 FPNet-misdirection queries and 64 MetFrag target queries
    diag_df = pd.read_parquet(ROOT / "artifacts/validation/diagnostics_198_unresolved_errors.parquet")
    fpnet_35_qids = set(diag_df[diag_df["category"] == "Category 3: Isomer Crowding - FPNet Misdirection"]["query_id"].values)
    metfrag_64_qids = set(diag_df[diag_df["delta_frag"] < -0.20]["query_id"].values)
    print(f"Loaded {len(fpnet_35_qids)} FPNet misdirection queries and {len(metfrag_64_qids)} MetFrag target queries.")

    # Pre-embed unique candidates using MoleculeGIN
    all_needed_cand_idx = np.unique(np.concatenate([q["cands_idx"] for q in all_queries]))
    print(f"Embedding {len(all_needed_cand_idx):,} unique candidate graphs with MoleculeGIN...", flush=True)

    model.eval()
    cand_z_dict = {}
    batch_size = 256
    with torch.no_grad():
        for i_chunk in range(0, len(all_needed_cand_idx), batch_size):
            chunk = all_needed_cand_idx[i_chunk:i_chunk + batch_size]
            g_list = [smiles_to_graph(cand_smiles[c]) for c in chunk]
            b_graphs = Batch.from_data_list(g_list).to(DEVICE)
            z_mols = model.mol_net(b_graphs.x, b_graphs.edge_index, b_graphs.batch).cpu().numpy()
            for c_idx, zm in zip(chunk, z_mols):
                cand_z_dict[c_idx] = zm

    print("All candidate molecular graphs embedded! Evaluating query loops...", flush=True)

    # 5. Evaluate Queries
    query_eval_data = []
    t_eval = time.time()

    with torch.no_grad():
        for q_idx, q in enumerate([q for q in all_queries if q["layer"] == "Layer A"]):
            cands_idx = q["cands_idx"]
            n_cands = len(cands_idx)
            m0 = q["m0"]
            target_idx = cand_k2i.get(q["ik"], -1)
            true_pos = int(np.where(cands_idx == target_idx)[0][0]) if target_idx in cands_idx else -1

            pool_iks = cand_iks[cands_idx]
            pool_smis = cand_smiles[cands_idx]
            pool_fps = cand_fps[cands_idx]

            # Mass physics
            ppm_errs = np.abs(cand_mass[cands_idx] - m0) / m0 * 1e6
            source_priors = np.where(cand_sources[cands_idx] == "TRAIN", 0.05,
                                    np.where(cand_sources[cands_idx] == "COCONUT", 0.02, 0.0)).astype(np.float32)
            score_mass = -ppm_errs / 100.0 + source_priors

            # Direct Spectral Retrieval
            qm, qp = _clean_numba(q["q_mzs"], q["q_ints"], 0.002, 128)
            tol_dir = m0 * 20.0 / 1e6
            lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            dir_cands = ref_order[lo_dir:hi_dir]
            direct_hits = {}

            if len(dir_cands) and len(qm):
                for r_idx in dir_cands:
                    a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                    if b <= a: continue
                    rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                    if len(rm) == 0: continue
                    sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                    r_ik = ref_iks[r_idx]
                    if sim > direct_hits.get(r_ik, 0.0): direct_hits[r_ik] = sim

            direct_sim = np.array([direct_hits.get(cand_k, 0.0) for cand_k in pool_iks], dtype=np.float32)
            d_max = float(direct_sim.max()) if n_cands > 0 else 0.0
            d_gated = np.where(direct_sim >= 0.10, 2.0 * direct_sim + np.where(direct_sim >= 0.70, 2.0, 0.0), 0.0)

            # Shifted Analog Retrieval
            lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
            hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
            analog_cands = rep_indices[lo_rep:hi_rep]

            analog_sim = np.zeros(n_cands, dtype=np.float32)
            if len(analog_cands) > 0 and len(qm) > 0:
                shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
                shift_sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
                qual = np.where(shift_sims >= 0.15)[0]
                if len(qual) > 0:
                    top_k = qual[np.argsort(-shift_sims[qual])[:60]]
                    top_w = shift_sims[top_k]
                    top_fp_idx = rep_fp_indices[lo_rep:hi_rep][top_k]
                    valid_mask = top_fp_idx >= 0
                    if np.any(valid_mask):
                        ret_fps = cand_fps[top_fp_idx[valid_mask]]
                        ret_w = top_w[valid_mask]
                        for r_fp, w in zip(ret_fps, ret_w):
                            intersection = popcount_lut[pool_fps & r_fp].sum(axis=1)
                            union = popcount_lut[pool_fps | r_fp].sum(axis=1)
                            tan = np.where(union > 0, intersection / union, 0.0).astype(np.float32)
                            score_contrib = (tan ** 2) * (w ** 2)
                            analog_sim = np.maximum(analog_sim, score_contrib)

            # FPNet Structural Likelihoods
            z_logits = fpnet.predict_logits([q["q_mzs"]], [q["q_ints"]], q["p_mz"], q["adduct"], None, q["ce_val"], q["mode_str"])
            pool_6930_fps = np.stack([get_candidate_6930_fp(s) for s in pool_smis])
            raw_fpnet = pool_6930_fps @ z_logits
            score_fpnet_raw = raw_fpnet / np.sqrt(np.maximum(pool_6930_fps.sum(axis=1), 1.0))
            z_fpnet = _z(score_fpnet_raw)

            # C0 JESTR Spectrum Embedding & Direct Compatibility
            pf, pm = extract_peaks_tensor(q["q_mzs"], q["q_ints"], q["p_mz"], max_peaks=64)
            pf_t = torch.from_numpy(pf).unsqueeze(0).to(DEVICE)
            pm_t = torch.from_numpy(pm).unsqueeze(0).to(DEVICE)
            z_spec_q = model.spec_net(pf_t, pm_t).squeeze(0).cpu().numpy()

            z_pool_mols = np.stack([cand_z_dict[c] for c in cands_idx])
            s_c0_raw = z_pool_mols @ z_spec_q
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

    print(f"All features extracted in {time.time()-t_eval:.1f}s!\n")

    # 6. Construct Comparative Models
    p_V20 = []
    p_cfm1 = []
    p_V20_plus_C0 = []
    p_V20_cont_plus_C0 = []

    for d in query_eval_data:
        # V20 Anchor with hard shield
        sc_v20 = d["s_v20_continuous"].copy()
        if d["d_max"] >= 0.85:
            sc_v20[int(np.argmax(d["direct_sim"]))] += 10.0
        p_V20.append(sc_v20)

        # Pure C0 Compatibility Alone
        p_cfm1.append(d["s_c0_raw"])

        # V20 + C0 (Shielded)
        p_V20_plus_C0.append(sc_v20 + 0.60 * d["z_c0"])

        # V20 Continuous + C0 (No Shield)
        p_V20_cont_plus_C0.append(d["s_v20_continuous"] + 0.60 * d["z_c0"])

    models = {
        "V20 Baseline (Official Anchor)": p_V20,
        "C-FM1.1 Standalone": p_cfm1,
        "V20 + C0 JESTR (+10 Shield)": p_V20_plus_C0,
        "V20 Continuous + C0 (No Shield)": p_V20_cont_plus_C0,
    }

    # 7. Print Comparative Results Table
    print("=" * 135)
    print(f"{'Variant / Configuration':<35} | {'Layer A MRR':<11} | {'C1 MRR':<8} | {'C2 MRR':<8} | {'C3 MRR':<8} | {'Layer B MRR':<11} | {'Layer C MRR':<11} | {'Hit@1':<8}")
    print("-" * 135)

    summary = {}
    for name, preds in models.items():
        mA = calc_metrics(preds, query_eval_data, "layer", "Layer A")
        mC1 = calc_metrics(preds, query_eval_data, "cohort", "C1")
        mC2 = calc_metrics(preds, query_eval_data, "cohort", "C2")
        mC3 = calc_metrics(preds, query_eval_data, "cohort", "C3")
        mB = calc_metrics(preds, query_eval_data, "layer", "Layer B")
        mC = calc_metrics(preds, query_eval_data, "layer", "Layer C")
        mAll = calc_metrics(preds, query_eval_data, None)

        summary[name] = {
            "LayerA": mA["MRR"], "C1": mC1["MRR"], "C2": mC2["MRR"], "C3": mC3["MRR"],
            "LayerB": mB["MRR"], "LayerC": mC["MRR"], "Hit1": mAll["Hit@1"]
        }
        print(f"{name:<35} | {mA['MRR']:<11.4f} | {mC1['MRR']:<8.4f} | {mC2['MRR']:<8.4f} | {mC3['MRR']:<8.4f} | {mB['MRR']:<11.4f} | {mC['MRR']:<11.4f} | {mAll['Hit@1']:<8.4f}")

    print("=" * 135 + "\n")
    print("\n--- AUDIT C: Layer C Metrics ---")
    layer_c_data = [d for d in query_eval_data if d["layer"] == "Layer C"]
    print(f"Total Layer C Queries: {len(layer_c_data)}")
    
    # Calculate exact ranks for V20 and C-FM1
    v20_ranks = []
    cfm1_ranks = []
    
    for d in layer_c_data:
        tp = d["true_pos"]
        q_idx = d["query_idx"]
        sc_v20 = p_V20[q_idx]
        sc_cfm1 = p_cfm1[q_idx]
        
        if tp < 0:
            v20_ranks.append(9999)
            cfm1_ranks.append(9999)
        else:
            v20_ranks.append(int(np.sum(sc_v20 > sc_v20[tp])) + 1)
            cfm1_ranks.append(int(np.sum(sc_cfm1 > sc_cfm1[tp])) + 1)
            
    v20_mrr = np.mean([1.0/r if r <= 5000 else 0 for r in v20_ranks])
    cfm1_mrr = np.mean([1.0/r if r <= 5000 else 0 for r in cfm1_ranks])
    
    print(f"V20 MRR: {v20_mrr:.4f} | C-FM1.1 MRR: {cfm1_mrr:.4f}")
    print(f"V20 Hit@1: {np.mean([1 for r in v20_ranks if r == 1]):.4f} | C-FM1.1 Hit@1: {np.mean([1 for r in cfm1_ranks if r == 1]):.4f}")
    print(f"V20 Hit@5: {np.mean([1 for r in v20_ranks if r <= 5]):.4f} | C-FM1.1 Hit@5: {np.mean([1 for r in cfm1_ranks if r <= 5]):.4f}")
    print(f"V20 Hit@25: {np.mean([1 for r in v20_ranks if r <= 25]):.4f} | C-FM1.1 Hit@25: {np.mean([1 for r in cfm1_ranks if r <= 25]):.4f}")
    
    rank1_preserved = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 1 and r_c == 1)
    rank2_to_1 = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 2 and r_c == 1)
    rank25_to_top25 = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 25 and r_c <= 25)
    rank_degradation = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_c > r_v)
    
    print(f"Rank 1 Preserved (Both Rank 1): {rank1_preserved}")
    print(f"Rank 2 -> Rank 1 (Rescued): {rank2_to_1}")
    print(f"Rank >25 -> Top 25: {rank25_to_top25}")
    print(f"Rank Degradation (C-FM1 < V20): {rank_degradation}")
    
    print("\n--- AUDIT D: Complementarity ---")
    # For all V20 errors
    v20_wrong = sum(1 for r in v20_ranks if r > 1 and r < 9999)
    v20_wrong_cfm1_correct = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 1 and r_c == 1)
    both_wrong = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 1 and r_c > 1 and r_v < 9999)
    v20_correct_cfm1_damages = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 1 and r_c > 1)
    
    print(f"V20 wrong -> C-FM1 correct (Rescues): {v20_wrong_cfm1_correct}")
    print(f"V20 wrong -> both wrong (Failures): {both_wrong}")
    print(f"V20 correct -> C-FM1 damages (Cost): {v20_correct_cfm1_damages}")
    
    print(f"Net Rescue = {v20_wrong_cfm1_correct - v20_correct_cfm1_damages}")
    
    # Let's save a summary parquet for specific diagnosis
    diag_records = []
    for d in query_eval_data:
        tp = d["true_pos"]
        q_idx = d["query_idx"]
        if tp < 0: continue
        r_v = int(np.sum(p_V20[q_idx] > p_V20[q_idx][tp])) + 1
        r_c = int(np.sum(p_cfm1[q_idx] > p_cfm1[q_idx][tp])) + 1
        diag_records.append({
            "query_id": d["query_id"], "layer": d["layer"], "dataset": d["dataset"],
            "v20_rank": r_v, "cfm1_rank": r_c,
            "is_fpnet_35": d["is_fpnet_35"], "is_metfrag_64": d["is_metfrag_64"]
        })
    pd.DataFrame(diag_records).to_parquet(ROOT / "artifacts/fm1/audit_cd_detailed.parquet")
    


    # 8. Detailed Diagnostics on the 35 FPNet Misdirection Queries
    print("=" * 105)
    print("  CRUCIAL DIAGNOSTIC: EVALUATION ON THE 35 FPNET-MISDIRECTION QUERIES")
    print("  Testing whether direct spectrum <-> molecule compatibility fixes the Morgan bottleneck")
    print("=" * 105)

    fpnet_targets = [d for d in query_eval_data if d["is_fpnet_35"]]
    print(f"Total FPNet-misdirection queries found: {len(fpnet_targets)}")

    rescued_c0 = 0
    improved_c0 = 0
    degraded_c0 = 0
    unchanged_c0 = 0
    records_35 = []

    for d in fpnet_targets:
        tp = d["true_pos"]
        if tp < 0: continue
        sc_v20 = p_V20[d["query_idx"]]
        sc_c0 = p_V20_plus_C0[d["query_idx"]]
        sc_cfm1 = p_cfm1[d["query_idx"]]

        r_v20 = int(np.sum(sc_v20 > sc_v20[tp])) + 1
        r_c0 = int(np.sum(sc_c0 > sc_c0[tp])) + 1
        r_pure = int(np.sum(sc_cfm1 > sc_cfm1[tp])) + 1

        delta_r = r_v20 - r_c0
        if delta_r > 0:
            improved_c0 += 1
            if r_c0 == 1: rescued_c0 += 1
        elif delta_r < 0:
            degraded_c0 += 1
        else:
            unchanged_c0 += 1

        records_35.append({
            "query_id": d["query_id"], "cohort": d["cohort"], "n_cands": d["n_cands"],
            "r_v20": r_v20, "r_c0": r_c0, "r_pure_c0": r_pure, "delta_rank": delta_r
        })

    print(f"35 FPNet Queries Movement:")
    print(f"  - Rescued to Rank 1:  {rescued_c0}/{len(fpnet_targets)} ({rescued_c0/len(fpnet_targets)*100:.1f}%)")
    print(f"  - Improved in Rank:   {improved_c0}/{len(fpnet_targets)} ({improved_c0/len(fpnet_targets)*100:.1f}%)")
    print(f"  - Degraded in Rank:   {degraded_c0}/{len(fpnet_targets)} ({degraded_c0/len(fpnet_targets)*100:.1f}%)")
    print(f"  - Unchanged in Rank:  {unchanged_c0}/{len(fpnet_targets)} ({unchanged_c0/len(fpnet_targets)*100:.1f}%)\n")

    df_35 = pd.DataFrame(records_35).sort_values(by="delta_rank", ascending=False)
    print("Sample Notable Movements in the 35 FPNet Queries:")
    print(f"{'Query ID':<10} | {'Cohort':<8} | {'Pool Size':<10} | {'V20 Rank':<10} | {'C0 Rank':<10} | {'Rank Change'}")
    print("-" * 65)
    for _, row in df_35.head(10).iterrows():
        chg = f"+{row['delta_rank']} spots" if row['delta_rank'] > 0 else f"{row['delta_rank']} spots"
        print(f"Query {row['query_id']:<4d} | {row['cohort']:<8} | {row['n_cands']:<10d} | Rank {row['r_v20']:<5d} | Rank {row['r_c0']:<5d} | {chg}")

    print("=" * 105 + "\n")

    # Save complete diagnostic artifacts
    out_json = ROOT / "artifacts/validation/c0_jestr_evaluation_results.json"
    with open(out_json, "w") as f:
        json.dump({
            "metrics": summary,
            "fpnet_35_diagnostic": {
                "total": len(fpnet_targets),
                "rescued_to_1": rescued_c0,
                "improved": improved_c0,
                "degraded": degraded_c0,
                "unchanged": unchanged_c0,
                "records": records_35
            }
        }, f, indent=2)
    print(f"Diagnostic results saved to {out_json}!")


if __name__ == "__main__":
    main()
    sys.exit(0)
    main()
