"""Train MS2DeepScore Siamese Neural Network.

Trains an MS2DeepScore model on reference spectra from clean_v4_reference_library.
Target: Morgan fingerprint (radius 2, 2048-bit) Tanimoto similarity between molecular structures.
Loss: Mean Squared Error (MSE) between spectral embedding cosine similarity and structural Tanimoto.

Reference: Huber et al. (2021) Journal of Cheminformatics.
"""
from __future__ import annotations

import os, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.ms2deepscore_engine import MS2DeepScoreNet, bin_spectrum

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_morgan_fp(smi: str, n_bits: int = 2048) -> np.ndarray:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=n_bits)
    arr = np.zeros(n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def tanimoto_pairwise(fp_batch: torch.Tensor) -> torch.Tensor:
    """Computes pairwise Tanimoto similarity matrix for a batch of binary fingerprints.
    
    fp_batch: [B, D] float tensor of 0s and 1s.
    """
    intersection = torch.matmul(fp_batch, fp_batch.T)  # [B, B]
    sums = fp_batch.sum(dim=1, keepdim=True)           # [B, 1]
    union = sums + sums.T - intersection                # [B, B]
    tanimoto = torch.where(union > 0, intersection / union, torch.zeros_like(union))
    return tanimoto


class SpectralDataset(Dataset):
    def __init__(self, binned_spectra: np.ndarray, fps: np.ndarray):
        self.binned = torch.from_numpy(binned_spectra).float()
        self.fps = torch.from_numpy(fps).float()

    def __len__(self):
        return len(self.binned)

    def __getitem__(self, idx):
        return self.binned[idx], self.fps[idx]


def main():
    print("=" * 80)
    print("  TRAINING MS2DEEPSCORE SPECTRAL EMBEDDING MODEL")
    print(f"  Device: {DEVICE}")
    print("=" * 80, flush=True)

    t0 = time.time()
    # 1. Load Reference Library
    lib_path = ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet"
    print(f"Loading reference spectra from {lib_path}...")
    tbl = pq.read_table(lib_path, columns=["normalized_smiles", "neutral_mass", "peaks_mz", "peaks_intensity", "inchikey14"])
    df = tbl.to_pandas()
    print(f"Loaded {len(df):,} total library spectra in {time.time()-t0:.1f}s.")

    # Select representative subset of unique molecules with valid spectra
    df_valid = df.dropna(subset=["normalized_smiles", "peaks_mz", "peaks_intensity"]).copy()
    df_valid["n_peaks"] = df_valid["peaks_mz"].apply(lambda p: len(p) if p is not None else 0)
    df_valid = df_valid[df_valid["n_peaks"] >= 4]

    # Pick top spectra per unique InChIKey to cover maximum chemical diversity
    df_unique = df_valid.sort_values("n_peaks", ascending=False).groupby("inchikey14").first().reset_index()
    n_samples = min(35000, len(df_unique))
    df_train = df_unique.iloc[:n_samples].copy()
    print(f"Selected {len(df_train):,} unique molecules for MS2DeepScore training.")

    # 2. Bin Spectra & Compute Fingerprints
    print("Pre-binning spectra (1480 bins) and computing Morgan fingerprints...", flush=True)
    t_feat = time.time()
    binned_list = []
    fp_list = []

    mzs_col = df_train["peaks_mz"].values
    ints_col = df_train["peaks_intensity"].values
    smiles_col = df_train["normalized_smiles"].values

    for i in range(len(df_train)):
        mzs = np.asarray(mzs_col[i], dtype=np.float32)
        ints = np.asarray(ints_col[i], dtype=np.float32)
        binned = bin_spectrum(mzs, ints)
        fp = compute_morgan_fp(str(smiles_col[i]))
        binned_list.append(binned)
        fp_list.append(fp)

    binned_arr = np.stack(binned_list, axis=0)
    fp_arr = np.stack(fp_list, axis=0)
    print(f"Binned {len(binned_arr):,} spectra ({binned_arr.shape}) and fingerprints in {time.time()-t_feat:.1f}s.")

    # 3. Setup DataLoader & Model
    batch_size = 128
    dataset = SpectralDataset(binned_arr, fp_arr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = MS2DeepScoreNet(input_dim=1480, hidden_dim=512, embedding_dim=256).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n_epochs = 12
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)

    print("\nStarting Siamese training loop...")
    print("-" * 65)
    print(f"{'Epoch':<8} | {'Pairs / Epoch':<15} | {'Train MSE Loss':<16} | {'LR':<10}")
    print("-" * 65)

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0

        for b_binned, b_fp in loader:
            b_binned = b_binned.to(DEVICE)
            b_fp = b_fp.to(DEVICE)

            # Ground truth structural Tanimoto matrix
            with torch.no_grad():
                target_sim = tanimoto_pairwise(b_fp)

            # Forward pass: embedding and cosine similarity matrix
            emb = model(b_binned)  # [B, 256], unit normalized
            pred_sim = torch.matmul(emb, emb.T)  # [B, B]

            loss = F.mse_loss(pred_sim, target_sim)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)
        n_pairs = n_batches * (batch_size ** 2)
        lr_now = scheduler.get_last_lr()[0]
        print(f"{epoch:<8} | {n_pairs:<15,} | {avg_loss:<16.5f} | {lr_now:<10.6f}", flush=True)

    print("-" * 65)

    # 4. Save Trained Model
    out_dir = ROOT / "artifacts/ms2deepscore"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ms2deepscore_clean_library.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": 1480,
        "hidden_dim": 512,
        "embedding_dim": 256,
        "n_samples": len(df_train),
        "trained_epochs": n_epochs,
    }, out_path)
    print(f"\nModel successfully saved to {out_path}!")
    print(f"Total training time: {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
