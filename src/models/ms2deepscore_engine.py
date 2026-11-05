"""MS2DeepScore Spectral Embedding Engine.

Implementation based on Huber et al. 2021 (Journal of Cheminformatics):
"MS2DeepScore: a novel deep learning similarity measure to compare tandem mass spectra"

Architecture:
- Binned spectral representation: 1480 coarse bins ([20.0, 1500.0) @ 1.0 Da)
  with square-root intensity scaling.
- Siamese Deep Neural Network:
  Linear(1480, 512) -> ReLU -> Dropout(0.2)
  Linear(512, 512) -> ReLU -> Dropout(0.2)
  Linear(512, 256) -> L2-normalize
- Output: Dense 256-dimensional unit embedding
- Similarity Metric: Cosine similarity between spectral embeddings.
"""
from __future__ import annotations

import os, math, time
from pathlib import Path
from typing import List, Tuple, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.preprocessing_v3 import (
    MZ_BIN_MIN, MZ_BIN_MAX, COARSE_BIN_WIDTH, COARSE_N_BINS
)


class MS2DeepScoreNet(nn.Module):
    """Siamese Deep Neural Network for MS/MS spectral representation."""

    def __init__(self, input_dim: int = COARSE_N_BINS, hidden_dim: int = 512, embedding_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass projecting binned spectra to L2-normalized embeddings."""
        feat = self.encoder(x)
        return F.normalize(feat, p=2, dim=-1)


def bin_spectrum(
    mzs: np.ndarray,
    intensities: np.ndarray,
    bin_min: float = MZ_BIN_MIN,
    bin_max: float = MZ_BIN_MAX,
    bin_width: float = COARSE_BIN_WIDTH,
    n_bins: int = COARSE_N_BINS,
) -> np.ndarray:
    """Bins spectrum into standardized mass grid with sqrt-intensity weighting."""
    out = np.zeros(n_bins, dtype=np.float32)
    if len(mzs) == 0:
        return out

    base_int = float(np.max(intensities)) if len(intensities) else 1.0
    if base_int <= 0:
        base_int = 1.0
    scaled_ints = np.sqrt(intensities / base_int)

    bin_idx = np.floor((mzs - bin_min) / bin_width).astype(np.int64)
    valid = (bin_idx >= 0) & (bin_idx < n_bins)
    for b, val in zip(bin_idx[valid], scaled_ints[valid]):
        out[b] = max(out[b], float(val))

    norm = np.linalg.norm(out)
    return (out / norm).astype(np.float32) if norm > 1e-9 else out


class MS2DeepScoreEncoder:
    """Encoder interface for MS2DeepScore inference."""

    def __init__(self, model_path_or_model: Union[str, Path, MS2DeepScoreNet], device: str = "cpu"):
        self.device = device
        if isinstance(model_path_or_model, MS2DeepScoreNet):
            self.model = model_path_or_model.to(device)
        else:
            self.model = MS2DeepScoreNet().to(device)
            ckpt = torch.load(str(model_path_or_model), map_location=device, weights_only=True)
            if "model_state_dict" in ckpt:
                self.model.load_state_dict(ckpt["model_state_dict"])
            else:
                self.model.load_state_dict(ckpt)
        self.model.eval()

    @torch.no_grad()
    def embed_spectrum(self, mzs: np.ndarray, intensities: np.ndarray) -> np.ndarray:
        """Embeds single spectrum into 256-dimensional unit vector."""
        binned = bin_spectrum(mzs, intensities)
        t_in = torch.from_numpy(binned).unsqueeze(0).to(self.device)
        emb = self.model(t_in).squeeze(0).cpu().numpy()
        return emb

    @torch.no_grad()
    def batch_embed(self, binned_batch: np.ndarray) -> np.ndarray:
        """Embeds batch of binned spectra."""
        t_in = torch.from_numpy(binned_batch).to(self.device)
        return self.model(t_in).cpu().numpy()

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Computes cosine similarity between two MS2DeepScore embeddings."""
        dot = float(np.dot(emb1, emb2))
        return max(0.0, dot)
