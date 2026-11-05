"""Spec2Vec Spectral Representation Engine.

Implementation based on Huber et al. 2021 (PLoS Computational Biology):
"Spec2Vec: Improved mass spectral similarity scoring through learning-related fragments"

Converts MS/MS spectra into word tokens:
1. Fragment peaks: 'peak@<mz:.2f>'
2. Neutral losses: 'loss@<neutral_loss:.2f>'

Learns structural-fragment embeddings via Word2Vec (Skip-gram / CBOW) and computes
intensity-sqrt weighted centroid embeddings of query and reference spectra.
"""
from __future__ import annotations

import os, math, time
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import numpy as np
from gensim.models import Word2Vec


def spectrum_to_words(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    n_decimals: int = 2,
    int_floor: float = 0.002,
    max_peaks: int = 128,
) -> Tuple[List[str], np.ndarray]:
    """Converts a mass spectrum into Spec2Vec fragment and neutral loss words."""
    if len(mzs) == 0:
        return [], np.zeros(0, dtype=np.float32)

    # Floor and top-K
    base_int = float(np.max(intensities)) if len(intensities) else 1.0
    if base_int <= 0:
        base_int = 1.0
    rel_int = intensities / base_int
    mask = rel_int >= int_floor
    mzs = mzs[mask]
    rel_int = rel_int[mask]

    if len(mzs) > max_peaks:
        top_idx = np.argsort(-rel_int)[:max_peaks]
        mzs = mzs[top_idx]
        rel_int = rel_int[top_idx]

    words = []
    weights = []

    # 1. Fragment Peaks
    for mz, intens in zip(mzs, rel_int):
        words.append(f"peak@{mz:.{n_decimals}f}")
        weights.append(intens)

    # 2. Neutral Losses
    if precursor_mz > 0:
        for mz, intens in zip(mzs, rel_int):
            loss = precursor_mz - mz
            if 5.0 <= loss <= 1000.0:
                words.append(f"loss@{loss:.{n_decimals}f}")
                weights.append(intens)

    weights_arr = np.array(weights, dtype=np.float32)
    return words, weights_arr


class Spec2VecEncoder:
    """Encodes MS/MS spectra into dense Spec2Vec vector representations."""

    def __init__(self, model_path_or_model: Union[str, Path, Word2Vec]):
        if isinstance(model_path_or_model, Word2Vec):
            self.model = model_path_or_model
        else:
            self.model = Word2Vec.load(str(model_path_or_model))
        self.wv = self.model.wv
        self.dim = self.model.vector_size

    def embed_spectrum(
        self,
        mzs: np.ndarray,
        intensities: np.ndarray,
        precursor_mz: float,
        n_decimals: int = 2,
    ) -> np.ndarray:
        """Computes intensity-weighted Spec2Vec vector for a spectrum."""
        words, weights = spectrum_to_words(mzs, intensities, precursor_mz, n_decimals=n_decimals)
        if not words:
            return np.zeros(self.dim, dtype=np.float32)

        vectors = []
        valid_weights = []
        for w, wt in zip(words, weights):
            if w in self.wv:
                vectors.append(self.wv[w])
                valid_weights.append(wt)

        if not vectors:
            return np.zeros(self.dim, dtype=np.float32)

        vecs = np.array(vectors, dtype=np.float32)
        # Power / sqrt intensity weighting
        w_sqrt = np.sqrt(np.array(valid_weights, dtype=np.float32))[:, None]
        emb = (vecs * w_sqrt).sum(axis=0)

        # L2 normalize
        norm = np.linalg.norm(emb)
        return (emb / norm).astype(np.float32) if norm > 1e-9 else np.zeros(self.dim, dtype=np.float32)

    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Computes cosine similarity between two Spec2Vec embeddings."""
        dot = float(np.dot(emb1, emb2))
        return max(0.0, dot)

    @classmethod
    def train_on_spectra(
        cls,
        spectra_list: List[Tuple[np.ndarray, np.ndarray, float]],
        vector_size: int = 300,
        window: int = 15,
        min_count: int = 2,
        epochs: int = 15,
        workers: int = 4,
        save_path: Optional[Union[str, Path]] = None,
    ) -> "Spec2VecEncoder":
        """Trains a Word2Vec model on a list of (mzs, intensities, precursor_mz) tuples."""
        t0 = time.time()
        corpus = []
        for mzs, ints, p_mz in spectra_list:
            words, _ = spectrum_to_words(mzs, ints, p_mz)
            if words:
                corpus.append(words)

        print(f"[Spec2Vec] Built corpus with {len(corpus):,} spectrum documents.")
        model = Word2Vec(
            sentences=corpus,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=1,  # Skip-gram
            workers=workers,
            epochs=epochs,
        )
        print(f"[Spec2Vec] Trained model with vocab size {len(model.wv):,} in {time.time()-t0:.1f}s.")
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(save_path))
            print(f"[Spec2Vec] Saved model to {save_path}")
        return cls(model)
