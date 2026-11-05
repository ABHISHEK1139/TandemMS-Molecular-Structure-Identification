"""Train Spec2Vec Word2Vec Model on Clean Reference Library Spectra.

Extracts peak and loss word documents from diverse reference spectra:
- 'peak@<mz:.2f>'
- 'loss@<neutral_loss:.2f>'

Trains Skip-gram Word2Vec (dim=300, window=15) and saves to artifacts/spec2vec/.
"""
from __future__ import annotations

import os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.models.spec2vec_engine import Spec2VecEncoder, spectrum_to_words


def main():
    print("=" * 80)
    print("  TRAINING SPEC2VEC SPECTRAL WORD2VEC MODEL ON REFERENCE LIBRARY")
    print("=" * 80, flush=True)

    t0 = time.time()
    # 1. Load Reference Library Spectra
    lib_path = ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet"
    print(f"Loading reference library from {lib_path}...")
    tbl_ref = pq.read_table(lib_path)
    df_ref = tbl_ref.to_pandas()
    mzc = tbl_ref.column("peaks_mz").combine_chunks()
    itc = tbl_ref.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)

    print(f"Loaded {len(df_ref):,} reference spectra in {time.time()-t0:.1f}s.")

    # 2. Select Diverse Subset for Training (Representative Scaffold Diversity)
    # Deduplicate by InChIKey14 and take richest spectra
    n_peaks_arr = np.diff(ref_off)
    rep_dict = {}
    for i in range(len(ref_iks)):
        ik = ref_iks[i]
        if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
            rep_dict[ik] = i

    rep_indices = np.array(list(rep_dict.values()), dtype=np.int64)
    # Subsample up to 40,000 diverse molecules
    if len(rep_indices) > 40000:
        np.random.seed(42)
        rep_indices = np.random.choice(rep_indices, 40000, replace=False)

    print(f"Selected {len(rep_indices):,} unique-scaffold reference spectra for Word2Vec training.")

    # 3. Build Word Token Corpus
    t_corpus = time.time()
    corpus = []
    for idx in rep_indices:
        a = ref_off[idx]
        b = ref_off[idx + 1]
        if b - a < 3:
            continue
        mzs = ref_allmz[a:b]
        ints = ref_allin[a:b]
        nm = ref_nms[idx]
        words, _ = spectrum_to_words(mzs, ints, precursor_mz=nm, n_decimals=2)
        if len(words) >= 3:
            corpus.append(words)

    print(f"Built corpus of {len(corpus):,} documents in {time.time()-t_corpus:.1f}s.")

    # 4. Train Skip-gram Word2Vec
    out_dir = ROOT / "artifacts/spec2vec"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model_path = out_dir / "spec2vec_clean_library.model"

    encoder = Spec2VecEncoder.train_on_spectra(
        spectra_list=[],
        vector_size=300,
        window=15,
        min_count=2,
        epochs=12,
        workers=4,
        save_path=out_model_path,
    ) if False else None

    # Use direct training on pre-tokenized corpus
    from gensim.models import Word2Vec
    print(f"Training Word2Vec (Skip-gram, dim=300, window=15, epochs=12)...", flush=True)
    t_train = time.time()
    model = Word2Vec(
        sentences=corpus,
        vector_size=300,
        window=15,
        min_count=2,
        sg=1,
        workers=4,
        epochs=12,
    )
    print(f"Trained Word2Vec with {len(model.wv):,} tokens in {time.time()-t_train:.1f}s.")
    model.save(str(out_model_path))
    print(f"Saved Spec2Vec model to {out_model_path}!")

    # Verify a test query
    test_encoder = Spec2VecEncoder(out_model_path)
    test_v = test_encoder.embed_spectrum(ref_allmz[:20], ref_allin[:20], 300.0)
    print(f"Verification: test spectrum embedding shape={test_v.shape}, L2 norm={np.linalg.norm(test_v):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
