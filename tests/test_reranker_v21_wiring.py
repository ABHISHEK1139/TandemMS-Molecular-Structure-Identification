"""Unit tests for CrossModalRerankerV2.1 wiring in CanonicalInferencePipeline.

Verifies all invariants from reranker_v21/rank_query_wiring.md:
1. Flag-off run (use_reranker_v21=False) is byte-identical to base production ranking.
2. Missing checkpoint (reranker=None) is byte-identical to base production ranking.
3. Forced reranker failure (raising Exception) is byte-identical (null-safety).
4. Forced NaN output from reranker cleanly falls back to base ranking.
5. Slot-preserving invariant: candidates belonging to a formula group permute strictly
   within their original allocated slots, never displacing candidates from other formula groups.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.core.spectral_search import CompactSpectralLibrary
from src.inference.pipeline import CanonicalInferencePipeline
from src.models.reranker_v2 import CrossModalRerankerV2


class DummySpecEncoder(nn.Module):
    def __init__(self, dim: int = 256):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        return torch.ones((b, self.dim), dtype=torch.float32)


class MockReranker(nn.Module):
    """Predictable mock reranker that inverts order of candidates."""
    def __init__(self, mode: str = "invert"):
        super().__init__()
        self.mode = mode

    def forward(
        self,
        z_spec: torch.Tensor,
        z_mol: torch.Tensor,
        morgan_sim: torch.Tensor,
        evidence_feats: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "raise":
            raise RuntimeError("Forced reranker failure")
        elif self.mode == "nan":
            return torch.full((z_mol.size(0),), float("nan"))
        # Invert: candidate index 0 gets score 0, candidate index K gets score K
        return torch.arange(z_mol.size(0), dtype=torch.float32, device=z_mol.device)


@pytest.fixture
def test_setup():
    # Construct 10 candidates across 3 formulas:
    # C10H20O2 (4 candidates), C9H18O (3 candidates), C8H16 (3 candidates)
    smiles = [
        "CCCCCCCCCC(=O)O", "CCCCCCC(C)CC(=O)O", "CCCCCC(C)(C)CC(=O)O", "CCCCC(CC)CC(=O)O",
        "CCCCCCCC(=O)C", "CCCCCCC(=O)CC", "CCCCCC(=O)CCC",
        "CCCCCCCC=C", "CCCCCCC(C)=C", "CCCCCC(C)(C)=C",
    ]
    formulas = [
        "C10H20O2", "C10H20O2", "C10H20O2", "C10H20O2",
        "C9H18O", "C9H18O", "C9H18O",
        "C8H16", "C8H16", "C8H16",
    ]
    masses = [172.146] * 4 + [142.136] * 3 + [112.125] * 3

    df_cand = pd.DataFrame({
        "normalized_smiles": smiles,
        "exact_mass": masses,
        "molecular_formula": formulas,
    })

    cand_embs = np.random.randn(10, 256).astype(np.float32)
    cand_fps = np.zeros((10, 256), dtype=np.uint8)

    # Empty reference library
    ref_lib = CompactSpectralLibrary(
        smiles=np.array([], dtype=object),
        neutral_masses=np.array([], dtype=np.float64),
        precursor_mzs=np.array([], dtype=np.float64),
        collision_energies=np.array([], dtype=np.float32),
        mzs_list=[],
        intens_list=[],
        n_supporting=np.array([], dtype=np.int16),
        source_counts=np.array([], dtype=np.int8),
    )

    spec_encoder = DummySpecEncoder()
    query_spectrum = [{
        "m_neutral": 172.146,
        "precursor_mz": 173.153,
        "mzs": np.array([50.0, 100.0, 150.0], dtype=np.float32),
        "intens": np.array([10.0, 50.0, 100.0], dtype=np.float32),
        "ce": 30.0,
        "ion_mode": 1.0,
    }]

    return df_cand, cand_embs, cand_fps, ref_lib, spec_encoder, query_spectrum


def test_flag_off_byte_identical(test_setup):
    df_cand, cand_embs, cand_fps, ref_lib, spec_encoder, q_spec = test_setup

    reranker = MockReranker(mode="invert")

    # 1. Base pipeline without reranker
    pipe_base = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=None,
        use_reranker_v21=False,
    )
    res_base = pipe_base.rank_query(q_spec, top_k=10)

    # 2. Pipeline with reranker provided but use_reranker_v21=False
    pipe_flag_off = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=reranker,
        use_reranker_v21=False,
    )
    res_flag_off = pipe_flag_off.rank_query(q_spec, top_k=10)

    assert res_base == res_flag_off, "Flag-off run must be byte-identical to base ranking"


def test_missing_reranker_byte_identical(test_setup):
    df_cand, cand_embs, cand_fps, ref_lib, spec_encoder, q_spec = test_setup

    pipe_base = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=None,
        use_reranker_v21=False,
    )
    res_base = pipe_base.rank_query(q_spec, top_k=10)

    # Flag on but reranker is None
    pipe_none = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=None,
        use_reranker_v21=True,
    )
    res_none = pipe_none.rank_query(q_spec, top_k=10)

    assert res_base == res_none, "Missing reranker with flag-on must fall back byte-identically"


def test_forced_failure_null_safety(test_setup):
    df_cand, cand_embs, cand_fps, ref_lib, spec_encoder, q_spec = test_setup

    pipe_base = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=None,
        use_reranker_v21=False,
    )
    res_base = pipe_base.rank_query(q_spec, top_k=10)

    # Reranker raises Exception
    reranker_raise = MockReranker(mode="raise")
    pipe_raise = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=reranker_raise,
        use_reranker_v21=True,
    )
    res_raise = pipe_raise.rank_query(q_spec, top_k=10)
    assert res_base == res_raise, "Forced failure must fall back cleanly without raising"

    # Reranker returns NaN
    reranker_nan = MockReranker(mode="nan")
    pipe_nan = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=reranker_nan,
        use_reranker_v21=True,
    )
    res_nan = pipe_nan.rank_query(q_spec, top_k=10)
    assert res_base == res_nan, "NaN output must fall back cleanly to unadjusted order"


def test_slot_preserving_invariant(test_setup):
    df_cand, cand_embs, cand_fps, ref_lib, spec_encoder, q_spec = test_setup

    # Pipeline with active mock reranker
    reranker = MockReranker(mode="invert")
    pipe_base = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=None,
        use_reranker_v21=False,
    )
    res_base = pipe_base.rank_query(q_spec, top_k=10)

    pipe_active = CanonicalInferencePipeline(
        candidate_df=df_cand,
        candidate_embs=cand_embs,
        candidate_fps=cand_fps,
        ref_library=ref_lib,
        spec_encoder=spec_encoder,
        reranker=reranker,
        use_reranker_v21=True,
        reranker_lam=1.0,
    )
    res_active = pipe_active.rank_query(q_spec, top_k=10)

    # Find formulas for each position in base and active
    smi_to_formula = dict(zip(df_cand["normalized_smiles"], df_cand["molecular_formula"]))
    base_formulas = [smi_to_formula[s] for s in res_base]
    active_formulas = [smi_to_formula[s] for s in res_active]

    # Slot preservation guarantee: the formula at every rank slot must remain strictly invariant!
    assert base_formulas == active_formulas, (
        f"Slot preservation violated! Formulas per slot shifted:\nBase:   {base_formulas}\nActive: {active_formulas}"
    )
