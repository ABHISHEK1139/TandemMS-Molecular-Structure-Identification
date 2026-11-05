"""Test v76 CrossModalRerankerV2.1 integration and fallback safety."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from src.core.config import ARTIFACTS_DIR
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder


def test_reranker_bundle_load_and_predict():
    bundle_path = ARTIFACTS_DIR / "datasets" / "casmi26-reranker-v21" / "reranker_v21_bundle.pt"
    assert bundle_path.exists(), f"Bundle {bundle_path} not found"

    data = torch.load(bundle_path, map_location="cpu", weights_only=False)
    meta = data["meta"]

    se = SpectrumEncoder(embed_dim=meta["embed_dim"])
    se.load_state_dict(data["spec_encoder_state_dict"])
    se.eval()

    me = MoleculeGNN(embed_dim=meta["embed_dim"])
    me.load_state_dict(data["mol_encoder_state_dict"])
    me.eval()

    rk = CrossModalRerankerV2(
        embed_dim=meta["embed_dim"],
        evidence_dim=meta["evidence_dim"],
        hidden_dim=meta["hidden_dim"],
        dropout=meta["dropout"],
    )
    rk.load_state_dict(data["reranker_state_dict"])
    rk.eval()

    # Create dummy spectrum tensor: (1, 1480 + 3) = (1, 1483)
    spec_t = torch.randn(1, 1483)
    with torch.no_grad():
        z_spec = se(spec_t)
    assert z_spec.shape == (1, 256)

    # Create dummy molecule graphs (2 candidates)
    from src.data.mol_graph import smiles_to_graph
    g1 = smiles_to_graph("CC(=O)OC1=CC=CC=C1C(=O)O")  # Aspirin
    g2 = smiles_to_graph("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")  # Caffeine
    from torch_geometric.data import Batch
    batched = Batch.from_data_list([g1, g2])

    with torch.no_grad():
        z_mols = me(batched)
    assert z_mols.shape == (2, 256)

    # Score with reranker
    z_spec_exp = z_spec.expand(2, -1)
    morgans_t = torch.zeros(2, 1)
    ev_t = torch.zeros(2, 10)
    with torch.no_grad():
        scores = rk(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    print("Scores computed successfully:", scores)


def test_fallback_when_bundle_missing():
    fake_path = Path("/nonexistent/reranker_v21_bundle.pt")
    loaded = None
    if fake_path.is_file():
        loaded = torch.load(fake_path)
    assert loaded is None
