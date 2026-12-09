"""Unit tests for v23 PeakGraphScorer architecture, CSR bitpacking, and gradient flow."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.mol_graph import BOND_FDIM, smiles_to_graph
from src.models.v23_peak_graph import (
    FP_PACKED_BYTES,
    FP_TOTAL_BITS,
    PeakGraphScorerV23,
    featurize_metadata,
    featurize_peaks,
    featurize_structure_v23,
    unpack_bits,
)


def test_v23_csr_bitpack_matches_mol_graph_exact():
    cfg = {
        "width": 128,
        "heads": 4,
        "layers": 2,
        "embedding": 128,
        "dropout": 0.1,
        "fp_bits": FP_TOTAL_BITS,
        "gnn_hidden": 64,
        "gnn_layers": 2,
        "n_freq": 14,
    }
    model = PeakGraphScorerV23(cfg)

    for smi in ["CC(=O)Oc1ccccc1C(=O)O", "COc1cc(C=O)ccc1O", "C"]:
        key, can_smi, formula, mass, fp_p, nm, eu, ev, em = featurize_structure_v23(smi)
        assert len(key) == 14
        assert fp_p.shape == (FP_PACKED_BYTES,)
        fp_u = unpack_bits(fp_p, FP_TOTAL_BITS)
        assert fp_u.shape == (FP_TOTAL_BITS,)
        assert np.isin(fp_u, [0.0, 1.0]).all()

        ref = smiles_to_graph(can_smi, cache=False)
        assert ref is not None
        gx, gea = model.unpack_graph_masks(
            torch.from_numpy(nm),
            torch.from_numpy(em.astype(np.int32)),
        )
        assert torch.allclose(gx, ref.x)
        if ref.edge_attr.numel() > 0:
            assert torch.allclose(gea, ref.edge_attr)
            assert eu.tolist() == ref.edge_index[0].tolist()
            assert ev.tolist() == ref.edge_index[1].tolist()
        else:
            assert gea.shape == (0, BOND_FDIM)


def test_v23_forward_and_backward_pass():
    cfg = {
        "width": 128,
        "heads": 4,
        "layers": 2,
        "embedding": 128,
        "dropout": 0.1,
        "fp_bits": FP_TOTAL_BITS,
        "gnn_hidden": 64,
        "gnn_layers": 2,
        "n_freq": 14,
    }
    model = PeakGraphScorerV23(cfg)

    pk1, l1 = featurize_peaks([121.03, 138.03, 163.04], [0.8, 1.0, 0.5], 181.05)
    pk2, l2 = featurize_peaks([93.03, 125.02], [0.6, 1.0], 153.05)
    m1, a1 = featurize_metadata(181.05, "[M+H]+", "positive", 20.0, "timsTOF")
    m2, a2 = featurize_metadata(153.05, "[M-H]-", "negative", 30.0, "Orbitrap")

    z_s, fp_log = model.encode_spectra(
        torch.from_numpy(np.stack([pk1, pk2])),
        torch.tensor([l1, l2], dtype=torch.long),
        torch.from_numpy(np.stack([m1, m2])),
        torch.tensor([a1, a2], dtype=torch.long),
    )
    assert z_s.shape == (2, 128)
    assert fp_log.shape == (2, FP_TOTAL_BITS)

    st_list = [featurize_structure_v23("CC(=O)Oc1ccccc1C(=O)O"), featurize_structure_v23("C")]
    fp = torch.from_numpy(unpack_bits(np.stack([s[4] for s in st_list]), FP_TOTAL_BITS))
    nm = torch.from_numpy(np.concatenate([s[5] for s in st_list]))
    offs = [0, len(st_list[0][5])]
    ei_u = np.concatenate([st_list[i][6].astype(np.int64) + offs[i] for i in range(2)])
    ei_v = np.concatenate([st_list[i][7].astype(np.int64) + offs[i] for i in range(2)])
    ei = torch.from_numpy(np.stack([ei_u, ei_v], axis=0))
    em = torch.from_numpy(np.concatenate([st_list[i][8] for i in range(2)]).astype(np.int32))
    batch = torch.cat([torch.full((len(st_list[i][5]),), i, dtype=torch.long) for i in range(2)])

    gx, gea = model.unpack_graph_masks(nm, em)
    z_m = model.encode_molecules(fp, gx, ei, gea, batch)
    assert z_m.shape == (2, 128)
    assert torch.allclose(z_m.norm(dim=-1), torch.ones(2), atol=1e-4)

    loss = (z_s @ z_m.T).diag().neg().sum() + fp_log.square().mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient on {name}"
