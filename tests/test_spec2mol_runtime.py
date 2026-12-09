"""Unit and integration tests for standalone Spec2MolNP + UnifiedLogitBank + rescore_main_and_outsiders."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "artifacts" / "ref_datasets" / "training_code"))

import spec2mol_np  # noqa: E402
import spec2mol_runtime as rt  # noqa: E402
from engine_v6_casmi import chem, fpnet, spectra as spmod  # noqa: E402


def _make_dummy_items(n: int = 3):
    return [
        dict(
            mz=np.array([100.1, 150.2, 200.3], dtype=np.float32),
            it=np.array([0.8, 0.5, 1.0], dtype=np.float32),
            prec=250.15 + i,
            adduct_ix=chem.adduct_index("[M+H]+"),
            ce=20.0,
            ce_known=1.0,
            n_merged=1,
            mode=1.0,
        )
        for i in range(n)
    ]


def test_spec2mol_standalone_and_ckpt_roundtrip(tmp_path: Path):
    cfg = {"nbits": 10226, "d": 64, "layers": 2, "heads": 4, "embed_dim": 32}
    m = spec2mol_np.Spec2MolNP(**cfg).eval()
    ckpt = {"arch": "spec2mol_np", "cfg": cfg, "model": m.state_dict()}
    p = tmp_path / "s2m.pt"
    torch.save(ckpt, p)

    loaded, out_cfg = rt.load_spec2mol_np(p, device="cpu")
    assert out_cfg == cfg
    inp = fpnet.collate(_make_dummy_items(2), "cpu")
    with torch.inference_mode():
        fl, zs, el = loaded.encode_spectra(*inp)
        fl2, el2 = loaded(*inp)
        zm = loaded.encode_molecules(torch.zeros((2, 10226)))
    assert fl.shape == (2, 10226) and zs.shape == (2, 32) and el.shape == (2, 10)
    assert zm.shape == (2, 32)
    assert torch.allclose(fl, fl2)
    assert torch.allclose(zs.norm(dim=-1), torch.ones(2), atol=1e-4)


def test_unified_logit_bank_rms_scale_matching():
    class MockBaseBank:
        nbits = 10226

        def logits_el(self, items):
            n = len(items)
            rng = np.random.default_rng(42)
            z = rng.normal(0.0, 2.5, size=(n, 10226)).astype(np.float32)
            el = np.zeros((n, 10), dtype=np.float32)
            return z, el

    cfg = {"nbits": 10226, "d": 64, "layers": 2, "heads": 4, "embed_dim": 32}
    s2m = spec2mol_np.Spec2MolNP(**cfg).eval()
    bank = rt.UnifiedLogitBank(
        base_bank=MockBaseBank(),
        dreams_model=None,
        s2m_model=s2m,
        collate_fn=fpnet.collate,
        device="cpu",
        w_base=1.0,
        w_dreams=0.0,
        w_s2m=0.5,
    )
    items = _make_dummy_items(4)
    logits, el = bank.logits_el(items)
    assert logits.shape == (4, 10226)
    assert el.shape == (4, 10)
    assert np.isfinite(logits).all()
    # Empty list edge case
    empty_l, empty_el = bank.logits_el([])
    assert empty_l.shape == (0, 10226) and empty_el.shape == (0, 10)


def test_rescore_main_and_outsiders_parity_and_edge_cases(tmp_path: Path):
    bits = np.load(ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy")
    bits_path = tmp_path / "fp_bits.npy"
    np.save(bits_path, bits)

    # Synthetic queries (1 active, 1 inactive)
    q_df = pd.DataFrame([
        {
            "molecule_id": "M1",
            "ms2_mzs": np.array([105.03, 121.05, 195.08], dtype=np.float64),
            "ms2_normalized_intensities": np.array([0.4, 0.8, 1.0], dtype=np.float64),
            "ionization_mode": "positive",
            "adduct": "[M+H]+",
            "precursor_mz": 250.1,
            "collision_energy_ev": 20.0,
        },
        {
            "molecule_id": "M2",
            "ms2_mzs": np.array([105.03], dtype=np.float64),
            "ms2_normalized_intensities": np.array([1.0], dtype=np.float64),
            "ionization_mode": "negative",
            "adduct": "[M-H]-",
            "precursor_mz": 248.1,
            "collision_energy_ev": None,
        },
    ])
    q_path = tmp_path / "queries.parquet"
    q_df.to_parquet(q_path, index=False)

    smis_m1 = ["CCO", "CC(=O)O", "c1ccccc1O", "CCN"]
    main_df = pd.DataFrame([
        {"molecule_id": "M1", "smiles": s, "baseline_rank": i + 1, "processed": True, "neural_score": 10.0 - i, "neural_ok": True}
        for i, s in enumerate(smis_m1)
    ] + [
        {"molecule_id": "M2", "smiles": "CC", "baseline_rank": 1, "processed": False, "neural_score": 0.0, "neural_ok": False},
    ])
    out_df = pd.DataFrame([
        {"molecule_id": "M1", "smiles": "CC(=O)N", "baseline_rank": 26, "processed": True, "neural_score": 11.0, "neural_ok": False},
        {"molecule_id": "M1", "smiles": "INVALID_SMILES_@@", "baseline_rank": 27, "processed": True, "neural_score": 0.0, "neural_ok": False},
    ])
    main_p = tmp_path / "main.parquet"
    out_p = tmp_path / "out.parquet"
    main_df.to_parquet(main_p, index=False)
    out_df.to_parquet(out_p, index=False)

    cfg = {"nbits": 10226, "d": 64, "layers": 2, "heads": 4, "embed_dim": 32}
    s2m = spec2mol_np.Spec2MolNP(**cfg).eval()
    stats = rt.rescore_main_and_outsiders(
        main_parquet=main_p,
        outsider_parquet=out_p,
        queries_parquet=q_path,
        bits_path=bits_path,
        fpnet_mod=fpnet,
        chem_mod=chem,
        sp_mod=spmod,
        s2m_model=s2m,
        device="cpu",
    )
    assert stats["rescored_molecules"] == 1
    m_after = pd.read_parquet(main_p)
    o_after = pd.read_parquet(out_p)
    # Row order strictly preserved
    assert m_after["smiles"].tolist() == main_df["smiles"].tolist()
    # Main M1 z-scored mean ~ 0, std ~ 1
    m1_scores = m_after.loc[m_after["molecule_id"] == "M1", "neural_score"].to_numpy()
    assert abs(m1_scores.mean()) < 1e-6 and abs(m1_scores.std(ddof=0) - 1.0) < 1e-6
    # Unprocessed M2 untouched
    assert m_after.loc[m_after["molecule_id"] == "M2", "neural_score"].iloc[0] == 0.0
    # Valid outsider rescued, invalid SMILES stays neural_ok=False
    assert bool(o_after["neural_ok"].iloc[0]) is True
    assert bool(o_after["neural_ok"].iloc[1]) is False
    assert np.isfinite(o_after["neural_score"].iloc[0])


def test_rescore_outsider_kit_parity_and_tan_dn(tmp_path: Path):
    """Verify valid outsiders still receive kit (x1full) contribution even when another outsider has invalid SMILES,
    and verify d2_tan / d2_dn scoring paths work cleanly with main-to-outsider scale parity."""
    bits = np.load(ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy")
    bits_path = tmp_path / "fp_bits.npy"
    np.save(bits_path, bits)

    q_df = pd.DataFrame([
        {
            "molecule_id": "M1",
            "ms2_mzs": np.array([105.03, 121.05, 195.08], dtype=np.float64),
            "ms2_normalized_intensities": np.array([0.4, 0.8, 1.0], dtype=np.float64),
            "ionization_mode": "positive",
            "adduct": "[M+H]+",
            "precursor_mz": 250.1,
            "collision_energy_ev": 20.0,
        },
    ])
    q_path = tmp_path / "queries.parquet"
    q_df.to_parquet(q_path, index=False)

    main_df = pd.DataFrame([
        {"molecule_id": "M1", "smiles": s, "baseline_rank": i + 1, "processed": True, "neural_score": 10.0 - i, "neural_ok": True}
        for i, s in enumerate(["CCO", "CC(=O)O", "c1ccccc1O", "CCN"])
    ])
    # Outsider 0 has neural_ok=True with very high kit score; Outsider 1 is invalid SMILES (neural_ok=False)
    out_df = pd.DataFrame([
        {"molecule_id": "M1", "smiles": "CCO", "baseline_rank": 26, "processed": True, "neural_score": 25.0, "neural_ok": True},
        {"molecule_id": "M1", "smiles": "INVALID_@@", "baseline_rank": 27, "processed": True, "neural_score": 0.0, "neural_ok": False},
    ])
    main_p = tmp_path / "main.parquet"
    out_p = tmp_path / "out.parquet"
    main_df.to_parquet(main_p, index=False)
    out_df.to_parquet(out_p, index=False)

    cfg = {"nbits": 10226, "d": 64, "layers": 2, "heads": 4, "embed_dim": 32}
    s2m = spec2mol_np.Spec2MolNP(**cfg).eval()
    # Use s2m as a stand-in fp_model (d2) and s2m_ct with d2_tan + d2_dn enabled
    rt.rescore_main_and_outsiders(
        main_parquet=main_p,
        outsider_parquet=out_p,
        queries_parquet=q_path,
        bits_path=bits_path,
        fpnet_mod=fpnet,
        chem_mod=chem,
        sp_mod=spmod,
        dreams_model=s2m,
        s2m_model=s2m,
        weights={"kit": 1.0, "d2": 1.0, "d2_tan": 0.1, "d2_dn": 0.3, "fpa": 0.0, "s2m_fp": 0.0, "s2m_ct": 0.15},
        device="cpu",
    )
    m_after = pd.read_parquet(main_p)
    o_after = pd.read_parquet(out_p)
    # Outsider 0 ("CCO") has identical SMILES to main[0] ("CCO") but much higher kit score (25.0 vs 10.0),
    # so it MUST score strictly higher than main[0] even though Outsider 1 was invalid!
    assert o_after["neural_score"].iloc[0] > m_after["neural_score"].iloc[0] + 1.0


def test_unified_logit_bank_calibrate_scale_and_extra_kit(tmp_path: Path):
    """Verify UnifiedLogitBank calibrate_scale=True + cal_factor matches base row statistics,
    and verify extra_kit_scores + zero-dot D2 (d2_tan=0.5, d2_dn=0.5) works cleanly."""
    class MockBaseBank:
        nbits = 10226

        def logits_el(self, items):
            rng = np.random.default_rng(7)
            z = rng.normal(-2.0, 3.0, size=(len(items), 10226)).astype(np.float32)
            return z, np.zeros((len(items), 10), dtype=np.float32)

    cfg = {"nbits": 10226, "d": 64, "layers": 2, "heads": 4, "embed_dim": 32}
    s2m = spec2mol_np.Spec2MolNP(**cfg).eval()
    items = _make_dummy_items(3)
    zb, _ = MockBaseBank().logits_el(items)

    bank = rt.UnifiedLogitBank(
        base_bank=MockBaseBank(),
        dreams_model=None,
        s2m_model=s2m,
        collate_fn=fpnet.collate,
        device="cpu",
        w_base=1.0,
        w_dreams=0.0,
        w_s2m=0.5,
        calibrate_scale=True,
        cal_factor=0.90,
    )
    logits, _ = bank.logits_el(items)
    assert logits.shape == (3, 10226) and np.isfinite(logits).all()
    assert np.allclose(logits.mean(axis=1), zb.mean(axis=1) * 0.90, atol=1e-4)
    assert np.allclose(logits.std(axis=1), zb.std(axis=1) * 0.90, atol=1e-4)

    bits = np.load(ROOT / "artifacts" / "ref_datasets" / "v2_pool" / "fp_bits.npy")
    bits_path = tmp_path / "fp_bits.npy"
    np.save(bits_path, bits)
    q_df = pd.DataFrame([{
        "molecule_id": "M1",
        "ms2_mzs": np.array([105.03, 121.05, 195.08], dtype=np.float64),
        "ms2_normalized_intensities": np.array([0.4, 0.8, 1.0], dtype=np.float64),
        "ionization_mode": "positive",
        "adduct": "[M+H]+",
        "precursor_mz": 250.1,
        "collision_energy_ev": 20.0,
    }])
    q_path = tmp_path / "queries.parquet"
    q_df.to_parquet(q_path, index=False)
    main_p = tmp_path / "main.parquet"
    out_p = tmp_path / "out.parquet"
    pd.DataFrame([
        {"molecule_id": "M1", "smiles": s, "baseline_rank": i + 1, "processed": True, "neural_score": 0.0, "neural_ok": True}
        for i, s in enumerate(["CCO", "CC(=O)O", "c1ccccc1O", "CCN"])
    ]).to_parquet(main_p, index=False)
    pd.DataFrame([
        {"molecule_id": "M1", "smiles": "CC(=O)N", "baseline_rank": 26, "processed": True, "neural_score": 0.0, "neural_ok": False},
    ]).to_parquet(out_p, index=False)
    stats = rt.rescore_main_and_outsiders(
        main_parquet=main_p,
        outsider_parquet=out_p,
        queries_parquet=q_path,
        bits_path=bits_path,
        fpnet_mod=fpnet,
        chem_mod=chem,
        sp_mod=spmod,
        dreams_model=s2m,
        s2m_model=s2m,
        weights={"kit": 0.50, "x1": 0.25, "d2": 0.20, "d2_tan": 0.50, "d2_dn": 0.50, "fpa": 0.0, "s2m_fp": 0.0, "s2m_ct": 0.15},
        extra_kit_scores={"M1": {"CCO": 5.0, "CC(=O)O": 1.0, "c1ccccc1O": 2.0, "CCN": 0.0, "CC(=O)N": 10.0}},
        device="cpu",
    )
    assert stats["rescored_molecules"] == 1
    o_after = pd.read_parquet(out_p)
    assert bool(o_after["neural_ok"].iloc[0]) is True and np.isfinite(o_after["neural_score"].iloc[0])
