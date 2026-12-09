"""Subprocess runner that upgrades main & outsider candidate scores with DreamsFP D2 + Spec2Mol-NP.

Executed after `neural_scores.py` and `outsiders.py` and before `consensus.build_variants()`,
guaranteeing clean GPU cleanup and zero `sys.modules['casmi']` collision with downstream stages.

Usage:
  python s2m_main_runner.py <main_parquet> <outsider_parquet_or_-> <queries_parquet> <cfg_json>
  python s2m_main_runner.py --self-test <cfg_json>
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def _find_input_assets():
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import spec2mol_runtime as rt

    v3_eng = rt.find_asset("casmi26-v3-models/**/casmi/engine.py")
    if v3_eng is None:
        v3_eng = rt.find_asset("casmi/engine.py")
    assert v3_eng, "casmi engine.py not found under /kaggle/input"
    v3_code = str(Path(v3_eng).parent.parent)

    pool_meta = rt.find_asset("pool_meta.parquet")
    assert pool_meta, "pool_meta.parquet not found under /kaggle/input"
    bits_path = str(Path(pool_meta).parent / "fp_bits.npy")
    assert Path(bits_path).is_file(), f"fp_bits.npy missing at {bits_path}"

    d2_path = rt.find_asset("dreamsfp_d2.pt")
    s2m_path = rt.find_asset("spec2mol_np_best.pt")
    fpa_path = rt.find_asset("fpnet_0.pt")
    v1_mod = rt.find_asset("casmi-spectrum-model-v1/**/model.py")
    x1_ckpt = rt.find_asset("casmi-scorer-x1full/**/final_model.pt")
    x1_bundle = (str(Path(v1_mod).parent), str(Path(x1_ckpt).parent)) if (v1_mod and x1_ckpt) else None
    return rt, v3_code, bits_path, d2_path, s2m_path, fpa_path, x1_bundle


def run_self_test(cfg: dict):
    t0 = time.time()
    rt, v3_code, bits_path, d2_path, s2m_path, fpa_path, x1_bundle = _find_input_assets()
    sys.path.insert(0, v3_code)
    from casmi import chem, fpnet, spectra as spmod

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_x1 = bool(cfg.get("use_x1", False)) or float((cfg.get("weights") or {}).get("x1", 0.0)) > 0
    d2 = rt.load_dreams_fp_safe(d2_path, device=dev) if (cfg.get("use_dreams", True) and d2_path) else None
    s2m, _ = rt.load_spec2mol_np(s2m_path, device=dev) if (cfg.get("use_s2m", True) and s2m_path) else (None, None)
    fpa = fpnet.load_model(fpa_path, device=dev) if (cfg.get("use_fpa", True) and fpa_path) else None
    assert not cfg.get("use_dreams", True) or d2 is not None, "dreamsfp_d2.pt missing"
    assert not cfg.get("use_s2m", True) or s2m is not None, "spec2mol_np_best.pt missing"
    assert not cfg.get("use_fpa", True) or fpa is not None, "fpnet_0.pt missing"
    assert not use_x1 or x1_bundle is not None, "casmi-scorer-x1full or casmi-spectrum-model-v1 missing"
    if use_x1 and x1_bundle is not None:
        import pandas as pd
        q_dummy = pd.DataFrame([dict(
            molecule_id="TEST",
            ms2_mzs=np.array([105.03, 121.05, 195.08], np.float64),
            ms2_normalized_intensities=np.array([0.5, 0.8, 1.0], np.float64),
            precursor_mz=250.15,
            adduct="[M+H]+",
            ionization_mode="positive",
            collision_energy_ev=20.0,
        )])
        sc, ok = rt.compute_extra_kit_scores(x1_bundle[0], x1_bundle[1], {"TEST": q_dummy}, ["TEST"], ["CCO"], device=dev)
        assert "TEST" in sc and ok.all() and np.isfinite(sc["TEST"]).all(), sc
    mm, ii = spmod.merge_spectra([(np.array([105.03, 121.05]), np.array([0.5, 1.0]))])
    assert len(mm) == 2 and len(ii) == 2

    bank = rt.UnifiedLogitBank(
        base_bank=None,
        dreams_model=d2,
        s2m_model=s2m,
        collate_fn=fpnet.collate,
        device=dev,
        w_base=0.0,
        w_dreams=1.0 if d2 is not None else 0.0,
        w_s2m=0.4 if s2m is not None else 0.0,
    )
    items = [dict(
        mz=np.array([105.03, 121.05, 195.08], np.float32),
        it=np.array([0.5, 0.8, 1.0], np.float32),
        prec=250.15,
        adduct_ix=chem.adduct_index("[M+H]+"),
        ce=20.0,
        ce_known=1.0,
        n_merged=1,
        mode=1.0,
    )]
    lg, _ = bank.logits_el(items)
    assert lg.shape == (1, 10226) and np.isfinite(lg).all(), lg.shape
    if s2m is not None:
        zm = s2m.encode_molecules(torch.zeros((1, 10226), device=dev))
        assert zm.shape == (1, 256) and torch.isfinite(zm).all()
    print(f"[s2m_main] self-test OK on {dev}: d2={d2 is not None} s2m={s2m is not None} x1={use_x1} bits={Path(bits_path).name} ({time.time()-t0:.1f}s)", flush=True)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--self-test":
        cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
        run_self_test(cfg)
        return

    main_pq, out_pq, queries_pq, cfg_json = sys.argv[1:5]
    cfg = json.loads(cfg_json)
    t0 = time.time()
    rt, v3_code, bits_path, d2_path, s2m_path, fpa_path, x1_bundle = _find_input_assets()
    sys.path.insert(0, v3_code)
    from casmi import chem, fpnet, spectra as spmod

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_x1 = bool(cfg.get("use_x1", False)) or float((cfg.get("weights") or {}).get("x1", 0.0)) > 0
    d2 = rt.load_dreams_fp_safe(d2_path, device=dev) if (cfg.get("use_dreams", True) and d2_path) else None
    s2m, _ = rt.load_spec2mol_np(s2m_path, device=dev) if (cfg.get("use_s2m", True) and s2m_path) else (None, None)
    fpa = fpnet.load_model(fpa_path, device=dev) if (cfg.get("use_fpa", True) and fpa_path) else None
    assert not use_x1 or x1_bundle is not None, "casmi-scorer-x1full or casmi-spectrum-model-v1 missing"

    stats = rt.rescore_main_and_outsiders(
        main_parquet=main_pq,
        outsider_parquet=None if out_pq == "-" else out_pq,
        queries_parquet=queries_pq,
        bits_path=bits_path,
        fpnet_mod=fpnet,
        chem_mod=chem,
        sp_mod=spmod,
        dreams_model=d2,
        s2m_model=s2m,
        fpnet_a_model=fpa,
        weights=cfg.get("weights"),
        pos_weights=cfg.get("pos_weights"),
        neg_weights=cfg.get("neg_weights"),
        extra_kit_bundle=x1_bundle if use_x1 else None,
        device=dev,
    )
    print(f"[s2m_main] rescored {stats['rescored_molecules']}/{stats['total_active']} mols, "
          f"unique={stats['unique_smiles']}, outsiders={stats['has_outsiders']} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
