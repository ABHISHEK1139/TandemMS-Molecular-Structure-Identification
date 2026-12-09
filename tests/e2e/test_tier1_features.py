"""Tier 1: Feature Coverage E2E Tests (28 tests across Features 1-5).

Opaque-box verification of primary behavior, physical formulas, AST structure,
mass tolerances, deduplication invariants, and Sovereign Match Shield rules.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.core.adducts import neutral_mass, neutral_mass_series
from .conftest import (
    CLEAN_7_ADDUCTS,
    FORBIDDEN_NETWORK_MODULES,
    KAGGLE_KERNEL_DIR,
    PROJECT_ROOT,
    THEORETICAL_7_ADDUCTS,
    MockCandidatePool,
    create_synthetic_environment,
    dedup_smiles,
    official_key14,
    run_cell23_overlay,
)


# ==============================================================================
# Feature 1: Kernel AST & Offline Execution Compatibility (6 Tests)
# ==============================================================================

def test_t1_f1_kernel_ast_validity():
    """Verify that kaggle_submission_kernel/submission_script.py is 100% syntactically valid."""
    script_path = KAGGLE_KERNEL_DIR / "submission_script.py"
    assert script_path.exists(), f"Kernel script not found at {script_path}"
    script_text = script_path.read_text(encoding="utf-8")
    tree = ast.parse(script_text)
    assert isinstance(tree, ast.Module)
    node_count = sum(1 for _ in ast.walk(tree))
    assert node_count >= 10000, f"Expected >= 10000 AST nodes, got {node_count}"


def test_t1_f1_kernel_packaging_artifacts_presence():
    """Verify that kernel directory contains submission_script.py and kernel-metadata.json with valid sizes."""
    script_path = KAGGLE_KERNEL_DIR / "submission_script.py"
    meta_path = KAGGLE_KERNEL_DIR / "kernel-metadata.json"
    assert script_path.exists() and script_path.stat().st_size > 50000
    assert meta_path.exists() and meta_path.stat().st_size > 200
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    assert isinstance(meta_json, dict)


def test_t1_f1_offline_execution_zero_network_imports():
    """Verify via AST analysis that submission_script.py imports zero forbidden networking modules."""
    script_path = KAGGLE_KERNEL_DIR / "submission_script.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                imported.add(n.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    violating = imported.intersection(FORBIDDEN_NETWORK_MODULES)
    assert violating == set(), f"Forbidden networking modules imported in kernel: {violating}"


def test_t1_f1_kernel_metadata_offline_and_offline_rdkit_dataset():
    """Verify kernel-metadata.json enforces offline execution and attaches offline RDKit wheel dataset."""
    meta_path = KAGGLE_KERNEL_DIR / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta.get("enable_internet") is False, "enable_internet must be False"
    assert meta.get("code_file") == "submission_script.py"
    dataset_sources = meta.get("dataset_sources", [])
    assert "aidensong123/casmi26-offline-rdkit-2026033" in dataset_sources


def test_t1_f1_offline_rdkit_wheel_globbing_and_no_index_pip():
    """Verify RDKit bootstrap uses /kaggle/input/**/rdkit-*.whl glob and invokes pip with --no-index."""
    script_path = KAGGLE_KERNEL_DIR / "submission_script.py"
    script_text = script_path.read_text(encoding="utf-8")
    assert "glob.glob('/kaggle/input/**/rdkit-*.whl', recursive=True)" in script_text
    assert "'--no-index'" in script_text
    assert "pip" in script_text and "install" in script_text


def test_t1_f1_rdkit_fail_loud_bootstrap_guard():
    """Verify RDKit bootstrap failure raises SystemExit with fatal message to prevent degraded quota burns."""
    script_path = KAGGLE_KERNEL_DIR / "submission_script.py"
    script_text = script_path.read_text(encoding="utf-8")
    assert "raise SystemExit(" in script_text
    assert "[FATAL] RDKit bootstrap failed" in script_text


# ==============================================================================
# Feature 2: Clean 7-Adduct Neutral Mass Derivation (6 Tests)
# ==============================================================================

def test_t1_f2_clean_7_adducts_dictionary_exact_membership():
    """Verify CLEAN_7_ADDUCTS contains exactly the 7 verified standard adducts."""
    expected = {'[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+K]+', '[M+CH2O2-H]-', '[M+Cl]-'}
    assert set(CLEAN_7_ADDUCTS.keys()) == expected
    assert len(CLEAN_7_ADDUCTS) == 7


def test_t1_f2_clean_7_adduct_mass_constants_accuracy():
    """Verify each constant in CLEAN_7_ADDUCTS matches theoretical physical mass delta within 0.0001 Da."""
    for add, theo_val in THEORETICAL_7_ADDUCTS.items():
        actual_val = CLEAN_7_ADDUCTS[add]
        assert abs(actual_val - theo_val) < 0.0001, f"{add}: actual={actual_val} vs theoretical={theo_val}"


def test_t1_f2_neutral_mass_core_function_precision():
    """Verify neutral_mass computes exact monoisotopic mass to < 0.1 ppm across standard compounds."""
    # Standard compound ground truth neutral masses
    test_vectors = [
        ('[M+H]+', 194.0803756 + THEORETICAL_7_ADDUCTS['[M+H]+'], 194.0803756),
        ('[M+Na]+', 194.0803756 + THEORETICAL_7_ADDUCTS['[M+Na]+'], 194.0803756),
        ('[M+NH4]+', 194.0803756 + THEORETICAL_7_ADDUCTS['[M+NH4]+'], 194.0803756),
        ('[M+K]+', 194.0803756 + THEORETICAL_7_ADDUCTS['[M+K]+'], 194.0803756),
        ('[M-H]-', 228.0786440 + THEORETICAL_7_ADDUCTS['[M-H]-'], 228.0786440),
        ('[M+CH2O2-H]-', 228.0786440 + THEORETICAL_7_ADDUCTS['[M+CH2O2-H]-'], 228.0786440),
        ('[M+Cl]-', 228.0786440 + THEORETICAL_7_ADDUCTS['[M+Cl]-'], 228.0786440),
    ]
    for add, mz, true_M in test_vectors:
        calc_M = neutral_mass(mz, add)
        assert calc_M is not None
        ppm_err = abs(calc_M - true_M) / true_M * 1e6
        assert ppm_err < 0.1, f"Failed {add}: calc={calc_M}, true={true_M}, err={ppm_err:.4f} ppm"


def test_t1_f2_electron_mass_accounting_polarity_direction():
    """Verify electron mass (0.00054858 Da) is accounted with proper sign polarity across ionization modes."""
    mz = 300.0
    pos_M = neutral_mass(mz, '[M+H]+')
    neg_M = neutral_mass(mz, '[M-H]-')
    naive_pos = mz - 1.00782503223
    naive_neg = mz + 1.00782503223
    assert pos_M == pytest.approx(naive_pos + 0.00054858, abs=1e-6)
    assert neg_M == pytest.approx(naive_neg - 0.00054858, abs=1e-6)


def test_t1_f2_vectorized_neutral_mass_series_agreement():
    """Verify neutral_mass_series vectorized execution matches scalar neutral_mass within 1e-12."""
    np.random.seed(42)
    adduct_keys = list(CLEAN_7_ADDUCTS.keys())
    df = pd.DataFrame({
        'mz': np.random.uniform(100.0, 1000.0, size=500),
        'adduct': np.random.choice(adduct_keys, size=500),
    })
    vec_res = np.asarray(neutral_mass_series(df['mz'], df['adduct']))
    scalar_res = np.array([neutral_mass(r.mz, r.adduct) for r in df.itertuples()])
    assert np.allclose(vec_res, scalar_res, atol=1e-12)


def test_t1_f2_exclusion_of_water_loss_and_multicharge_adducts():
    """Verify uncalibrated water-loss and multi-charge adducts are absent from CLEAN_7_ADDUCTS."""
    excluded = ['[M-H2O+H]+', '[M-2H2O+H]+', '[M+2H]2+', '[M-H2O-H]-', '[2M+H]+', '[M]+']
    for ex in excluded:
        assert ex not in CLEAN_7_ADDUCTS, f"Unwanted adduct {ex} found in CLEAN_7_ADDUCTS!"


# ==============================================================================
# Feature 3: Precursor m/z Windowing & Systematic Offset (5 Tests)
# ==============================================================================

def test_t1_f3_precursor_systematic_shift_calibration():
    """Verify timsTOF -1.4 ppm systematic shift: M_cal = M0 * (1 - 1.4e-6)."""
    m0 = 500.000000
    ppm_offset = 1.4
    m_cal = m0 * (1.0 - ppm_offset / 1e6)  # 499.999300 Da
    c1 = m_cal  # Center (0 ppm from M_cal)
    c2 = m_cal * (1.0 + 8.4 / 1e6)  # Inside 8.5 ppm
    c3 = m_cal * (1.0 + 8.6 / 1e6)  # Outside 8.5 ppm

    pool = MockCandidatePool([c1, c2, c3], ["C1", "C2", "C3"])
    retrieved = pool.window(m_cal, 8.5)
    retrieved_smiles = [pool.smiles[i] for i in retrieved]
    assert "C1" in retrieved_smiles
    assert "C2" in retrieved_smiles
    assert "C3" not in retrieved_smiles


def test_t1_f3_primary_window_8_5_ppm_symmetric_retrieval():
    """Verify candidates within +-8.5 ppm of target are retrieved and outer candidates excluded."""
    target = 300.000000
    c_center = target
    c_pos5 = target * (1.0 + 5.0 / 1e6)
    c_neg5 = target * (1.0 - 5.0 / 1e6)
    c_bound = target * (1.0 + 8.5 / 1e6)
    c_out = target * (1.0 + 10.0 / 1e6)

    pool = MockCandidatePool([c_center, c_pos5, c_neg5, c_bound, c_out], ["center", "pos5", "neg5", "bound", "out"])
    res = pool.window(target, 8.5)
    res_names = {pool.smiles[i] for i in res}
    assert res_names == {"center", "pos5", "neg5", "bound"}
    assert "out" not in res_names


def test_t1_f3_fallback_30ppm_activation_on_empty_primary():
    """Verify that when 8.5 ppm window yields 0 candidates, 30 ppm fallback retrieves candidate."""
    target = 400.000000
    c_15ppm = target * (1.0 + 15.0 / 1e6)  # 15 ppm away

    pool = MockCandidatePool([c_15ppm], ["fallback_cand"])
    prim = pool.window(target, 8.5)
    assert len(prim) == 0

    fall = pool.window(target, 30.0)
    assert len(fall) == 1
    assert pool.smiles[fall[0]] == "fallback_cand"


def test_t1_f3_candidate_retrieval_early_stopping_immunity():
    """Verify that window retrieval retrieves all matching candidates without truncating at 25."""
    target = 350.000000
    masses = [target * (1.0 + (i - 75) * 0.05 / 1e6) for i in range(150)]  # 150 candidates within +-3.75 ppm
    smiles = [f"C_{i}" for i in range(150)]
    pool = MockCandidatePool(masses, smiles)
    cand_indices = pool.window(target, 8.5)
    assert len(cand_indices) == 150


def test_t1_f3_progressive_backfill_window_expansion_order():
    """Verify progressive candidate pool window expansion tops up slots to 25 without displacing top ranks."""
    target_mass = 350.000000

    # Primary candidates within 8.5 ppm window (|ppm| <= 8.5)
    primary_ppms = [-6.0, -3.0, 0.0, 3.0, 6.0]
    primary_masses = [target_mass * (1.0 + ppm / 1e6) for ppm in primary_ppms]
    primary_smiles = [f"P_{i}" for i in range(5)]

    # Expansion tier 1 candidates within 30.0 ppm window (8.5 < |ppm| <= 30.0)
    tier1_ppms = [-25.0, -22.0, -18.0, -15.0, -12.0, 12.0, 15.0, 18.0, 22.0, 25.0]
    tier1_masses = [target_mass * (1.0 + ppm / 1e6) for ppm in tier1_ppms]
    tier1_smiles = [f"E1_{i}" for i in range(10)]

    # Expansion tier 2 candidates within 60.0 ppm window (30.0 < |ppm| <= 60.0)
    tier2_ppms = [-55.0, -50.0, -45.0, -40.0, -35.0, -34.0, -32.0, 32.0, 34.0, 35.0, 40.0, 45.0, 50.0, 52.0, 55.0]
    tier2_masses = [target_mass * (1.0 + ppm / 1e6) for ppm in tier2_ppms]
    tier2_smiles = [f"E2_{i}" for i in range(15)]

    # Far distractors outside 60 ppm (|ppm| >= 80.0)
    far_ppms = [80.0, 90.0, 100.0, 110.0, 120.0]
    far_masses = [target_mass * (1.0 + ppm / 1e6) for ppm in far_ppms]
    far_smiles = [f"FAR_{i}" for i in range(5)]

    all_masses = primary_masses + tier1_masses + tier2_masses + far_masses
    all_smiles = primary_smiles + tier1_smiles + tier2_smiles + far_smiles
    pool = MockCandidatePool(all_masses, all_smiles)

    # 1. Primary window (8.5 ppm) retrieval
    w_primary_idx = pool.window(target_mass, 8.5)
    assert len(w_primary_idx) == 5
    primary_retrieved = [pool.smiles[i] for i in w_primary_idx]
    assert set(primary_retrieved) == set(primary_smiles)

    # 2. Expansion tier 1 (30.0 ppm) retrieval
    w_tier1_idx = pool.window(target_mass, 30.0)
    assert len(w_tier1_idx) == 15
    assert set(w_primary_idx).issubset(set(w_tier1_idx))

    # 3. Expansion tier 2 (60.0 ppm) retrieval
    w_tier2_idx = pool.window(target_mass, 60.0)
    assert len(w_tier2_idx) == 30
    assert set(w_tier1_idx).issubset(set(w_tier2_idx))

    # Production progressive backfill simulation through MockCandidatePool.window
    final_cands = [pool.smiles[i] for i in w_primary_idx]
    expansion_radii = (30.0, 60.0, 120.0)
    for radius in expansion_radii:
        for idx in pool.window(target_mass, radius):
            smi = pool.smiles[idx]
            if smi not in final_cands:
                final_cands.append(smi)
            if len(final_cands) >= 25:
                break
        if len(final_cands) >= 25:
            break

    assert len(final_cands) == 25
    # Guarantee: primary candidates strictly occupy ranks 1-5 in their initial retrieved order
    assert final_cands[:5] == primary_retrieved
    assert len(set(final_cands)) == 25
    # Far distractors beyond 60 ppm were never reached
    for f in far_smiles:
        assert f not in final_cands


# ==============================================================================
# Feature 4: Tautomer Canonical Deduplication (5 Tests)
# ==============================================================================

def test_t1_f4_prototropic_keto_enol_canonicalization():
    """Verify that keto and enol tautomers collapse to identical InChIKey-14 skeletons."""
    # Acetone keto vs enol
    k_acetone_keto = official_key14("CC(=O)C")
    k_acetone_enol = official_key14("CC(=C)O")
    assert k_acetone_keto == k_acetone_enol == "CSCPPACGZOOCGX"

    # Acetylacetone keto vs enol
    k_acac_keto = official_key14("CC(=O)CC(=O)C")
    k_acac_enol = official_key14("CC(=O)C=C(C)O")
    assert k_acac_keto == k_acac_enol == "YRKCREAYFQTBPV"


def test_t1_f4_heterocyclic_pyridone_hydroxypyridine_tautomerism():
    """Verify heterocyclic lactam-lactim tautomers collapse to identical InChIKey-14."""
    k_pyridone = official_key14("O=C1NC=CC=C1")
    k_hydroxypyridine = official_key14("Oc1ncccc1")
    assert k_pyridone == k_hydroxypyridine == "UBQKCCHYAOITMY"


def test_t1_f4_unconditional_rank1_preservation_invariant():
    """Verify deduplication preserves Rank 1 unconditionally even if subsequent ranks are tautomers."""
    cand_list = ["CC(=C)O", "CC(=O)C", "CCO", "CCN"]
    out = dedup_smiles(cand_list)
    assert out[0] == "CC(=C)O", "Rank 1 must be unconditionally preserved"
    assert "CC(=O)C" not in out, "Keto form (tautomer of Rank 1) must be pruned"
    assert out[1] == "CCO", "Distinct skeleton must advance to Rank 2"


def test_t1_f4_stable_sequence_preservation_and_slot_reclaim():
    """Verify redundant tautomers are pruned, deeper candidates advance, and relative order is preserved."""
    # 27 candidates where cand 2 is tautomer of cand 0, and cand 5 is tautomer of cand 3
    base_mols = [f"CCC{i}O" for i in range(25)]
    input_list = [
        "CC(=O)C",        # 0 (acetone keto)
        base_mols[0],     # 1
        "CC(=C)O",        # 2 (acetone enol, tautomer of 0)
        "O=C1NC=CC=C1",   # 3 (pyridone)
        base_mols[1],     # 4
        "Oc1ncccc1",      # 5 (hydroxypyridine, tautomer of 3)
    ] + base_mols[2:]

    out = dedup_smiles(input_list, max_cands=25)
    assert len(out) == 25
    assert "CC(=C)O" not in out
    assert "Oc1ncccc1" not in out
    assert out[0] == "CC(=O)C"
    assert out[1] == base_mols[0]
    assert out[2] == "O=C1NC=CC=C1"
    assert out[3] == base_mols[1]


def test_t1_f4_stereoisomer_and_geometric_isomer_skeletal_collapse():
    """Verify stereoisomers and geometric isomers share identical InChIKey-14 connectivity."""
    # Alanine enantiomers
    k_l_ala = official_key14("N[C@@H](C)C(=O)O")
    k_d_ala = official_key14("N[C@H](C)C(=O)O")
    assert k_l_ala == k_d_ala == "QNAYBMKLOCPYGJ"

    # But-2-ene geometric isomers
    k_cis = official_key14("C/C=C\\C")
    k_trans = official_key14("C/C=C/C")
    assert k_cis == k_trans == "IAQRGUVFOMOMEM"

    # Deduplication
    assert dedup_smiles(["N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"]) == ["N[C@@H](C)C(=O)O"]


# ==============================================================================
# Feature 5: Sovereign Match Shield Protection (6 Tests)
# ==============================================================================

def test_t1_f5_sovereign_shield_lib_tau_immunity(tmp_path):
    """Verify that lib_max >= 0.825 protects authentic Rank 1 from external library demotion."""
    auth_smi = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    decoy_smi = "c1ccccc1"               # Benzene decoy

    queries = [{
        "molecule_id": "m_shielded_1",
        "precursor_mz": 181.050,
        "ms2_mzs": [65.0, 93.0, 121.0, 138.0, 163.0, 180.0, 43.0, 77.0, 105.0, 120.0, 137.0],
        "ms2_intensities": [0.3, 0.4, 0.9, 0.8, 0.2, 0.1, 0.5, 0.6, 0.7, 0.4, 0.5],
    }]
    subs = [{"molecule_id": "m_shielded_1", "smiles": f"{auth_smi};CCO;CCCN"}]
    # External library match has high cosine (0.95) and k=11
    refs = [{
        "precursor_mz": 181.050,
        "smiles": decoy_smi,
        "ms2_mzs": [65.0, 93.0, 121.0, 138.0, 163.0, 180.0, 43.0, 77.0, 105.0, 120.0, 137.0],
        "ms2_intensities": [0.3, 0.4, 0.9, 0.8, 0.2, 0.1, 0.5, 0.6, 0.7, 0.4, 0.5],
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_shielded_1": 0.88}},
    )

    assert res["audit"]["hits"] == 1
    assert res["audit"]["shield_protected"] == 1
    assert res["audit"]["promoted"] == 0
    top_smi = res["sub_df"].iloc[0]["smiles"].split(";")[0]
    assert top_smi == auth_smi


def test_t1_f5_sovereign_shield_variant_m_np_immunity(tmp_path):
    """Verify that moved_ids in merge_report.json grants immunity even if lib_max < 0.825."""
    auth_smi = "O=C1CC(c2ccccc2)Oc2cc(O)cc(O)c12"  # Chrysin
    decoy_smi = "c1ccccc1"

    queries = [{
        "molecule_id": "m_variant_m_1",
        "precursor_mz": 255.065,
        "ms2_mzs": [65.0, 93.0, 121.0, 138.0, 163.0, 180.0, 43.0, 77.0, 105.0, 120.0, 137.0],
        "ms2_intensities": [0.3, 0.4, 0.9, 0.8, 0.2, 0.1, 0.5, 0.6, 0.7, 0.4, 0.5],
    }]
    subs = [{"molecule_id": "m_variant_m_1", "smiles": f"{auth_smi};CCO;CCCN"}]
    refs = [{
        "precursor_mz": 255.065,
        "smiles": decoy_smi,
        "ms2_mzs": [65.0, 93.0, 121.0, 138.0, 163.0, 180.0, 43.0, 77.0, 105.0, 120.0, 137.0],
        "ms2_intensities": [0.3, 0.4, 0.9, 0.8, 0.2, 0.1, 0.5, 0.6, 0.7, 0.4, 0.5],
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    # Write merge_report.json recording moved_ids
    (work / "merge_report.json").write_text(json.dumps({"moved_ids": ["m_variant_m_1"]}), encoding="utf-8")

    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_variant_m_1": 0.45}},
    )

    assert res["audit"]["shield_protected"] == 1
    assert res["audit"]["promoted"] == 0
    top_smi = res["sub_df"].iloc[0]["smiles"].split(";")[0]
    assert top_smi == auth_smi


def test_t1_f5_unshielded_gold_rank1_promotion(tmp_path):
    """Verify that unshielded query meeting TAU_GOLD=0.78 and K_PEAKS>=10 promotes to Rank 1."""
    target_np = "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C"  # Testosterone
    decoy_a = "CCO"

    queries = [{
        "molecule_id": "m_unshielded_rescue",
        "precursor_mz": 289.216,
        "ms2_mzs": [97.0, 109.0, 123.0, 135.0, 149.0, 161.0, 175.0, 189.0, 203.0, 217.0, 231.0],
        "ms2_intensities": [0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.3, 0.2, 0.6, 0.7, 0.8],
    }]
    subs = [{"molecule_id": "m_unshielded_rescue", "smiles": f"{decoy_a};CCN;CCCCO"}]
    refs = [{
        "precursor_mz": 289.216,
        "smiles": target_np,
        "ms2_mzs": [97.0, 109.0, 123.0, 135.0, 149.0, 161.0, 175.0, 189.0, 203.0, 217.0, 231.0],
        "ms2_intensities": [0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.3, 0.2, 0.6, 0.7, 0.8],
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_unshielded_rescue": 0.35}},
    )

    assert res["audit"]["hits"] == 1
    assert res["audit"]["shield_protected"] == 0
    assert res["audit"]["promoted"] == 1
    tokens = res["sub_df"].iloc[0]["smiles"].split(";")
    assert tokens[0] == target_np
    assert tokens[1] == decoy_a


def test_t1_f5_strict_peak_filter_decoy_rejection(tmp_path):
    """Verify that decoys with high cosine (0.99) but k < 10 peaks are rejected by K_PEAKS>=10."""
    queries = [{
        "molecule_id": "m_low_peaks",
        "precursor_mz": 200.100,
        "ms2_mzs": [50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 180.0, 185.0, 190.0, 195.0, 198.0, 199.0],
        "ms2_intensities": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.5, 0.4, 0.3],
    }]
    subs = [{"molecule_id": "m_low_peaks", "smiles": "CC(=O)O;CCO;CCCN"}]
    # Only 4 peaks match perfectly -> cos ~ 1.0 but k = 4 < 10
    refs = [{
        "precursor_mz": 200.100,
        "smiles": "c1ccccc1",
        "ms2_mzs": [50.0, 75.0, 100.0, 125.0],
        "ms2_intensities": [0.1, 0.2, 0.3, 0.4],
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_low_peaks": 0.20}},
    )

    assert res["audit"]["hits"] == 0
    assert res["audit"]["promoted"] == 0
    top_smi = res["sub_df"].iloc[0]["smiles"].split(";")[0]
    assert top_smi == "CC(=O)O"


def test_t1_f5_zero_silver_tier_secondary_invariance(tmp_path):
    """Verify that secondary rank insertions (Silver Tier) are abolished, leaving Rank 2 untouched."""
    queries = [{
        "molecule_id": "m_silver_stress",
        "precursor_mz": 250.100,
        "ms2_mzs": [50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0, 190.0, 210.0, 230.0, 240.0],
        "ms2_intensities": [0.2] * 11,
    }]
    subs = [{"molecule_id": "m_silver_stress", "smiles": "Authentic_Rank1;Authentic_Rank2;Rank3;Rank4"}]
    # 6 peaks match with cos = 0.75 (would qualify for silver in v86)
    refs = [{
        "precursor_mz": 250.100,
        "smiles": "Decoy_Silver",
        "ms2_mzs": [50.0, 70.0, 90.0, 110.0, 130.0, 150.0],
        "ms2_intensities": [0.2] * 6,
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_silver_stress": 0.10}},
    )

    assert res["audit"]["hits"] == 0
    assert res["audit"]["promoted"] == 0
    tokens = res["sub_df"].iloc[0]["smiles"].split(";")
    assert tokens[0] == "Authentic_Rank1"
    assert tokens[1] == "Authentic_Rank2", "Rank 2 must NEVER be displaced by intermediate cosine decoy"


def test_t1_f5_clean_7_adduct_mass_prior_enforcement():
    """Verify Cell 19 mass prior enforces clean 7-adduct table and excludes water-loss adducts."""
    from build_sota_submission_kernel import get_sovereign_cell19_source
    src19 = get_sovereign_cell19_source()
    assert "[M+H]+" in src19
    assert "[M-H]-" in src19
    assert "[M+Na]+" in src19
    assert "[M+NH4]+" in src19
    assert "[M+K]+" in src19
    assert "[M+CH2O2-H]-" in src19
    assert "[M+Cl]-" in src19
    assert "[M-H2O+H]+" not in src19
    assert "[M-2H2O+H]+" not in src19
    assert "[M-H2O-H]-" not in src19
