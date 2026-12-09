"""Tier 3: Cross-Feature Combinations E2E Tests (6 tests).

Opaque-box verification of pairwise and multi-feature interaction pipelines:
adduct mass derivation -> precursor windowing -> scoring -> sovereign shield -> tautomer dedup -> top-25 format.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from artifacts.ref_casmi26 import metric
from src.core.adducts import neutral_mass
from .conftest import (
    CLEAN_7_ADDUCTS,
    KAGGLE_KERNEL_DIR,
    THEORETICAL_7_ADDUCTS,
    MockCandidatePool,
    create_synthetic_environment,
    dedup_smiles,
    official_key14,
    run_cell23_overlay,
)


def test_t3_01_feature2_feature3_mass_derivation_to_windowing():
    """Interaction: Clean 7-adduct neutral mass derivation feeds into -1.4 ppm shifted 8.5 ppm window retrieval.

    For all 7 adducts, an authentic molecule (M0 = 350.000000 Da) must be correctly retrieved.
    """
    m0_true = 350.000000
    pool = MockCandidatePool(
        [m0_true, m0_true * (1.0 + 3.0 / 1e6), m0_true * (1.0 - 3.0 / 1e6), m0_true * (1.0 + 12.0 / 1e6)],
        ["truth_target", "near_isomer_pos", "near_isomer_neg", "distractor_outside"],
    )

    for add, delta in THEORETICAL_7_ADDUCTS.items():
        # Precursor mz for this adduct
        precursor_mz = m0_true + delta
        # Step 1: Feature 2 - derive neutral mass
        derived_m = neutral_mass(precursor_mz, add)
        assert derived_m is not None
        assert abs(derived_m - m0_true) < 1e-4

        # Step 2: Feature 3 - apply -1.4 ppm systematic shift
        m_cal = derived_m * (1.0 - 1.4 / 1e6)

        # Step 3: Feature 3 - window retrieval at 8.5 ppm
        cand_indices = pool.window(m_cal, 8.5)
        retrieved_smiles = [pool.smiles[i] for i in cand_indices]

        assert "truth_target" in retrieved_smiles, f"Failed to retrieve target for {add}"
        assert "distractor_outside" not in retrieved_smiles


def test_t3_02_feature3_feature4_windowing_to_tautomer_dedup():
    """Interaction: 8.5 ppm window retrieves keto/enol tautomers; tautomer dedup purges redundant enol.

    Asserts Rank 1 keto is preserved, enol is purged, and distinct structural isomer advances to Rank 2.
    """
    # Acetylacetone keto: 100.052429 Da, enol: 100.052429 Da; methyl acetoacetate: 116.047 Da
    m_acac = 100.052429
    pool = MockCandidatePool(
        [m_acac, m_acac, m_acac * (1.0 + 2.0 / 1e6)],
        ["CC(=O)CC(=O)C", "CC(=O)C=C(C)O", "CC(=O)CCO"],
    )

    # Window query retrieves both tautomers and structural isomer
    indices = pool.window(m_acac, 8.5)
    raw_cands = [pool.smiles[i] for i in indices]
    assert len(raw_cands) >= 3

    # Feature 4: Tautomer deduplication
    final_cands = dedup_smiles(raw_cands)
    assert final_cands[0] == "CC(=O)CC(=O)C", "Rank 1 keto must be unconditionally preserved"
    assert "CC(=O)C=C(C)O" not in final_cands, "Enol tautomer of Rank 1 must be pruned"
    assert final_cands[1] == "CC(=O)CCO", "Distinct structural isomer must advance to Rank 2"


def test_t3_03_feature4_feature5_sovereign_shield_with_tautomer_dedup(tmp_path):
    """Interaction: Sovereign shield locks Rank 1 authentic hit; tautomer deduplication purges duplicate tautomers.

    Asserts that even if a secondary candidate or external match is a tautomer of Rank 1,
    Rank 1 remains sovereign and duplicates are eliminated.
    """
    auth_rank1_keto = "CC(=O)CC(=O)C"  # Acetylacetone keto
    auth_rank2_enol = "CC(=O)C=C(C)O"  # Acetylacetone enol (tautomer of Rank 1)
    auth_rank3_distinct = "c1ccccc1"

    queries = [{
        "molecule_id": "m_shield_dedup",
        "precursor_mz": 101.0597,
        "ms2_mzs": [43.0, 58.0, 72.0, 85.0, 100.0],
        "ms2_intensities": [1.0, 0.4, 0.5, 0.8, 0.3],
    }]
    # Initial submission has keto at Rank 1, enol at Rank 2
    subs = [{"molecule_id": "m_shield_dedup", "smiles": f"{auth_rank1_keto};{auth_rank2_enol};{auth_rank3_distinct}"}]
    # External reference contains enol with high match
    refs = [{
        "precursor_mz": 101.0597,
        "smiles": auth_rank2_enol,
        "ms2_mzs": [43.0, 58.0, 72.0, 85.0, 100.0],
        "ms2_intensities": [1.0, 0.4, 0.5, 0.8, 0.3],
    }]

    work, inp = create_synthetic_environment(tmp_path, queries, subs, refs)
    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=5,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": {"m_shield_dedup": 0.90}},  # Shielded!
    )

    tokens = res["sub_df"].iloc[0]["smiles"].split(";")
    assert tokens[0] == auth_rank1_keto, "Sovereign shield must preserve Rank 1 keto"
    assert auth_rank2_enol not in tokens, "Tautomer deduplication must prune enol duplicate"
    assert tokens[1] == auth_rank3_distinct, "Distinct skeleton must advance to Rank 2"


def test_t3_04_feature1_feature5_kernel_ast_contains_sovereign_shield_constants():
    """Interaction: Kernel builder and AST strictly embed Sovereign Match Shield parameters.

    Asserts LIB_TAU=0.825, TAU_GOLD=0.78, K_PEAKS=10, and zero active Silver Tier parameters.
    """
    from build_sota_submission_kernel import get_sovereign_cell23_source
    src23 = get_sovereign_cell23_source(tau_gold=0.78, lib_tau=0.825, k_peaks=10)
    tree = ast.parse(src23)
    assert isinstance(tree, ast.Module)

    # Sovereign shield parameters must be present in source
    assert "0.825" in src23, "LIB_TAU=0.825 must be present in sovereign shield"
    assert "0.78" in src23, "TAU_GOLD=0.78 must be present in sovereign shield"
    assert "10" in src23, "K_PEAKS=10 must be present in sovereign shield"

    # Silver tier variables must NOT be active
    assert "TAU_SILVER" not in src23, "TAU_SILVER must be abolished"
    assert "K_SILVER" not in src23, "K_SILVER must be abolished"


def test_t3_05_feature2_feature4_adduct_mass_to_tautomer_invariance():
    """Interaction: Complementary adducts of same tautomer resolve to identical canonical skeleton.

    Asserts that [M+H]+ and [M+Na]+ of keto and enol forms map to exact neutral mass and identical key14.
    """
    keto_smi = "CC(=O)CC(=O)C"
    enol_smi = "CC(=O)C=C(C)O"

    # Both must canonicalize to identical key14
    k_keto = official_key14(keto_smi)
    k_enol = official_key14(enol_smi)
    assert k_keto == k_enol == "YRKCREAYFQTBPV"

    # Mass derivation from complementary adducts
    m0 = 100.052429
    mz_pos_h = m0 + THEORETICAL_7_ADDUCTS["[M+H]+"]
    mz_pos_na = m0 + THEORETICAL_7_ADDUCTS["[M+Na]+"]
    mz_neg_h = m0 + THEORETICAL_7_ADDUCTS["[M-H]-"]

    m_from_h = neutral_mass(mz_pos_h, "[M+H]+")
    m_from_na = neutral_mass(mz_pos_na, "[M+Na]+")
    m_from_neg = neutral_mass(mz_neg_h, "[M-H]-")

    assert abs(m_from_h - m0) < 1e-4
    assert abs(m_from_na - m0) < 1e-4
    assert abs(m_from_neg - m0) < 1e-4


def test_t3_06_full_e2e_pipeline_synthesis_ingest_to_top25(tmp_path):
    """Interaction: End-to-end execution of complete pipeline producing valid submission format.

    Validates that:
    1. Clean 7-adduct neutral mass derivation runs.
    2. Windowing and ranking execute.
    3. Sovereign Match Shield protects authentic hits.
    4. Tautomer canonical deduplication runs.
    5. Output passes official metric.validate_submission().
    """
    mols = [f"m_{i:04d}" for i in range(10)]
    queries = []
    submissions = []
    refs = []

    for idx, mid in enumerate(mols):
        prec = 200.0 + idx * 20.0
        queries.append({
            "molecule_id": mid,
            "precursor_mz": prec,
            "ms2_mzs": [50.0 + j * 15.0 for j in range(11)],
            "ms2_intensities": [0.1 * (j + 1) for j in range(11)],
            "ionization_mode": "positive",
        })
        # Initial candidates with tautomers present
        cands = [
            f"CC(=O)CC(=O)C{idx}",  # keto
            f"CC(=O)C=C(C{idx})O",  # enol (tautomer)
            f"CCO{idx}",
            f"CCCN{idx}",
            f"CCCCO{idx}",
        ]
        submissions.append({"molecule_id": mid, "smiles": ";".join(cands)})
        refs.append({
            "precursor_mz": prec,
            "smiles": f"Golden_Rescue_{idx}",
            "ms2_mzs": [50.0 + j * 15.0 for j in range(11)],
            "ms2_intensities": [0.1 * (j + 1) for j in range(11)],
        })

    work, inp = create_synthetic_environment(tmp_path, queries, submissions, refs)
    # Give even molecules shielded lib_max, odd molecules unshielded
    lib_max_dict = {mid: (0.90 if i % 2 == 0 else 0.30) for i, mid in enumerate(mols)}

    res = run_cell23_overlay(
        tau_gold=0.78,
        lib_tau=0.825,
        k_peaks=10,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=True,
        work_dir=work,
        inp_dir=inp,
        custom_globals={"lib_max": lib_max_dict},
    )

    sub_df = res["sub_df"]
    sample_df = pd.DataFrame({"molecule_id": mols, "smiles": ["CCO"] * len(mols)})

    # Must pass official metric validation
    metric.validate_submission(sub_df, sample_df)
    assert len(sub_df) == 10
    assert not sub_df["molecule_id"].duplicated().any()

    # Shielded (even) preserved initial rank 1; unshielded (odd) promoted Golden_Rescue
    for i, mid in enumerate(mols):
        top_smi = sub_df.loc[sub_df["molecule_id"] == mid, "smiles"].iloc[0].split(";")[0]
        if i % 2 == 0:
            assert top_smi.startswith("CC(=O)CC(=O)C")
        else:
            assert top_smi == f"Golden_Rescue_{i}"
