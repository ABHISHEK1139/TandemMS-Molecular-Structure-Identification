"""Adversarial Empirical Challenge Suite for Milestone 3 (teamwork_challenger_m3_1).

Tests the Sovereign Match Shield logic in scripts/build_sota_submission_kernel.py
and generated kaggle_submission_kernel/submission_script.py.

Empirical Challenge Scenarios:
1. Boundary condition: cosine = 0.77 (below TAU_GOLD 0.78) with K=15 peaks -> MUST NOT promote to Rank 1.
2. Boundary condition: cosine = 0.85 with K=9 peaks (below K_PEAKS 10) -> MUST NOT promote to Rank 1.
3. Decoy rejection: Silver tier decoys (cosine 0.72-0.75, K=3) -> MUST NOT be inserted into Rank 2 or any rank.
4. Shield protection: When internal library score >= LIB_TAU (0.825), external matches (even gold) MUST NOT usurp Rank 1.
5. Adduct rejection: Precursor calculations with water-loss adducts ([M-H2O+H]+, etc.) -> Cannot be produced by mass table.
6. Positive Boundary Promotion: cosine = 0.785 (> TAU_GOLD 0.78) with K=15 peaks (>= 10) -> DOES promote to Rank 1 when unshielded.
7. Verification of default parameters in get_sovereign_cell23_source() and patch_sovereign_match_shield().
8. Codebase Invariant Assertions: absence of Silver Tier and water-loss adducts.
9. End-to-end AST validation of scripts/build_sota_submission_kernel.py and kaggle_submission_kernel/submission_script.py.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from build_sota_submission_kernel import (
    CLEAN_7_ADDUCTS,
    get_sovereign_cell19_source,
    get_sovereign_cell23_source,
    patch_sovereign_match_shield,
)


def create_synthetic_test_env(
    tmp_path: Path,
    queries_data: List[Dict[str, Any]],
    submissions_data: List[Dict[str, str]],
    ref_spectra: List[Dict[str, Any]],
) -> tuple[Path, Path]:
    """Set up temporary test environment for Cell 23 execution."""
    work_dir = tmp_path / "working"
    inp_dir = tmp_path / "input"
    work_dir.mkdir(parents=True, exist_ok=True)
    inp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write submission.csv
    sub_df = pd.DataFrame(submissions_data)
    sub_df.to_csv(work_dir / "submission.csv", index=False)

    # 2. Write test.parquet
    test_rows = []
    for q in queries_data:
        test_rows.append({
            "molecule_id": q["molecule_id"],
            "precursor_mz": q["precursor_mz"],
            "ms2_mzs": np.array(q["ms2_mzs"], dtype=np.float64),
            "ms2_normalized_intensities": np.array(q["ms2_intensities"], dtype=np.float64),
            "ionization_mode": q.get("ionization_mode", "positive"),
            "adduct": q.get("adduct", "[M+H]+"),
        })
    pd.DataFrame(test_rows).to_parquet(inp_dir / "test.parquet")

    # 3. Write external reference library (Source A format)
    meta_rows = []
    mz_list = []
    in_list = []
    for ref in ref_spectra:
        meta_rows.append({
            "ionization_mode": ref.get("ionization_mode", "pos"),
            "precursor_mz": ref["precursor_mz"],
            "normalized_smiles": ref["smiles"],
            "exact_mass": ref.get("exact_mass", ref["precursor_mz"] - 1.007276),
        })
        mzs = np.array(ref["ms2_mzs"], dtype=np.float64)
        ints = np.array(ref["ms2_intensities"], dtype=np.float64)
        mz_list.append(mzs)
        in_list.append(ints)

    max_len = max((len(m) for m in mz_list), default=10)
    padded_mz = np.zeros((len(mz_list), max_len), dtype=np.float64)
    padded_in = np.zeros((len(in_list), max_len), dtype=np.float64)
    for idx, (m, it) in enumerate(zip(mz_list, in_list)):
        padded_mz[idx, :len(m)] = m
        padded_in[idx, :len(it)] = it

    meta_df = pd.DataFrame(meta_rows)
    meta_df.to_parquet(inp_dir / "ext_meta.parquet")
    np.save(inp_dir / "ext_mz.npy", padded_mz)
    np.save(inp_dir / "ext_in.npy", padded_in)

    return work_dir, inp_dir


def execute_sovereign_cell23(
    work_dir: Path,
    inp_dir: Path,
    custom_globals: Dict[str, Any] = None,
    tau_gold: float = None,
    lib_tau: float = None,
    k_peaks: int = None,
) -> Dict[str, Any]:
    """Execute get_sovereign_cell23_source() directly (using defaults if None)."""
    kwargs = {}
    if tau_gold is not None:
        kwargs["tau_gold"] = tau_gold
    if lib_tau is not None:
        kwargs["lib_tau"] = lib_tau
    if k_peaks is not None:
        kwargs["k_peaks"] = k_peaks

    src = get_sovereign_cell23_source(**kwargs)
    exec_globals: Dict[str, Any] = {"__name__": "__main__"}
    if custom_globals:
        exec_globals.update(custom_globals)

    exec(src, exec_globals)
    overlay_fn = exec_globals.get("_apex_extlib_overlay")
    assert overlay_fn is not None, "Function _apex_extlib_overlay not found in generated source!"
    overlay_fn(work=str(work_dir), inp=str(inp_dir))

    res_sub_path = work_dir / "submission.csv"
    res_audit_path = work_dir / "apex_extlib_audit.json"

    res_df = pd.read_csv(res_sub_path, dtype=str, keep_default_na=False) if res_sub_path.exists() else None
    audit_data = json.loads(res_audit_path.read_text(encoding="utf-8")) if res_audit_path.exists() else None
    return {"sub_df": res_df, "audit": audit_data, "src": src}


# ==============================================================================
# Challenge 1: Boundary Condition cosine = 0.77 (< TAU_GOLD 0.78), K=15 peaks
# ==============================================================================
def test_boundary_condition_cosine_077_k15_not_promoted(tmp_path):
    """Empirically assert: cosine = 0.77 with K=15 peaks MUST NOT promote to Rank 1."""
    prec = 320.150
    authentic_r1 = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    authentic_r2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"  # Ibuprofen
    cand_smiles = [authentic_r1, authentic_r2, "CCCO", "CCCCO"]
    external_smi = "c1ccccc1O"

    # 15 query peaks with equal intensities
    query_peaks = np.linspace(100.0, 240.0, 15).tolist()
    query_ints = np.ones(15).tolist()

    # Reference with same 15 peaks but v=27.65 -> cosine ~ 0.7705 (< 0.78)
    ref_peaks = list(query_peaks)
    ref_ints = np.ones(15)
    ref_ints[0] = 27.65
    ref_ints = ref_ints.tolist()

    work_dir, inp_dir = create_synthetic_test_env(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_cos077",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_cos077",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": external_smi,
            "ms2_mzs": ref_peaks,
            "ms2_intensities": ref_ints,
        }],
    )

    # Use default hardened parameters (tau_gold=0.78, lib_tau=0.825, k_peaks=10)
    res = execute_sovereign_cell23(work_dir=work_dir, inp_dir=inp_dir)

    out_df = res["sub_df"]
    audit = res["audit"]

    # MUST NOT be registered as hit because cos < TAU_GOLD (0.78)
    assert audit["hits"] == 0, f"Expected 0 hits for cos=0.77 < 0.78, got {audit['hits']}"
    assert audit["promoted"] == 0, f"Expected 0 promotions for cos=0.77 < 0.78, got {audit['promoted']}"

    result_ranks = out_df.loc[out_df["molecule_id"] == "mol_cos077", "smiles"].iloc[0].split(";")
    assert result_ranks[0] == authentic_r1, f"Authentic Rank 1 was displaced! Got {result_ranks[0]}"
    assert result_ranks[1] == authentic_r2, f"Authentic Rank 2 was displaced! Got {result_ranks[1]}"
    assert external_smi not in result_ranks


# ==============================================================================
# Challenge 2: Boundary Condition cosine = 0.85 with K=9 peaks (< K_PEAKS 10)
# ==============================================================================
def test_boundary_condition_cosine_085_k9_not_promoted(tmp_path):
    """Empirically assert: cosine = 0.85 with K=9 peaks MUST NOT promote to Rank 1."""
    prec = 340.200
    authentic_r1 = "CC(=O)Oc1ccccc1C(=O)O"
    authentic_r2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    cand_smiles = [authentic_r1, authentic_r2, "CCCO", "CCCCO"]
    external_smi = "c1ccccc1O"

    # 9 query peaks
    query_peaks = np.linspace(100.0, 180.0, 9).tolist()
    query_ints = np.ones(9).tolist()

    # Reference with same 9 peaks, v=12.38 -> cosine ~ 0.8505 (above 0.78, but k=9 < 10)
    ref_peaks = list(query_peaks)
    ref_ints = np.ones(9)
    ref_ints[0] = 12.38
    ref_ints = ref_ints.tolist()

    work_dir, inp_dir = create_synthetic_test_env(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_k9",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_k9",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": external_smi,
            "ms2_mzs": ref_peaks,
            "ms2_intensities": ref_ints,
        }],
    )

    # Use default hardened parameters (tau_gold=0.78, lib_tau=0.825, k_peaks=10)
    res = execute_sovereign_cell23(work_dir=work_dir, inp_dir=inp_dir)

    out_df = res["sub_df"]
    audit = res["audit"]

    # MUST NOT be registered as hit because k=9 < K_PEAKS (10)
    assert audit["hits"] == 0, f"Expected 0 hits for k=9 < 10, got {audit['hits']}"
    assert audit["promoted"] == 0, f"Expected 0 promotions for k=9 < 10, got {audit['promoted']}"

    result_ranks = out_df.loc[out_df["molecule_id"] == "mol_k9", "smiles"].iloc[0].split(";")
    assert result_ranks[0] == authentic_r1, f"Authentic Rank 1 was displaced! Got {result_ranks[0]}"
    assert result_ranks[1] == authentic_r2, f"Authentic Rank 2 was displaced! Got {result_ranks[1]}"
    assert external_smi not in result_ranks


# ==============================================================================
# Challenge 3: Decoy Rejection: Silver Tier Decoys (cosine 0.72-0.75, K=3)
# ==============================================================================
@pytest.mark.parametrize("cos_val,v_weight", [(0.72, 4.5), (0.75, 3.2)])
def test_decoy_rejection_silver_tier_not_inserted_any_rank(tmp_path, cos_val, v_weight):
    """Empirically assert: Silver tier decoys (cosine 0.72-0.75, K=3) MUST NOT be inserted into Rank 2 or any rank."""
    prec = 290.100
    authentic_r1 = "CC(=O)Oc1ccccc1C(=O)O"
    authentic_r2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    authentic_r3 = "c1ccccc1C(=O)O"
    cand_smiles = [authentic_r1, authentic_r2, authentic_r3, "CCCO", "CCCCO"]
    decoy_smi = "c1ccccc1"

    query_peaks = [100.0, 150.0, 200.0]
    query_ints = [1.0, 1.0, 1.0]

    ref_peaks = [100.0, 150.0, 200.0]
    ref_ints = [v_weight, 1.0, 1.0]

    work_dir, inp_dir = create_synthetic_test_env(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_silver",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_silver",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": decoy_smi,
            "ms2_mzs": ref_peaks,
            "ms2_intensities": ref_ints,
        }],
    )

    res = execute_sovereign_cell23(work_dir=work_dir, inp_dir=inp_dir)

    out_df = res["sub_df"]
    audit = res["audit"]

    # Decoy MUST NOT be a hit or promoted
    assert audit["hits"] == 0
    assert audit["promoted"] == 0

    result_ranks = out_df.loc[out_df["molecule_id"] == "mol_silver", "smiles"].iloc[0].split(";")
    assert result_ranks[0] == authentic_r1
    assert result_ranks[1] == authentic_r2
    assert result_ranks[2] == authentic_r3
    assert decoy_smi not in result_ranks, f"Decoy {decoy_smi} was inserted into candidate list!"


# ==============================================================================
# Challenge 4: Shield Protection: Internal Library Score >= LIB_TAU (0.825)
# ==============================================================================
@pytest.mark.parametrize("shield_score", [0.825, 0.850, 0.950])
def test_shield_protection_against_gold_external_matches(tmp_path, shield_score):
    """Empirically assert: When internal score >= LIB_TAU (0.825), external gold matches MUST NOT usurp Rank 1."""
    prec = 380.180
    authentic_r1 = "c1ccc2c(c1)ccc3c2ccc4c3cccc4"  # Chrysene
    gold_ext_smi = "C1=CC=C(C=C1)C2=CC=CC=C2"  # Biphenyl
    cand_smiles = [authentic_r1, "CCO", "CCCO", "CCCCO"]

    # 15 peaks matching with high cosine (~0.95)
    query_peaks = np.linspace(80.0, 360.0, 15).tolist()
    query_ints = np.linspace(10.0, 100.0, 15).tolist()

    work_dir, inp_dir = create_synthetic_test_env(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_shield_prot",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_shield_prot",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": gold_ext_smi,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
    )

    # Provide internal library evidence >= 0.825
    custom_globals = {"lib_max": {"mol_shield_prot": shield_score}}

    res = execute_sovereign_cell23(work_dir=work_dir, inp_dir=inp_dir, custom_globals=custom_globals)

    out_df = res["sub_df"]
    audit = res["audit"]

    assert audit["hits"] == 1, "Gold match should be detected as hit"
    assert audit["shield_protected"] == 1, "Match should be protected by Sovereign Shield"
    assert audit["promoted"] == 0, "No promotion allowed on shielded query"

    result_ranks = out_df.loc[out_df["molecule_id"] == "mol_shield_prot", "smiles"].iloc[0].split(";")
    assert result_ranks[0] == authentic_r1, f"Authentic Rank 1 was usurped by external match! Got {result_ranks[0]}"
    assert result_ranks == cand_smiles


# ==============================================================================
# Challenge 5: Adduct Rejection: Water-Loss Adducts Cannot Be Produced by Mass Table
# ==============================================================================
def test_water_loss_adduct_rejection_in_cell19_mass_table(tmp_path):
    """Empirically assert: Precursor calculations with water-loss adducts cannot be produced by Cell 19."""
    # Check CLEAN_7_ADDUCTS in build_sota_submission_kernel.py
    for bad_adduct in ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-", "[M-H2O]+", "[M+HCOO]-"]:
        assert bad_adduct not in CLEAN_7_ADDUCTS, f"Destructive adduct {bad_adduct} found in CLEAN_7_ADDUCTS!"

    assert set(CLEAN_7_ADDUCTS.keys()) == {
        "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+CH2O2-H]-", "[M+Cl]-"
    }

    # Execute Cell 19 code in a synthetic environment containing test queries with water-loss adducts
    c19_src = get_sovereign_cell19_source()

    # Assert source contains clean 7 adducts and no water-loss adducts
    for bad_adduct in ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-", "[M-H2O]+", "[M+HCOO]-"]:
        assert bad_adduct not in c19_src, f"Destructive adduct {bad_adduct} found in Cell 19 source!"

    comp_dir = tmp_path / "comp"
    root_dir = tmp_path / "root"
    comp_dir.mkdir(parents=True, exist_ok=True)
    root_dir.mkdir(parents=True, exist_ok=True)

    # test.parquet with water-loss adduct and standard adduct
    test_df = pd.DataFrame([
        {"molecule_id": "mol_waterloss", "precursor_mz": 300.100, "adduct": "[M-H2O+H]+"},
        {"molecule_id": "mol_valid", "precursor_mz": 300.100, "adduct": "[M+H]+"},
    ])
    test_df.to_parquet(comp_dir / "test.parquet")

    # neural_candidate_features.parquet
    feat_df = pd.DataFrame([
        {"molecule_id": "mol_waterloss", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"molecule_id": "mol_valid", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ])
    feat_df.to_parquet(root_dir / "neural_candidate_features.parquet")

    exec_globals: Dict[str, Any] = {
        "MASS_ON": True,
        "PIPELINE_DONE": True,
        "COMP": comp_dir,
        "ROOT": root_dir,
        "MASS_CENTER": 0.0,
        "MASS_FREE": 5.0,
        "MASS_FULL": 15.0,
        "MASS_W": 0.10,
        "V8": "test",
        "pd": pd,
        "np": np,
    }

    exec(c19_src, exec_globals)

    mass_ppm = exec_globals.get("MASS_PPM", {})
    mass_pen = exec_globals.get("MASS_PEN", {})

    # Water-loss adduct query must be completely omitted from mass calculations
    assert "mol_waterloss" not in mass_ppm, "Water-loss adduct was erroneously evaluated in MASS_PPM!"
    assert "mol_waterloss" not in mass_pen, "Water-loss adduct produced an erroneous penalty in MASS_PEN!"

    # Valid adduct query must be evaluated
    assert "mol_valid" in mass_ppm, "Valid [M+H]+ query was not evaluated in MASS_PPM"


# ==============================================================================
# Challenge 6: Positive Boundary Promotion: cosine = 0.785 (> 0.78), K=15 peaks (>= 10)
# ==============================================================================
def test_positive_boundary_gold_match_promotes_unshielded(tmp_path):
    """Empirically assert: cosine = 0.785 (> 0.78) with K=15 (>= 10) DOES promote to Rank 1 when unshielded."""
    prec = 320.150
    authentic_r1 = "CC(=O)Oc1ccccc1C(=O)O"
    authentic_r2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    cand_smiles = [authentic_r1, authentic_r2, "CCCO", "CCCCO"]
    gold_ext_smi = "c1ccccc1O"

    query_peaks = np.linspace(100.0, 240.0, 15).tolist()
    query_ints = np.ones(15).tolist()

    # Reference with same 15 peaks, v=25.012 -> cosine ~ 0.7855 (> 0.78)
    ref_peaks = list(query_peaks)
    ref_ints = np.ones(15)
    ref_ints[0] = 25.012
    ref_ints = ref_ints.tolist()

    work_dir, inp_dir = create_synthetic_test_env(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_gold_promo",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_gold_promo",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": gold_ext_smi,
            "ms2_mzs": ref_peaks,
            "ms2_intensities": ref_ints,
        }],
    )

    res = execute_sovereign_cell23(work_dir=work_dir, inp_dir=inp_dir)

    out_df = res["sub_df"]
    audit = res["audit"]

    # Match meets all criteria and query is unshielded -> MUST PROMOTE
    assert audit["hits"] == 1
    assert audit["promoted"] == 1
    assert audit["shield_protected"] == 0

    result_ranks = out_df.loc[out_df["molecule_id"] == "mol_gold_promo", "smiles"].iloc[0].split(";")
    assert result_ranks[0] == gold_ext_smi, f"Gold candidate failed to promote to Rank 1! Got {result_ranks[0]}"
    assert result_ranks[1] == authentic_r1, f"Former Rank 1 was displaced incorrectly! Got {result_ranks[1]}"


# ==============================================================================
# Challenge 7: Hardened Sovereign Match Shield Default Parameter Invariants
# ==============================================================================
def test_sovereign_cell23_default_parameters():
    """Verify default parameters of get_sovereign_cell23_source() match specifications."""
    src = get_sovereign_cell23_source()

    assert "TAU_GOLD = 0.78" in src, "TAU_GOLD default must be 0.78"
    assert "K_PEAKS = 10" in src, "K_PEAKS default must be 10"
    assert "LIB_TAU = 0.825" in src, "LIB_TAU default must be 0.825"

    # Silver tier abolition
    assert "TAU_SILVER" not in src
    assert "K_SILVER" not in src
    assert "hits_silver" not in src
    assert "promoted_silver" not in src

    # Sovereign shield components
    assert "is_shielded" in src
    assert "sovereign_mids" in src
    assert "shield_protected_count" in src


# ==============================================================================
# Challenge 8: Kernel Builder Execution and Python AST Validation
# ==============================================================================
def test_kernel_builder_ast_and_output():
    """Verify build_sota_submission_kernel.py and generated submission_script.py parse cleanly."""
    builder_path = ROOT / "scripts" / "build_sota_submission_kernel.py"
    assert builder_path.is_file(), f"Missing {builder_path}"
    ast.parse(builder_path.read_text(encoding="utf-8"))

    sub_script_path = ROOT / "kaggle_submission_kernel" / "submission_script.py"
    assert sub_script_path.is_file(), f"Missing {sub_script_path}"
    ast.parse(sub_script_path.read_text(encoding="utf-8"))
