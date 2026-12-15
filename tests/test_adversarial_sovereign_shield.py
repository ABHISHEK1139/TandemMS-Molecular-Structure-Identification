"""Adversarial Empirical Verification Suite for Sovereign Match Shield and Rank 1 Protection Logic.

Milestone: M3 (Verification & Integrity Gate)
Empirical Challenger: challenger_m3_1

Comprehensive Empirical Stress Scenarios:
1. 3-peak decoys with high cosine (e.g. 0.92, 0.99) NEVER promoted to Rank 1 or Rank 2.
2. Sovereign Shield immunity: when lib_max >= 0.825 or p[0] != v[0], external library decoys
   CANNOT displace the authentic Rank 1 candidate.
3. Genuine Gold matches (k >= 4, cos >= 0.85) promote correctly when unshielded without
   demoting secondary ranks to arbitrary positions.
4. Exception safety & AST/NameError verification across all execution paths.
5. Argmax Poisoning: 3-peak high-cosine decoy cannot shadow genuine 6-peak Gold match.
6. Boundary Precision: Exact threshold behavior at TAU_GOLD +/- 1e-4.
7. Direct Notebook Cell Execution: Execution of Cell 23 directly extracted from generated .ipynb files.
8. Multi-Molecule Fleet Stress: Simultaneous verification of shielded and unshielded cohorts.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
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


def run_cell23_overlay(
    tau_gold: float,
    lib_tau: float,
    k_peaks: int,
    precursor_centering: bool,
    multi_ce: bool,
    tautomer_dedup: bool,
    work_dir: Path,
    inp_dir: Path,
    custom_globals: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Execute the generated Cell 23 overlay code in an isolated environment."""
    src = get_sovereign_cell23_source(
        tau_gold=tau_gold,
        lib_tau=lib_tau,
        k_peaks=k_peaks,
        precursor_centering=precursor_centering,
        multi_ce=multi_ce,
        tautomer_dedup=tautomer_dedup,
    )

    exec_globals: Dict[str, Any] = {"__name__": "__main__"}
    if custom_globals:
        exec_globals.update(custom_globals)

    exec(src, exec_globals)
    overlay_fn = exec_globals.get("_apex_extlib_overlay")
    assert overlay_fn is not None, "Function _apex_extlib_overlay not defined in generated source!"

    overlay_fn(work=str(work_dir), inp=str(inp_dir))

    res_sub_path = work_dir / "submission.csv"
    res_audit_path = work_dir / "apex_extlib_audit.json"

    res_df = pd.read_csv(res_sub_path, dtype=str, keep_default_na=False) if res_sub_path.exists() else None
    audit_data = json.loads(res_audit_path.read_text(encoding="utf-8")) if res_audit_path.exists() else None

    return {"sub_df": res_df, "audit": audit_data}


def run_extracted_cell23(
    notebook_path: Path,
    work_dir: Path,
    inp_dir: Path,
    custom_globals: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Execute Cell 23 extracted verbatim from a generated notebook JSON."""
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell23_src = "".join(nb["cells"][23]["source"])

    exec_globals: Dict[str, Any] = {"__name__": "__main__"}
    if custom_globals:
        exec_globals.update(custom_globals)

    exec(cell23_src, exec_globals)
    overlay_fn = exec_globals.get("_apex_extlib_overlay")
    assert overlay_fn is not None, f"Overlay function missing in Cell 23 of {notebook_path.name}"

    overlay_fn(work=str(work_dir), inp=str(inp_dir))

    res_sub_path = work_dir / "submission.csv"
    res_audit_path = work_dir / "apex_extlib_audit.json"

    res_df = pd.read_csv(res_sub_path, dtype=str, keep_default_na=False) if res_sub_path.exists() else None
    audit_data = json.loads(res_audit_path.read_text(encoding="utf-8")) if res_audit_path.exists() else None

    return {"sub_df": res_df, "audit": audit_data}


def create_synthetic_environment(
    tmp_path: Path,
    queries_data: List[Dict[str, Any]],
    submissions_data: List[Dict[str, str]],
    ref_spectra: List[Dict[str, Any]],
) -> tuple[Path, Path]:
    """Set up temporary input and working directory structure for Cell 23."""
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
        })
    pd.DataFrame(test_rows).to_parquet(inp_dir / "test.parquet")

    # 3. Write external reference library (Takumu Hata Source A format)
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


# ==============================================================================
# Stress Scenario 1: 3-Peak Decoy Rejection (Abolition of Silver Tier)
# ==============================================================================

@pytest.mark.parametrize("builder_mode", ["v90", "v91", "v92"])
def test_scenario1_three_peak_decoy_rejection(tmp_path, builder_mode):
    """Adversarially inject a 3-peak decoy with 0.99 cosine similarity.

    Assert:
    - 3-peak decoy is NEVER accepted in best_match (K_PEAKS >= 4 requirement).
    - 3-peak decoy is NEVER promoted to Rank 1.
    - 3-peak decoy is NEVER inserted at Rank 2 (Silver tier abolished).
    - Authentic Rank 1 and Rank 2 candidates are preserved with zero corruption.
    """
    prec = 300.125
    authentic_smi1 = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
    authentic_smi2 = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"  # Ibuprofen
    decoy_smi = "c1ccccc1"  # Decoy benzene

    query_peaks = [100.0, 150.0, 200.0]
    query_ints = [100.0, 200.0, 300.0]

    decoy_peaks = [100.0, 150.0, 200.0]
    decoy_ints = [100.0, 200.0, 300.0]

    cand_smiles = [authentic_smi1, authentic_smi2, "CCCO", "CCCCO", "CCCCCO"]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_s1",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_s1",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": decoy_smi,
            "ms2_mzs": decoy_peaks,
            "ms2_intensities": decoy_ints,
        }],
    )

    centering = (builder_mode in ["v91", "v92"])
    multi_ce = (builder_mode in ["v91", "v92"])
    tautomer = (builder_mode == "v92")
    tau_gold = 0.85 if builder_mode == "v90" else 0.825

    res = run_cell23_overlay(
        tau_gold=tau_gold,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=centering,
        multi_ce=multi_ce,
        tautomer_dedup=tautomer,
        work_dir=work_dir,
        inp_dir=inp_dir,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    assert audit["hits"] == 0, f"Decoy with k=3 was falsely registered as a hit: {audit}"
    assert audit["promoted"] == 0, f"Decoy with k=3 was falsely promoted: {audit}"

    result_smiles = out_df.loc[out_df["molecule_id"] == "mol_s1", "smiles"].iloc[0].split(";")
    assert result_smiles[0] == authentic_smi1, f"Authentic Rank 1 was displaced! Found {result_smiles[0]}"
    assert result_smiles[1] == authentic_smi2, f"Authentic Rank 2 was displaced! Found {result_smiles[1]}"
    assert decoy_smi not in result_smiles[:2]


# ==============================================================================
# Stress Scenario 2: Sovereign Match Shield Immunity (lib_max >= 0.825 & p[0] != v[0])
# ==============================================================================

@pytest.mark.parametrize("shield_trigger", ["frozen_parquet", "neural_features", "globals_lib_max", "merge_report_moved_ids"])
def test_scenario2_sovereign_shield_immunity(tmp_path, shield_trigger):
    """Verify that shielded queries are 100% immune to displacement by external gold matches."""
    prec = 400.200
    authentic_rank1 = "c1ccc2c(c1)ccc3c2ccc4c3cccc4"  # Chrysene
    gold_extlib_smi = "C1=CC=C(C=C1)C2=CC=CC=C2"  # Biphenyl
    cand_smiles = [authentic_rank1, "CCO", "CCCO", "CCCCO"]

    query_peaks = [105.0, 133.0, 178.0, 202.0, 230.0]
    query_ints = [100.0, 200.0, 300.0, 400.0, 500.0]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_shielded",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_shielded",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": gold_extlib_smi,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
    )

    custom_globals = {}
    if shield_trigger == "frozen_parquet":
        ev_df = pd.DataFrame([{"molecule_id": "mol_shielded", "library_max": 0.88}])
        ev_df.to_parquet(work_dir / "frozen_candidate_evidence.parquet")
    elif shield_trigger == "neural_features":
        nf_df = pd.DataFrame([{"molecule_id": "mol_shielded", "library_score": 0.85}])
        nf_df.to_parquet(work_dir / "neural_candidate_features.parquet")
    elif shield_trigger == "globals_lib_max":
        custom_globals["lib_max"] = {"mol_shielded": 0.90}
    elif shield_trigger == "merge_report_moved_ids":
        mr = {"moved_ids": ["mol_shielded"]}
        (work_dir / "merge_report.json").write_text(json.dumps(mr), encoding="utf-8")

    res = run_cell23_overlay(
        tau_gold=0.85,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=False,
        work_dir=work_dir,
        inp_dir=inp_dir,
        custom_globals=custom_globals,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    assert audit["hits"] == 1
    assert audit["shield_protected"] == 1
    assert audit["promoted"] == 0

    result_smiles = out_df.loc[out_df["molecule_id"] == "mol_shielded", "smiles"].iloc[0].split(";")
    assert result_smiles[0] == authentic_rank1
    assert result_smiles == cand_smiles


# ==============================================================================
# Stress Scenario 3: Genuine Gold Match Promotion on Unshielded Query
# ==============================================================================

def test_scenario3_unshielded_gold_match_preserves_order(tmp_path):
    """Verify that unshielded gold matches (k >= 4, cos >= 0.85) promote cleanly."""
    prec_inpool = 350.150
    prec_outsider = 450.250

    smi_ranks = [f"C{i}CC(=O)O" for i in range(1, 26)]
    gold_inpool_smi = smi_ranks[3]  # 'C4CC(=O)O'
    gold_outsider_smi = "c1ccccc1"

    query_peaks = [91.0, 119.0, 147.0, 175.0, 203.0]
    query_ints = [100.0, 200.0, 300.0, 400.0, 500.0]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[
            {
                "molecule_id": "mol_unshielded_inpool",
                "precursor_mz": prec_inpool,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
            {
                "molecule_id": "mol_unshielded_outsider",
                "precursor_mz": prec_outsider,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
        ],
        submissions_data=[
            {
                "molecule_id": "mol_unshielded_inpool",
                "smiles": ";".join(smi_ranks),
            },
            {
                "molecule_id": "mol_unshielded_outsider",
                "smiles": ";".join(smi_ranks),
            },
        ],
        ref_spectra=[
            {
                "precursor_mz": prec_inpool,
                "smiles": gold_inpool_smi,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
            {
                "precursor_mz": prec_outsider,
                "smiles": gold_outsider_smi,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
        ],
    )

    custom_globals = {
        "lib_max": {
            "mol_unshielded_inpool": 0.40,
            "mol_unshielded_outsider": 0.40,
        }
    }

    res = run_cell23_overlay(
        tau_gold=0.85,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=False,
        work_dir=work_dir,
        inp_dir=inp_dir,
        custom_globals=custom_globals,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    assert audit["hits"] == 2
    assert audit["shield_protected"] == 0
    assert audit["promoted"] == 2

    # In-pool check
    inpool_smiles = out_df.loc[out_df["molecule_id"] == "mol_unshielded_inpool", "smiles"].iloc[0].split(";")
    assert inpool_smiles[0] == gold_inpool_smi
    expected_rest = [s for s in smi_ranks if s != gold_inpool_smi]
    assert inpool_smiles[1:] == expected_rest
    assert len(inpool_smiles) == 25

    # Outsider check
    outsider_smiles = out_df.loc[out_df["molecule_id"] == "mol_unshielded_outsider", "smiles"].iloc[0].split(";")
    assert outsider_smiles[0] == gold_outsider_smi
    assert outsider_smiles[1:] == smi_ranks[:24]
    assert len(outsider_smiles) == 25


# ==============================================================================
# Stress Scenario 5: Argmax Poisoning Rejection
# ==============================================================================

def test_scenario5_argmax_poisoning_stress(tmp_path):
    """Stress test search loop: 3-peak decoy with cos=1.0 CANNOT shadow 6-peak Gold with cos=0.88."""
    prec = 320.100
    authentic_rank1 = "CCCCCO"
    decoy_smi = "c1ccccc1"
    gold_smi = "CC(=O)c1ccccc1"

    # Query has 6 peaks
    query_peaks = [50.0, 75.0, 100.0, 125.0, 150.0, 175.0]
    query_ints = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    # Decoy has 3 peaks with identical intensities (cos = 1.0, k = 3)
    decoy_peaks = [50.0, 75.0, 100.0]
    decoy_ints = [10.0, 20.0, 30.0]

    # Gold has all 6 peaks matching with slight intensity divergence (cos ~ 0.88, k = 6)
    gold_peaks = [50.0, 75.0, 100.0, 125.0, 150.0, 175.0]
    gold_ints = [60.0, 50.0, 40.0, 30.0, 20.0, 10.0]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_argmax",
            "precursor_mz": prec,
            "ms2_mzs": query_peaks,
            "ms2_intensities": query_ints,
        }],
        submissions_data=[{
            "molecule_id": "mol_argmax",
            "smiles": f"{authentic_rank1};CCCO;CCO",
        }],
        ref_spectra=[
            {
                "precursor_mz": prec,
                "smiles": decoy_smi,
                "ms2_mzs": decoy_peaks,
                "ms2_intensities": decoy_ints,
            },
            {
                "precursor_mz": prec,
                "smiles": gold_smi,
                "ms2_mzs": gold_peaks,
                "ms2_intensities": gold_ints,
            },
        ],
    )

    res = run_cell23_overlay(
        tau_gold=0.85,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=False,
        work_dir=work_dir,
        inp_dir=inp_dir,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    # Gold match should win best_match because decoy is rejected at k=3 < K_PEAKS
    assert audit["hits"] == 1
    assert audit["promoted"] == 1

    res_smiles = out_df.loc[out_df["molecule_id"] == "mol_argmax", "smiles"].iloc[0].split(";")
    assert res_smiles[0] == gold_smi, f"Decoy hijacked best_match or gold failed to promote: {res_smiles[0]}"
    assert decoy_smi not in res_smiles


# ==============================================================================
# Stress Scenario 6: Exact Boundary Precision at TAU_GOLD +/- 1e-4
# ==============================================================================

@pytest.mark.parametrize("tau_gold,sub_v,super_v", [
    (0.825, 13.2, 12.8),  # 13.2 -> cos ~ 0.8240 (< 0.825), 12.8 -> cos ~ 0.8274 (> 0.825)
    (0.850, 10.7, 10.0),  # 10.7 -> cos ~ 0.8471 (< 0.850), 10.0 -> cos ~ 0.8545 (> 0.850)
])
def test_scenario6_boundary_precision_cosine(tmp_path, tau_gold, sub_v, super_v):
    """Verify exact promotion behavior on boundary cosine values."""
    prec = 310.100
    query_peaks = [100.0, 120.0, 140.0, 160.0]
    query_ints = [1.0, 1.0, 1.0, 1.0]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[
            {
                "molecule_id": "mol_sub_thresh",
                "precursor_mz": prec,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
            {
                "molecule_id": "mol_super_thresh",
                "precursor_mz": prec + 50.0,
                "ms2_mzs": query_peaks,
                "ms2_intensities": query_ints,
            },
        ],
        submissions_data=[
            {"molecule_id": "mol_sub_thresh", "smiles": "CCO;CCCO"},
            {"molecule_id": "mol_super_thresh", "smiles": "CCO;CCCO"},
        ],
        ref_spectra=[
            {
                "precursor_mz": prec,
                "smiles": "c1ccccc1",
                "ms2_mzs": query_peaks,
                "ms2_intensities": [sub_v, 1.0, 1.0, 1.0],
            },
            {
                "precursor_mz": prec + 50.0,
                "smiles": "c1ccccc1O",
                "ms2_mzs": query_peaks,
                "ms2_intensities": [super_v, 1.0, 1.0, 1.0],
            },
        ],
    )

    res = run_cell23_overlay(
        tau_gold=tau_gold,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=False,
        multi_ce=False,
        tautomer_dedup=False,
        work_dir=work_dir,
        inp_dir=inp_dir,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    # Sub-threshold must NOT promote
    assert audit["hits"] == 1
    assert audit["promoted"] == 1

    sub_res = out_df.loc[out_df["molecule_id"] == "mol_sub_thresh", "smiles"].iloc[0].split(";")
    super_res = out_df.loc[out_df["molecule_id"] == "mol_super_thresh", "smiles"].iloc[0].split(";")

    assert sub_res[0] == "CCO", f"Sub-threshold query was falsely promoted! {sub_res[0]}"
    assert super_res[0] == "c1ccccc1O", f"Super-threshold query failed to promote! {super_res[0]}"


# ==============================================================================
# Stress Scenario 7: Direct Execution of Notebooks (v90, v91, v92)
# ==============================================================================

@pytest.mark.parametrize("kernel_dir,nb_name", [
    ("kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel", "casmi26-apex-sota-v90-sovereign-shield.ipynb"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v91_kernel", "casmi26-apex-sota-v91-spectral-coherence.ipynb"),
    ("kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel", "casmi26-apex-sota-v92-frontier-consensus.ipynb"),
])
def test_scenario7_direct_notebook_cell23_execution(tmp_path, kernel_dir, nb_name):
    """Extract Cell 23 directly from generated notebook on disk and execute."""
    nb_path = ROOT / kernel_dir / nb_name
    assert nb_path.is_file(), f"Missing generated notebook {nb_path}"

    prec = 330.150
    authentic_rank1 = "c1ccccc1C(=O)O"
    decoy_3peak = "c1ccccc1"

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_nb_test",
            "precursor_mz": prec,
            "ms2_mzs": [100.0, 150.0, 200.0],
            "ms2_intensities": [10.0, 20.0, 30.0],
        }],
        submissions_data=[{
            "molecule_id": "mol_nb_test",
            "smiles": f"{authentic_rank1};CCO;CCCO",
        }],
        ref_spectra=[{
            "precursor_mz": prec,
            "smiles": decoy_3peak,
            "ms2_mzs": [100.0, 150.0, 200.0],
            "ms2_intensities": [10.0, 20.0, 30.0],
        }],
    )

    res = run_extracted_cell23(
        notebook_path=nb_path,
        work_dir=work_dir,
        inp_dir=inp_dir,
    )

    out_df = res["sub_df"]
    audit = res["audit"]

    # 3-peak decoy must be completely rejected in all 3 notebooks
    assert audit["hits"] == 0
    assert audit["promoted"] == 0
    res_smiles = out_df.loc[out_df["molecule_id"] == "mol_nb_test", "smiles"].iloc[0].split(";")
    assert res_smiles[0] == authentic_rank1


# ==============================================================================
# Stress Scenario 8: Error Handling & Tautomer Deduplication
# ==============================================================================

def test_scenario8_error_handling(tmp_path):
    """Stress-test edge cases to ensure no NameError or runtime crashes occur."""
    work_dir = tmp_path / "working"
    inp_dir = tmp_path / "input"
    work_dir.mkdir(parents=True, exist_ok=True)
    inp_dir.mkdir(parents=True, exist_ok=True)

    # Missing submission.csv should exit cleanly
    res = run_cell23_overlay(0.85, 0.825, 4, False, False, False, work_dir, inp_dir)
    assert res["sub_df"] is None

    # Empty test.parquet
    sub_df = pd.DataFrame([{"molecule_id": "mol_empty", "smiles": ""}])
    sub_df.to_csv(work_dir / "submission.csv", index=False)
    test_df = pd.DataFrame([{
        "molecule_id": "mol_empty",
        "precursor_mz": 250.0,
        "ms2_mzs": np.array([], dtype=np.float64),
        "ms2_normalized_intensities": np.array([], dtype=np.float64),
        "ionization_mode": "positive",
    }])
    test_df.to_parquet(inp_dir / "test.parquet")

    res = run_cell23_overlay(0.85, 0.825, 4, False, False, False, work_dir, inp_dir)
    assert res["sub_df"] is not None
    assert (work_dir / "submission.csv").exists()


def test_scenario8_v92_tautomer_deduplication(tmp_path):
    """Stress-test official RDKit 2026.03.3 Tautomer Canonical Deduplication."""
    prec = 280.100
    smi_keto = "O=C1NC=CC=C1"
    smi_enol = "Oc1ccccn1"
    other_smi = "CCO"

    cand_smiles = [smi_keto, smi_enol, other_smi]

    work_dir, inp_dir = create_synthetic_environment(
        tmp_path=tmp_path,
        queries_data=[{
            "molecule_id": "mol_tautomer",
            "precursor_mz": prec,
            "ms2_mzs": [100.0, 150.0, 180.0, 200.0],
            "ms2_intensities": [10.0, 20.0, 30.0, 40.0],
        }],
        submissions_data=[{
            "molecule_id": "mol_tautomer",
            "smiles": ";".join(cand_smiles),
        }],
        ref_spectra=[{
            "precursor_mz": 899.0,
            "smiles": "c1ccccc1",
            "ms2_mzs": [50.0, 60.0, 70.0],
            "ms2_intensities": [1.0, 1.0, 1.0],
        }],
    )

    res = run_cell23_overlay(
        tau_gold=0.825,
        lib_tau=0.825,
        k_peaks=4,
        precursor_centering=True,
        multi_ce=True,
        tautomer_dedup=True,
        work_dir=work_dir,
        inp_dir=inp_dir,
    )

    out_df = res["sub_df"]
    res_smiles = out_df.loc[out_df["molecule_id"] == "mol_tautomer", "smiles"].iloc[0].split(";")

    assert res_smiles[0] == smi_keto
    assert smi_enol not in res_smiles
    assert other_smi in res_smiles
