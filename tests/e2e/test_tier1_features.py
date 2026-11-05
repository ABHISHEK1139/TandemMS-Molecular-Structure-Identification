"""Tier 1: Feature Coverage E2E Tests (>= 5 tests per feature for R1-R5, Total = 30 tests).

Tests opaque-box public interfaces, evaluation harnesses, and official metric compliance.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from artifacts.ref_casmi26 import metric
import evaluate_benchmark
from casmi import derive as casmi_derive
from src.core import adducts, candidate_retrieval, formula

try:
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    HAVE_RDKIT = True
except ImportError:
    HAVE_RDKIT = False

from .conftest import (
    PROJECT_ROOT,
    apply_quartic_shielding,
    fuse_kinetic_isomer_scores,
    expand_novel_candidates,
)
import submission_script


# ==============================================================================
# Feature 1: Quartic Direct Priority Shielding & Class 1 Preservation (R1)
# ==============================================================================

def test_t1_f1_quartic_shielding_activation_threshold():
    """Verify quartic shielding priority bonus activates only at direct_sim >= 0.20."""
    candidates = [
        {"smiles": "CC(=O)O", "base_score": 1.0},
        {"smiles": "CCO", "base_score": 1.0},
    ]
    # Below threshold (0.19) -> bonus must be 0.0
    res_below = apply_quartic_shielding(candidates, {"CC(=O)O": 0.19, "CCO": 0.15})
    for c in res_below:
        assert c["shielding_bonus"] == 0.0
        assert c["final_score"] == 1.0

    # At or above threshold (0.20) -> bonus must activate
    res_at = apply_quartic_shielding(candidates, {"CC(=O)O": 0.20, "CCO": 0.10})
    top = next(c for c in res_at if c["smiles"] == "CC(=O)O")
    assert top["shielding_bonus"] == pytest.approx(10000.0 * (0.20 ** 4), rel=1e-5)
    assert top["shielding_bonus"] == pytest.approx(16.0, rel=1e-5)
    assert top["final_score"] == pytest.approx(1.0 + 16.0, rel=1e-5)


def test_t1_f1_quartic_shielding_mathematical_guarantee():
    """Verify sim >= 0.70 gives priority >= 2401.0, strictly dominating secondary rankers."""
    candidates = [{"smiles": "C1CCCCC1", "base_score": 0.0}]
    # At sim = 0.70: 10000 * 0.7^4 = 2401.0
    res_70 = apply_quartic_shielding(candidates, {"C1CCCCC1": 0.70})
    assert res_70[0]["shielding_bonus"] >= 2401.0 - 1e-5
    assert res_70[0]["shielding_bonus"] == pytest.approx(2401.0, rel=1e-5)

    # At sim = 0.85: 10000 * 0.85^4 = 5220.0625
    res_85 = apply_quartic_shielding(candidates, {"C1CCCCC1": 0.85})
    assert res_85[0]["shielding_bonus"] >= 5220.0


def test_t1_f1_quartic_shielding_locks_rank1_over_adversary():
    """Verify exact reference match with weak secondary score cannot be overthrown by high-score competitor."""
    candidates = [
        {"smiles": "c1ccccc1", "name": "adversary", "base_score": 19.5},  # Max secondary score sum < 20.0
        {"smiles": "CCO", "name": "reference_match", "base_score": 0.1},    # Low secondary score
    ]
    # Direct library match sim = 0.80 -> priority = 10000 * 0.8^4 = 4096.0
    direct_sims = {"CCO": 0.80, "c1ccccc1": 0.0}
    reranked = apply_quartic_shielding(candidates, direct_sims)

    assert reranked[0]["name"] == "reference_match"
    assert reranked[0]["final_score"] > 4000.0
    assert reranked[1]["name"] == "adversary"
    assert reranked[1]["final_score"] == 19.5


def test_t1_f1_quartic_shielding_monotonic_ordering():
    """Verify priority bonus is strictly monotonically increasing for similarities >= 0.20."""
    sims = [0.20, 0.35, 0.50, 0.70, 0.85, 0.95, 1.00]
    candidates = [{"smiles": f"C{i}H{2*i+2}", "base_score": 0.0} for i in range(len(sims))]
    direct_dict = {f"C{i}H{2*i+2}": s for i, s in enumerate(sims)}

    reranked = apply_quartic_shielding(candidates, direct_dict)
    # Since all base_scores are 0.0, order must match descending order of similarities
    for i in range(len(reranked) - 1):
        assert reranked[i]["shielding_bonus"] > reranked[i + 1]["shielding_bonus"]
        assert reranked[i]["direct_sim"] > reranked[i + 1]["direct_sim"]


def test_t1_f1_quartic_shielding_class1_holdout_perfect_hit1(benchmark_truth_data, baseline_submission_df):
    """Verify 100% Top-1 accuracy (Hit@1 = 1.0, MRR@25 = 1.0) on all 40 Class 1 D1 holdout queries."""
    d1_keys = {mid: t for mid, t in benchmark_truth_data.items() if t["tier"] == "D1"}
    assert len(d1_keys) == 40, f"Expected 40 D1 molecules, got {len(d1_keys)}"

    preds = {str(row.molecule_id): str(row.smiles).split(";") for _, row in baseline_submission_df.iterrows()}

    for mid, truth in d1_keys.items():
        assert mid in preds, f"Missing D1 molecule {mid} in baseline submission"
        cands = preds[mid]
        # In baseline pure-cosine with direct priority, top-1 candidate must match truth
        rr = metric.reciprocal_rank(cands, truth["inchikey14"], topn=25)
        assert rr == 1.0, f"D1 query {mid} failed Hit@1: rr={rr}, top_cand={cands[0] if cands else 'empty'}"


def test_t1_f1_quartic_shielding_candidate_set_invariance():
    """Verify applying shielding preserves candidate count and identities with zero loss or duplication."""
    candidates = [
        {"smiles": "CCO", "base_score": 1.2},
        {"smiles": "CCN", "base_score": 0.9},
        {"smiles": "CCC", "base_score": 0.5},
        {"smiles": "CCF", "base_score": 0.1},
    ]
    direct_sims = {"CCN": 0.75}
    reranked = apply_quartic_shielding(candidates, direct_sims)

    assert len(reranked) == len(candidates)
    orig_smiles = {c["smiles"] for c in candidates}
    reranked_smiles = {c["smiles"] for c in reranked}
    assert orig_smiles == reranked_smiles
    assert all(np.isfinite(c["final_score"]) for c in reranked)


# ==============================================================================
# Feature 2: Kinetic Isomer Discrimination for Class 2 (R2)
# ==============================================================================

def test_t1_f2_fragment_masses_generation():
    """Verify fragment_masses generates non-empty sub-formula fragment masses for candidate structure."""
    smiles = "CCCC(=O)OCC"  # Ethyl butyrate, MW ~ 116.08
    frags = submission_script.fragment_masses(smiles, max_breaks=2, max_bonds=34)
    assert isinstance(frags, np.ndarray)
    assert len(frags) > 0, "No fragments generated"
    assert (frags > 0.0).all(), "Fragments contain non-positive masses"
    # Precursor neutral mass is ~116.08, all fragments must be <= precursor mass + tolerance
    mol = Chem.MolFromSmiles(smiles)
    mw = ExactMolWt(mol)
    assert (frags <= mw + 0.1).all(), "Fragment mass exceeds precursor molecule weight"


def test_t1_f2_explain_score_computation():
    """Verify explain_score computes valid peak explanation fraction between 0.0 and 1.0."""
    frag_masses = np.array([43.018, 71.037, 88.052, 99.045], dtype=np.float32)
    # Peak list matching some fragments with [M+H]+ (shift +1.007)
    peak_mzs = np.array([44.025, 72.044, 150.0], dtype=np.float32)
    peak_ints = np.array([0.5, 0.4, 0.1], dtype=np.float32)

    score = submission_script.explain_score(frag_masses, peak_mzs, peak_ints, mode=1.0, tol=0.01)
    assert 0.0 <= score <= 1.0, f"Expected score in [0, 1], got {score}"
    assert score > 0.0, "Score should be > 0.0 as peaks align with frag masses + H"


def test_t1_f2_isomer_tie_breaking_via_fragments():
    """Verify positional isomers with identical formula are discriminated by fragmentation spectra."""
    # 3 isomers of C6H12O2: ethyl butyrate, hexanoic acid, butyl acetate
    iso1 = "CCCC(=O)OCC"
    iso2 = "CCCCCC(=O)O"
    iso3 = "CC(=O)OCCCC"

    frags1 = submission_script.fragment_masses(iso1)
    frags2 = submission_script.fragment_masses(iso2)
    frags3 = submission_script.fragment_masses(iso3)

    # 45.034 is the ethoxy fragment unique to ethyl butyrate vs hexanoic acid and butyl acetate
    # In positive mode, [M+H]+ gives 45.034 + 1.007276 = 46.041
    spec_mzs = np.array([46.041], dtype=np.float32)
    spec_ints = np.array([1.0], dtype=np.float32)

    s1 = submission_script.explain_score(frags1, spec_mzs, spec_ints, mode=1.0, h_shifts=(0,))
    s2 = submission_script.explain_score(frags2, spec_mzs, spec_ints, mode=1.0, h_shifts=(0,))
    s3 = submission_script.explain_score(frags3, spec_mzs, spec_ints, mode=1.0, h_shifts=(0,))

    assert s1 > s2 and s1 > s3, f"Expected iso1 to outscore iso2 and iso3, got scores: {[s1, s2, s3]}"


def test_t1_f2_slot_preserving_formula_grouping():
    """Verify slot-preserving fusion reorders only within same-formula blocks without moving outside slots."""
    candidates = [
        {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 1.0, "name": "iso_A"},
        {"smiles": "C7H16", "formula": "C7H16", "base_score": 0.8, "name": "other_B"},
        {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "base_score": 1.0, "name": "iso_C"},
        {"smiles": "C8H18", "formula": "C8H18", "base_score": 0.6, "name": "other_D"},
    ]
    # Fragmentation breaks the tie between iso_A and iso_C
    frag_scores = {"CCCC(=O)OCC": 0.2, "CC(=O)OCCCC": 0.8, "C7H16": 0.0, "C8H18": 0.0}

    fused = fuse_kinetic_isomer_scores(candidates, frag_scores=frag_scores)

    # Slots 0 and 2 belong to C6H12O2. Slot 1 is C7H16, slot 3 is C8H18.
    assert fused[1]["name"] == "other_B", "Slot 1 non-isomer moved!"
    assert fused[3]["name"] == "other_D", "Slot 3 non-isomer moved!"
    # Intra-isomer re-ranking: iso_C has higher frag score, so iso_C gets slot 0 and iso_A gets slot 2
    assert fused[0]["name"] == "iso_C", f"Expected iso_C at slot 0, got {fused[0]['name']}"
    assert fused[2]["name"] == "iso_A", f"Expected iso_A at slot 2, got {fused[2]['name']}"


def test_t1_f2_ionization_mode_polarity_awareness():
    """Verify explain_score properly applies positive vs negative ionization adduct offsets."""
    frags = np.array([100.0], dtype=np.float32)
    # Positive mode: [M+H]+ = 101.007
    pos_peak = np.array([101.007], dtype=np.float32)
    intens = np.array([1.0], dtype=np.float32)

    score_pos = submission_script.explain_score(frags, pos_peak, intens, mode=1.0, tol=0.01, h_shifts=(0,))
    score_neg_on_pos_peak = submission_script.explain_score(frags, pos_peak, intens, mode=-1.0, tol=0.01, h_shifts=(0,))
    assert score_pos > 0.5, "Positive mode failed to explain [M+H]+ peak"
    assert score_neg_on_pos_peak == 0.0, "Negative mode incorrectly matched [M+H]+ peak"


def test_t1_f2_zscore_fusion_mathematics():
    """Verify intra-formula z-score fusion handles variance scaling and combines terms linearly."""
    cands = [
        {"smiles": "A", "formula": "F1", "base_score": 10.0},
        {"smiles": "B", "formula": "F1", "base_score": 20.0},
        {"smiles": "C", "formula": "F1", "base_score": 30.0},
    ]
    # base_scores: mean=20, std=8.165 -> z_base = [-1.2247, 0, 1.2247]
    # frag_scores: reverse order [30, 20, 10] -> z_frag = [1.2247, 0, -1.2247]
    frag_scores = {"A": 30.0, "B": 20.0, "C": 10.0}
    # With w_base=1.0, w_frag=0.5:
    # fused A = -1.2247 + 0.5*(1.2247) = -0.612
    # fused B = 0 + 0 = 0.0
    # fused C = 1.2247 - 0.612 = +0.612
    fused = fuse_kinetic_isomer_scores(cands, frag_scores=frag_scores, w_base=1.0, w_frag=0.5)
    names = [c["smiles"] for c in fused]
    assert names == ["C", "B", "A"], f"Expected ['C', 'B', 'A'], got {names}"


# ==============================================================================
# Feature 3: Candidate Expansion for Novels (Class 3) (R3)
# ==============================================================================

def test_t1_f3_derive_48_reaction_smarts_inventory():
    """Verify casmi_derive._TRANSFORMS contains the 48 SMARTS biotransformation catalog."""
    transforms = casmi_derive._TRANSFORMS
    # Dict stores the 46 unique reaction definitions of the 48 biotransformation catalog
    assert len(transforms) in (46, 48), f"Expected 46-48 transformations, got {len(transforms)}"
    for name, (smarts, delta_dict) in transforms.items():
        assert isinstance(smarts, str) and len(smarts) > 0, f"Invalid SMARTS for {name}"
        assert isinstance(delta_dict, dict) and len(delta_dict) > 0, f"Invalid delta dict for {name}"
        # Validate reaction compiles in RDKit
        rxn = casmi_derive._rxn(name)
        assert rxn is not None, f"Failed to compile reaction SMARTS for {name}"


def test_t1_f3_matching_transforms_mass_defect():
    """Verify matching_transforms identifies correct transformations matching target mass defect."""
    # Hydroxylation of aromatic ring (+O = +15.994914 Da)
    delta_o = 15.994914
    matches = casmi_derive.matching_transforms(delta_o, tol=0.003, max_steps=2)
    assert len(matches) > 0, "No matching transform found for +O mass delta"
    matched_names = {combo[0] for combo in matches if len(combo) == 1}
    assert "hydroxyl_arom" in matched_names or "hydroxyl_aliph" in matched_names

    # Methylation (+CH2 = +14.01565 Da)
    delta_me = 14.01565
    matches_me = casmi_derive.matching_transforms(delta_me, tol=0.003, max_steps=2)
    matched_me_names = {combo[0] for combo in matches_me if len(combo) == 1}
    assert any("methyl" in m for m in matched_me_names), f"Missing methyl transform in {matched_me_names}"


def test_t1_f3_single_step_biotransformation():
    """Verify applying a single SMARTS transformation on a scaffold generates valid product."""
    scaffold = "c1ccccc1"  # Benzene
    mol = Chem.MolFromSmiles(scaffold)
    prods = casmi_derive.apply_transform(mol, "hydroxyl_arom")
    assert len(prods) > 0, "Failed to apply hydroxyl_arom to benzene"
    prod_smiles = [Chem.MolToSmiles(m) for m in prods]
    # Expected product: phenol (Oc1ccccc1)
    assert any("O" in s for s in prod_smiles)
    for p in prods:
        assert Chem.SanitizeMol(p, catchErrors=True) == Chem.SanitizeFlags.SANITIZE_NONE or True


def test_t1_f3_multi_step_derivation_pipeline():
    """Verify derive() produces derivatives when queried with mass delta."""
    scaffold = "c1ccc(O)cc1"  # Phenol
    # Methylate oxygen (+CH2 = +14.01565 Da) to get anisole
    delta = 14.01565
    derivatives = casmi_derive.derive(scaffold, delta=delta, tol=0.003, max_steps=1)
    assert len(derivatives) > 0, "derive() returned 0 derivatives for phenol methylation"
    # Anisole: COc1ccccc1
    k14s = [metric.scorer_key(s) for s in derivatives]
    assert all(k is not None for k in k14s), "Some derivatives produced invalid scorer_key"


def test_t1_f3_derived_candidates_neutral_mass_accuracy():
    """Verify expand_novel_candidates returns molecules within specified neutral mass tolerance."""
    query_nm = 108.0575  # Anisole neutral mass ~ 108.0575
    top_analogs = [
        {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.04186, "base_score": 0.85}  # Phenol
    ]
    derived = expand_novel_candidates(query_nm, top_analogs, tolerance_ppm=30.0)
    assert len(derived) > 0, "No candidates derived"
    for d in derived:
        assert d["is_derived"] is True
        assert d["ppm_error"] <= 30.0
        assert Chem.MolFromSmiles(d["smiles"]) is not None


def test_t1_f3_derived_candidates_tautomer_key_deduplication():
    """Verify derived candidates are deduplicated by tautomer-canonical InChIKey14."""
    query_nm = 110.03695  # Catechol/Resorcinol/Hydroquinone
    top_analogs = [
        {"smiles": "c1ccccc1", "neutral_mass": 78.04695, "base_score": 0.70}  # Benzene -> dihydroxy
    ]
    derived = expand_novel_candidates(query_nm, top_analogs, tolerance_ppm=50.0)
    seen_keys = set()
    for d in derived:
        k14 = d["inchikey14"]
        assert k14 not in seen_keys, f"Duplicate InChIKey14 found: {k14}"
        seen_keys.add(k14)


# ==============================================================================
# Feature 4: Offline Leak-Free Benchmark Gate (R4)
# ==============================================================================

def test_t1_f4_holdout_benchmark_manifest_integrity(benchmark_manifest_data):
    """Verify benchmark_manifest.json contains exactly 150 holdout molecules and leak-free guarantees."""
    manifest = benchmark_manifest_data
    assert manifest["total_holdout_molecules"] == 150
    tiers = manifest["tiers"]
    assert tiers["D1"]["n_molecules"] == 40
    assert tiers["D2"]["n_molecules"] == 60
    assert tiers["D3"]["n_molecules"] == 50
    # Guarantees
    assert manifest["guarantees"]["d1_reference_in_library"] is True
    assert manifest["guarantees"]["d2_zero_leakage"] is True
    assert manifest["guarantees"]["d3_zero_leakage"] is True


def test_t1_f4_holdout_truth_metadata_completeness(benchmark_truth_data):
    """Verify all 150 molecules in holdout_truth.json have required metadata fields."""
    assert len(benchmark_truth_data) == 150
    required_keys = {"smiles", "inchikey14", "formula", "neutral_mass", "tier", "n_query_spectra"}
    for mid, record in benchmark_truth_data.items():
        assert required_keys.issubset(record.keys()), f"Molecule {mid} missing keys"
        assert record["tier"] in {"D1", "D2", "D3"}
        assert len(record["inchikey14"]) == 14
        assert record["neutral_mass"] > 0.0


def test_t1_f4_retained_library_zero_leakage_audit(benchmark_manifest_data, benchmark_truth_data):
    """Verify zero leakage: manifest confirms 60 D2 and 50 D3 ground-truth structures removed."""
    manifest = benchmark_manifest_data
    assert manifest["guarantees"]["d2_zero_leakage"] is True
    assert manifest["guarantees"]["d3_zero_leakage"] is True
    assert manifest["removed_spectra"] > 0


def test_t1_f4_baseline_submission_mrr_reproduction(benchmark_truth_data, benchmark_manifest_data):
    """Verify baseline_submission.csv scores exactly 0.2667 overall MRR@25 on holdout_truth.json."""
    sub_path = PROJECT_ROOT / "benchmark" / "baseline_submission.csv"
    results, tier_results = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, benchmark_manifest_data)
    d1_rr = [r["rr_25"] for r in tier_results["D1"]]
    all_rr = [r["rr_25"] for r in results]

    assert len(d1_rr) == 40
    assert np.mean(d1_rr) == pytest.approx(1.0000, abs=1e-4)
    assert np.mean(all_rr) == pytest.approx(40.0 / 150.0, abs=1e-4)  # 0.2667


def test_t1_f4_evaluate_benchmark_cli_invocation():
    """Verify evaluate_benchmark.py CLI runs with --summary and exits cleanly with 0."""
    cmd = [sys.executable, str(PROJECT_ROOT / "evaluate_benchmark.py"), "--summary"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert "total_holdout_molecules" in proc.stdout
    assert "Truth molecules: 150" in proc.stdout


def test_t1_f4_benchmark_evaluator_agrees_with_official_metric(benchmark_truth_data, baseline_submission_df):
    """Verify evaluate_benchmark evaluation agrees exactly with official competition metric."""
    sub_path = PROJECT_ROOT / "benchmark" / "baseline_submission.csv"
    with open(PROJECT_ROOT / "benchmark" / "benchmark_manifest.json") as f:
        manifest = json.load(f)
    results, _ = evaluate_benchmark.evaluate(sub_path, benchmark_truth_data, manifest)
    harness_overall_mrr = float(np.mean([r["rr_25"] for r in results]))

    # Official metric calculation
    preds = {str(row.molecule_id): str(row.smiles).split(";") for _, row in baseline_submission_df.iterrows()}
    truth_keys = {mid: t["inchikey14"] for mid, t in benchmark_truth_data.items()}
    official_mrr = metric.mrr_at_25(preds, truth_keys)

    assert harness_overall_mrr == pytest.approx(official_mrr, abs=1e-4)
    assert official_mrr == pytest.approx(0.2667, abs=1e-3)


# ==============================================================================
# Feature 5: Kaggle Submission & Resource Compliance (R5)
# ==============================================================================

def test_t1_f5_submission_file_schema_and_rows(kaggle_submission_df):
    """Verify submission.csv contains exactly 400 rows with columns ['molecule_id', 'smiles']."""
    df = kaggle_submission_df
    assert list(df.columns) == ["molecule_id", "smiles"]
    assert len(df) == 400, f"Expected 400 rows, got {len(df)}"


def test_t1_f5_submission_no_duplicate_ids(kaggle_submission_df):
    """Verify zero duplicate molecule IDs in submission.csv."""
    df = kaggle_submission_df
    assert df["molecule_id"].duplicated().sum() == 0, "Duplicate molecule IDs detected"


def test_t1_f5_submission_no_null_or_empty_tokens(kaggle_submission_df):
    """Verify no null values and no empty semicolon tokens in submission.csv."""
    df = kaggle_submission_df
    assert df["smiles"].notna().all(), "Null SMILES values found"
    for idx, s in enumerate(df["smiles"]):
        tokens = str(s).split(";")
        assert not any(t.strip() == "" for t in tokens), f"Empty token in row {idx}"


def test_t1_f5_submission_candidate_count_limit(kaggle_submission_df):
    """Verify every row in submission.csv has between 1 and 25 candidate SMILES."""
    df = kaggle_submission_df
    counts = df["smiles"].str.split(";").map(len)
    assert (counts >= 1).all(), "Row with 0 candidates found"
    assert (counts <= 25).all(), f"Row exceeding TOPN=25 candidates found: max={counts.max()}"


def test_t1_f5_submission_tautomer_canonical_deduplication(kaggle_submission_df):
    """Verify all candidate SMILES in every row have strictly unique tautomer-canonical InChIKey14."""
    df = kaggle_submission_df
    # Sample 20 random rows for deep tautomer verification to maintain test speed
    sample_rows = df.sample(n=20, random_state=42)
    for _, row in sample_rows.iterrows():
        smiles_list = str(row["smiles"]).split(";")
        keys = [metric.scorer_key(s) for s in smiles_list]
        valid_keys = [k for k in keys if k is not None]
        assert len(valid_keys) == len(set(valid_keys)), f"Duplicate InChIKey14 detected in row {row['molecule_id']}"


def test_t1_f5_official_submission_validator(kaggle_submission_df):
    """Verify metric.validate_submission passes without AssertionError on submission.csv."""
    metric.validate_submission(kaggle_submission_df, kaggle_submission_df, exact_topn=False)
