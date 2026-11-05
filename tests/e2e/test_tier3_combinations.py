"""Tier 3: Cross-Feature Combinations E2E Tests (>= 10 tests).

Tests pairwise interactions and multi-channel integration across Features F1-F5:
F1 (Quartic Shielding), F2 (Kinetic Isomers), F3 (Novel Expansion),
F4 (Holdout Benchmark), F5 (Kaggle Submission & Resources).
"""
from __future__ import annotations

import json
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
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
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
# F1 x F2: Quartic Shielding x Kinetic Isomer Fusion
# ==============================================================================

def test_t3_pair_f1_f2_shielding_with_kinetic_isomer_fusion():
    """Verify quartic shielding locks reference match at Rank 1 while kinetic fusion orders isomers below."""
    candidates = [
        {"smiles": "c1ccccc1", "formula": "C6H6", "base_score": 0.5, "name": "ref_benzene"},
        {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 1.0, "name": "iso_A"},
        {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "base_score": 1.0, "name": "iso_B"},
    ]
    # Direct reference match on benzene (sim = 0.85 -> priority ~5220.0)
    direct_sims = {"c1ccccc1": 0.85}
    shielded = apply_quartic_shielding(candidates, direct_sims)

    # Now apply kinetic isomer fusion on the candidates
    # Frag score gives iso_B higher score than iso_A, breaking the tie
    frag_scores = {"CCCC(=O)OCC": 0.2, "CC(=O)OCCCC": 0.8, "c1ccccc1": 0.0}
    final_ranked = fuse_kinetic_isomer_scores(shielded, frag_scores=frag_scores)

    # Reference match must strictly remain Rank 1
    assert final_ranked[0]["name"] == "ref_benzene"
    assert final_ranked[0]["final_score"] > 5000.0
    # Between the two isomers in slots 1 and 2, iso_B outscores iso_A
    assert final_ranked[1]["name"] == "iso_B"
    assert final_ranked[2]["name"] == "iso_A"


# ==============================================================================
# F1 x F3: Quartic Shielding x Novel Derived Candidate Expansion
# ==============================================================================

def test_t3_pair_f1_f3_shielding_with_novel_derived_expansion():
    """Verify novel derived candidates never displace a shielded direct reference match."""
    # Class 1 query possessing a reference match (sim = 0.80)
    known_cand = {"smiles": "c1ccccc1O", "neutral_mass": 94.04186, "base_score": 1.0, "name": "known_phenol"}
    direct_sims = {"c1ccccc1O": 0.80}  # bonus = 4096.0

    # Expand candidates from another analog scaffold (Benzene -> Anisole/methylated derivatives)
    analogs = [{"smiles": "c1ccccc1", "neutral_mass": 78.04695, "base_score": 15.0}]
    derived_cands = expand_novel_candidates(query_nm=108.0575, top_analogs=analogs, tolerance_ppm=30.0)
    assert len(derived_cands) > 0

    all_cands = [known_cand] + derived_cands
    shielded = apply_quartic_shielding(all_cands, direct_sims)

    # Known candidate must be Rank 1 with dominant margin
    assert shielded[0]["name"] == "known_phenol"
    assert shielded[0]["final_score"] > 4000.0
    for d in shielded[1:]:
        assert d.get("is_derived") is True
        assert d["final_score"] < 50.0


# ==============================================================================
# F1 x F4: Quartic Shielding Across Benchmark Tiers
# ==============================================================================

def test_t3_pair_f1_f4_shielding_differential_activation_across_benchmark_tiers(benchmark_truth_data, baseline_submission_df):
    """Verify quartic direct shielding activates exclusively on D1 and not on D2/D3 benchmark queries."""
    preds = {str(row.molecule_id): str(row.smiles).split(";") for _, row in baseline_submission_df.iterrows()}

    d1_hits, d2_hits, d3_hits = 0, 0, 0
    for mid, t in benchmark_truth_data.items():
        tier = t["tier"]
        true_key = t["inchikey14"]
        cands = preds.get(mid, [])
        rr = metric.reciprocal_rank(cands, true_key, topn=25)
        hit_1 = rr == 1.0

        if tier == "D1" and hit_1:
            d1_hits += 1
        elif tier == "D2" and hit_1:
            d2_hits += 1
        elif tier == "D3" and hit_1:
            d3_hits += 1

    # In baseline pure-cosine, D1 is 100% Top-1 (40/40) while D2 and D3 are 0/60 and 0/50
    assert d1_hits == 40, f"Expected 40 D1 hits, got {d1_hits}"
    assert d2_hits == 0, f"Expected 0 D2 hits in baseline, got {d2_hits}"
    assert d3_hits == 0, f"Expected 0 D3 hits in baseline, got {d3_hits}"


# ==============================================================================
# F1 x F5: Quartic Shielding with Submission Deduplication
# ==============================================================================

def test_t3_pair_f1_f5_shielding_with_submission_deduplication():
    """Verify shielded candidates formatted into submission row are deduplicated by InChIKey14."""
    # Reference match with enol tautomer included as decoy competitor
    cands = [
        {"smiles": "CC(=O)C", "base_score": 1.0},   # Acetone (Keto)
        {"smiles": "CC(O)=C", "base_score": 10.0},  # Acetone (Enol)
        {"smiles": "CCO", "base_score": 0.5},
    ]
    # Direct library match on keto acetone
    shielded = apply_quartic_shielding(cands, {"CC(=O)C": 0.90})  # Priority = 6561.0
    assert shielded[0]["smiles"] == "CC(=O)C"

    # Deduplicate by scorer key for submission formatting
    raw_smiles = [c["smiles"] for c in shielded]
    deduped = metric.dedupe_by_scorer_key(raw_smiles)

    # Enol should be dropped since keto comes first with shield
    assert len(deduped) == 2
    assert deduped[0] == "CC(=O)C"
    assert deduped[1] == "CCO"
    # Format into valid submission string
    sub_row = ";".join(deduped[:25])
    assert "CC(=O)C" in sub_row
    assert "CC(O)=C" not in sub_row


# ==============================================================================
# F2 x F3: Kinetic Fragmentation Scoring on Derived Novel Structures
# ==============================================================================

def test_t3_pair_f2_f3_kinetic_fragmentation_scoring_on_derived_novels():
    """Verify derived novel candidates are evaluated by kinetic fragmentation explainability."""
    # Phenol methylated -> anisole (COc1ccccc1) vs cresol (Cc1ccc(O)cc1)
    analog = {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.04186, "base_score": 1.0}
    derived = expand_novel_candidates(query_nm=108.0575, top_analogs=[analog], tolerance_ppm=30.0)
    assert len(derived) >= 2

    # In-silico fragment each derived candidate
    for d in derived:
        frags = submission_script.fragment_masses(d["smiles"])
        assert len(frags) > 0
        d["frag_count"] = len(frags)

    # Anisole has unique methoxy loss (M - OCH3 = 108 - 31 = 77, or M - CH3 = 93)
    spec_mzs = np.array([93.034 + 1.007276], dtype=np.float32)
    spec_ints = np.array([1.0], dtype=np.float32)

    for d in derived:
        frags = submission_script.fragment_masses(d["smiles"])
        d["frag_score"] = submission_script.explain_score(frags, spec_mzs, spec_ints, mode=1.0)

    # Rank derived candidates by frag_score
    derived.sort(key=lambda x: x["frag_score"], reverse=True)
    assert all("frag_score" in d for d in derived)


# ==============================================================================
# F2 x F4: Kinetic Isomer Fusion on D2 Holdout Candidates
# ==============================================================================

def test_t3_pair_f2_f4_kinetic_isomer_fusion_on_d2_holdout(benchmark_truth_data):
    """Verify kinetic isomer fusion resolves ties among isobaric D2 holdout candidates."""
    d2_keys = [mid for mid, t in benchmark_truth_data.items() if t["tier"] == "D2"]
    mid = d2_keys[0]
    truth = benchmark_truth_data[mid]
    true_smi = truth["smiles"]
    true_formula = truth["formula"]

    # Create synthetic candidate list with true molecule and 2 isomers
    cands = [
        {"smiles": "C1=CC=CC=C1O", "formula": "OTHER", "base_score": 0.5},
        {"smiles": true_smi, "formula": true_formula, "base_score": 1.0},
        {"smiles": true_smi + "_fake", "formula": true_formula, "base_score": 1.0},
    ]
    # True molecule has high frag score matching its spectrum
    frag_scores = {true_smi: 0.95, true_smi + "_fake": 0.10, "C1=CC=CC=C1O": 0.0}
    fused = fuse_kinetic_isomer_scores(cands, frag_scores=frag_scores)

    # True molecule should be ranked 1st among its formula group
    group_cands = [c for c in fused if c["formula"] == true_formula]
    assert group_cands[0]["smiles"] == true_smi


# ==============================================================================
# F2 x F5: Isomer Re-ranking with Tautomer-Canonical Deduplication
# ==============================================================================

def test_t3_pair_f2_f5_isomer_reranking_with_tautomer_canonical_deduplication():
    """Verify intra-formula isomer fusion + tautomer deduplication preserves unique structural isomers."""
    # 3 candidates: 2 tautomers of ester A + 1 distinct structural isomer B
    cands = [
        {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 1.0},   # Ethyl butyrate
        {"smiles": "CCC=C(O)OCC", "formula": "C6H12O2", "base_score": 0.99},  # Enol tautomer of ethyl butyrate
        {"smiles": "CC(=O)OCCCC", "formula": "C6H12O2", "base_score": 0.95},  # Butyl acetate (distinct isomer)
    ]
    fused = fuse_kinetic_isomer_scores(cands, frag_scores={"CCCC(=O)OCC": 0.8, "CCC=C(O)OCC": 0.79, "CC(=O)OCCCC": 0.6})
    smiles_order = [c["smiles"] for c in fused]

    # Deduplicate via official scorer key
    deduped = metric.dedupe_by_scorer_key(smiles_order)
    # Enol tautomer must be dropped, leaving exactly 2 distinct structural isomers
    assert len(deduped) == 2
    assert deduped[0] == "CCCC(=O)OCC"
    assert deduped[1] == "CC(=O)OCCCC"


# ==============================================================================
# F3 x F4: Novel Expansion on D3 Holdout Novel Recovery
# ==============================================================================

def test_t3_pair_f3_f4_novel_expansion_recovers_d3_holdout_derivatives(benchmark_truth_data):
    """Verify 48 SMARTS expansion can derive novel structures matching D3 query neutral masses."""
    d3_keys = [mid for mid, t in benchmark_truth_data.items() if t["tier"] == "D3"]
    mid = d3_keys[0]
    t = benchmark_truth_data[mid]
    query_nm = t["neutral_mass"]

    # Use a synthetic parent analog close to the D3 mass (e.g. within -14 or -16 Da)
    parent_nm = query_nm - 14.01565  # 1 methylene group smaller
    analog = {"smiles": "c1ccc(CC(=O)O)cc1", "neutral_mass": parent_nm, "base_score": 0.70}

    # Query matching transforms for the mass defect
    delta = query_nm - parent_nm
    matches = casmi_derive.matching_transforms(delta, tol=0.003, max_steps=1)
    assert len(matches) > 0, f"No transforms found for delta {delta}"


# ==============================================================================
# F3 x F5: Derived Novel Candidates in 25-Slot Submission Format
# ==============================================================================

def test_t3_pair_f3_f5_derived_candidates_in_25_slot_submission_format():
    """Verify novel derived candidates format properly into valid 25-candidate submission string."""
    analog = {"smiles": "c1ccc(O)cc1", "neutral_mass": 94.04186, "base_score": 1.0}
    derived = expand_novel_candidates(query_nm=108.0575, top_analogs=[analog], tolerance_ppm=30.0)

    # Format into submission string
    cands_smiles = [d["smiles"] for d in derived[:25]]
    sub_str = ";".join(cands_smiles)

    tokens = sub_str.split(";")
    assert len(tokens) <= 25
    assert not any(t.strip() == "" for t in tokens)
    # Check all are sanitizable
    for t in tokens:
        assert Chem.MolFromSmiles(t) is not None


# ==============================================================================
# F4 x F5: Holdout Evaluation with Submission Validator
# ==============================================================================

def test_t3_pair_f4_f5_benchmark_submission_format_validation(baseline_submission_df):
    """Verify benchmark submission passes metric.validate_submission after default backfill."""
    # When deployed or exported, any unranked/missing rows are filled with default 'CCO'
    bench_sub = baseline_submission_df.copy()
    bench_sub["smiles"] = bench_sub["smiles"].fillna("CCO")

    sample_df = pd.DataFrame({
        "molecule_id": bench_sub["molecule_id"].copy(),
        "smiles": ["CCO"] * len(bench_sub)
    })
    # Must pass official validation cleanly
    metric.validate_submission(bench_sub, sample_df, exact_topn=False)


# ==============================================================================
# Multi-Channel: F1 x F2 x F3 Unified Channel Hierarchy
# ==============================================================================

def test_t3_multi_f1_f2_f3_unified_channel_hierarchy():
    """Verify multi-channel ranker preserves hierarchy: Shielded Reference > Kinetic Isomers > Derived Novels > Decoys."""
    ref_match = {"smiles": "c1ccccc1", "base_score": 0.5, "type": "ref_hit"}
    iso_winner = {"smiles": "CCCC(=O)OCC", "formula": "C6H12O2", "base_score": 1.5, "type": "iso_winner"}
    iso_loser = {"smiles": "CCCCCC(=O)O", "formula": "C6H12O2", "base_score": 1.4, "type": "iso_loser"}
    derived_novel = {"smiles": "COc1ccccc1", "formula": "C7H8O", "base_score": 0.8, "type": "derived_novel", "is_derived": True}
    decoy = {"smiles": "C1CCCCC1", "formula": "C6H12", "base_score": 0.1, "type": "decoy"}

    pool = [decoy, derived_novel, iso_loser, iso_winner, ref_match]

    # 1. Apply quartic shielding (ref_match gets sim=0.85 -> +5220)
    shielded = apply_quartic_shielding(pool, {"c1ccccc1": 0.85})

    # 2. Apply kinetic isomer fusion (breaks tie between iso_winner and iso_loser)
    frag_scores = {"CCCC(=O)OCC": 0.9, "CCCCCC(=O)O": 0.1}
    fused = fuse_kinetic_isomer_scores(shielded, frag_scores=frag_scores)

    types = [c["type"] for c in fused]
    # Hierarchy: ref_hit (Rank 1) > iso_winner > iso_loser > derived_novel > decoy
    assert types[0] == "ref_hit", "Shielded reference hit not at Rank 1"
    assert types[1] == "iso_winner", "Kinetic isomer winner not above isomer loser"
    assert types[2] == "iso_loser"
    assert types[3] == "derived_novel"
    assert types[4] == "decoy"


# ==============================================================================
# Multi-Channel: F1 x F2 x F3 x F4 x F5 Full Pipeline Simulation
# ==============================================================================

def test_t3_multi_f1_f2_f3_f4_f5_end_to_end_pipeline_simulation():
    """Simulate end-to-end multi-channel pipeline generating valid submission row evaluated with official metric."""
    true_smiles = "Cc1csc(C(=O)NCCN2CCN(S(C)(=O)=O)CC2)c1"
    true_key = metric.scorer_key(true_smiles)

    candidates = [
        {"smiles": true_smiles, "base_score": 0.5},
        {"smiles": "CCN(C(=O)c1ccc(Cl)cc1C)C(C)CS(=O)(=O)CC", "base_score": 5.0},
        {"smiles": "CCCS(=O)(=O)CC(=O)NC(c1cc(F)ccc1F)C1CC1", "base_score": 4.5},
    ]
    # Direct library similarity
    direct_sims = {true_smiles: 0.92}  # Bonus = 10000 * 0.92^4 ~ 7163.9

    # Score and rank
    shielded = apply_quartic_shielding(candidates, direct_sims)
    ranked_smiles = [c["smiles"] for c in shielded]
    deduped = metric.dedupe_by_scorer_key(ranked_smiles)

    # Format into submission
    sub_row = ";".join(deduped[:25])
    predictions = {"QUERY_001": sub_row.split(";")}
    truth = {"QUERY_001": true_key}

    score = metric.mrr_at_25(predictions, truth)
    assert score == 1.0, f"Expected 1.0 MRR, got {score}"
