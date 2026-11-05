"""Pytest entrypoint for challenger_gate_1 adversarial test suites."""
import pytest
from scripts.verify_challenger_adversarial import (
    test_1_scaffold_and_analog_leakage,
    test_2_decoupled_factorization_edge_cases,
    test_3_frontier_fleet_notebook_and_asset_stress,
)


def test_adversarial_suite_1_leakage():
    res = test_1_scaffold_and_analog_leakage()
    assert res["cohort_scaffold_overlap"] == 0
    assert res["ref_exact_key14_leaks"] == 0
    assert res["ref_scaffold_leaks"] == 0
    assert res["violating_pairs_count"] == 0
    assert res["global_max_tanimoto"] < 0.6500


def test_adversarial_suite_2_factorization():
    res = test_2_decoupled_factorization_edge_cases()
    assert res["empty_overall_mrr25"] == 0.0
    assert res["rank25_overall_mrr25"] > 0.0
    assert res["rank26_overall_mrr25"] == 0.0
    assert res["oracle_ceiling_overall_mrr25"] == res["oracle_ceiling_factorized"]
    assert res["max_damages_detected"] == 348
    assert res["max_rescues_2to1_detected"] == 348
    assert res["max_rescues_3to1_detected"] == 348


def test_adversarial_suite_3_frontier_fleet():
    res = test_3_frontier_fleet_notebook_and_asset_stress()
    for tag in ("v72", "v73", "v74", "v75"):
        assert tag in res
        assert res[tag]["ast_syntax_pass"] is True
        assert res[tag]["offline_rdkit_pass"] is True
        assert res[tag]["golden_invariants_pass"] is True
