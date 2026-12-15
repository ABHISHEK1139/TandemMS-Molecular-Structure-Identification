"""Safety properties of the real MIST ranking boundary."""
import json
import pytest

from src.inference.mist_channel import molecular_formula, official_key14, rerank_same_formula, supported_formula


def test_tautomer_identity_uses_official_canonicalization():
    assert official_key14("CC(C)=O") == official_key14("C=C(C)O")


def test_shield_keeps_all_ranks_even_when_mist_disagrees():
    baseline = ["CCCCO", "CCOCC", "CC(C)CO"]
    scores = {official_key14(s): float(i) for i, s in enumerate(baseline)}
    assert rerank_same_formula(baseline, scores, library_max=0.90) == baseline


def test_fusion_preserves_formula_slots_and_missing_candidate():
    # Three C4H10O structures surround two different formulas.
    baseline = ["CCCCO", "CCO", "CCOCC", "CCC", "CC(C)CO"]
    scores = {official_key14("CCCCO"): 0.1, official_key14("CCOCC"): 0.9,
              official_key14("CC(C)CO"): 0.8}
    ranked = rerank_same_formula(baseline, scores, library_max=0.2)
    assert ranked != baseline
    assert len(ranked) == len(baseline) and set(ranked) == set(baseline)
    assert [molecular_formula(s) for s in ranked] == [molecular_formula(s) for s in baseline]
    assert ranked[1] == baseline[1] and ranked[3] == baseline[3]


def test_missing_or_flat_signal_retains_baseline():
    baseline = ["CCCCO", "CCOCC", "CC(C)CO"]
    flat = {official_key14(s): 0.4 for s in baseline}
    assert rerank_same_formula(baseline, {}, 0.0) == baseline
    assert rerank_same_formula(baseline, flat, 0.0) == baseline
    assert rerank_same_formula(baseline, flat, float("nan")) == baseline


def test_frozen_canonical_keys_match_live_identity_rankings():
    baseline = ["CCCCO", "CCO", "CCOCC", "CCC", "CC(C)CO"]
    keys = [official_key14(s) for s in baseline]
    scores = {key: float(i) for i, key in enumerate(keys)}
    assert rerank_same_formula(baseline, scores, 0.2, candidate_keys=keys) == rerank_same_formula(baseline, scores, 0.2)
    with pytest.raises(ValueError, match="align"):
        rerank_same_formula(baseline, scores, 0.2, candidate_keys=keys[:-1])


def test_rejected_paired_gate_blocks_apply_mode(tmp_path):
    from scripts.build_mist_frontier_kernel import validate_gate
    receipt = tmp_path / "rejected.json"
    receipt.write_text(json.dumps({"decision": "REJECT", "dc_improved": False, "d1_nonregression": False}))
    with pytest.raises(RuntimeError, match="rejected"):
        validate_gate(receipt, "modern_canopus_aug", "unused")


def test_charged_or_unrepresentable_formulas_are_explicitly_unsupported():
    assert supported_formula("C6H12O6")
    assert not supported_formula("C6H13N+")
    assert not supported_formula("C6H12O6Fe")
    assert not supported_formula("garbage")
