"""Evaluate the prespecified sparse encoder adaptation without changing closed runs.

The ranking operation is the existing equal RRF60, same-formula first25-slot
permutation. Every query remains in its unconditional cohort denominator. This
script binds a newly trained checkpoint and evaluates the five original screens
plus the two MSG-source-absent screens frozen before adaptation training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import rdBase

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_mist_np_pair import paired
from src.inference.mist_channel import molecular_formula, rerank_same_formula

INIT_SHA = "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447"
PLAN_SHA = "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
BASELINE_SHA = "876324448d9fef21cc07f4dd7c4273408cd20b1e50ce303b775b9990c73c7052"
INPUTS_SHA = "65de4d9cbe6eeb3a95fe50676dce1b3f3db81e4b510297e3a1133c8a68f96387"
RUNTIME_SHA = "d604a7090a70cda4f4d29fc188166525b3557164e8705ca1a383e1453cca50d2"
CANOPUS_OVERLAP_SHA = "47f4aff2d488bb0fcec778695cdc2738cc138b653499ccf91aaf46a554842577"
METRICS_SHA = "628b45effcf58a0c59019d3fb9dcd09ae27b7cfb922d2ee653f60b1765d8e26e"
METHOD = "same_formula_rrf60_top25_lib0825_pos_hplus8_v1"
MODEL = "modern_msg_sparse_finetune"
MSG_POPULATIONS = ("no_measured_msg_source_overlap",
                   "no_measured_msg_source_overlap_and_identity_stable")
NP_FEATURE_REVIEW_SHA = "2de19d0b0ccff336becaf2c0db6b8f01e41dd4cbd4e1e5ca62f9259ad63d0884"
EXPECTED_TRAINING = {
    "seed": 20261212, "lr": 1e-5, "weight_decay": 0.01, "batch": 8, "accum": 8,
    "max_epochs": 8, "patience": 3, "clip_norm": 5.0, "precision": "fp32",
    "optimizer": "AdamW", "foreach": False, "fused": False, "schedule": "constant",
    "training_population": "decoy-eligible training positives only",
    "validation_population": "all fixed validation positives, zero-decoy RR0",
    "ties": "worst", "loss": {"cosine_weight": 1.0, "tanimoto_weight": 0.1,
                               "iterative_weight": 0.4},
    "intermediate_reduction": "sum", "additional_augmentation": False,
    "requires_grad_all_parameters": True,
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_inputs(cohort, canopus_overlap):
    require(rdBase.rdkitVersion == "2026.03.3", "RDKit must be exactly 2026.03.3")
    expected = {
        "baseline": (cohort / "baseline_rows.json", BASELINE_SHA),
        "inputs": (cohort / "mist_inputs_unordered.json", INPUTS_SHA),
        "candidate_plan": (cohort / "inference/candidate_plan.json", PLAN_SHA),
        "runtime": (ROOT / "src/inference/mist_channel.py", RUNTIME_SHA),
        "canopus_overlap": (canopus_overlap, CANOPUS_OVERLAP_SHA),
        "metrics": (ROOT / "scripts/evaluate_mist_np_pair.py", METRICS_SHA),
    }
    for name, (path, digest) in expected.items():
        require(sha(path) == digest, f"Frozen {name} changed: {path}")
    return {name: {"path": str(path.resolve()), "sha256": digest}
            for name, (path, digest) in expected.items()}


def check_bindings(bindings, required=()):
    require(isinstance(bindings, dict) and bool(bindings), "Missing prerequisite hash bindings")
    resolved = {}
    for relative, digest in bindings.items():
        path = (ROOT / relative).resolve()
        require(sha(path) == digest, f"Bound prerequisite changed: {relative}")
        resolved[path] = digest
    for path in required:
        require(path.resolve() in resolved, f"Missing contract binding: {path}")
    return resolved


def provenance(folder, scores_path, cohort, msg_overlap):
    filenames = {
        "checkpoint": "selected.pt", "training": "training.json",
        "prepared": "prepared.json", "contract": "contract.json", "features": "features.npz",
        "train_source": "executed_train.py", "export_source": "executed_export.py",
        "smoke_source": "executed_smoke.py", "train_export_contract": "train_export_contract.json",
        "data_review": "peer_review_data.json", "smoke": "smoke.json",
        "smoke_review": "peer_review_smoke.json", "memory_addendum": "memory_smoke_addendum.json",
        "np_feature_review": "peer_review_np_features.json",
        "recovery": "preparation_recovery.json", "serialization_failure": "preparation_serialization_failure.json",
        "preserved_partial": "prepared_failed_serialization.json", "recovery_source": "executed_recovery.py",
        "recovery_review": "peer_review_recovery_code.json",
    }
    paths = {name: folder / filename for name, filename in filenames.items()}
    paths.update(inference=scores_path.parent / "inference.json",
                 predictions=scores_path.parent / "predictions.npz", scores=scores_path,
                 evaluation_source=Path(__file__))
    hashes = {name: sha(path) for name, path in paths.items()}
    records = {name: load(paths[name]) for name in (
        "training", "prepared", "contract", "inference", "data_review", "smoke",
        "train_export_contract", "smoke_review", "memory_addendum", "np_feature_review",
        "recovery", "serialization_failure", "recovery_review")}
    train, prepared, con, infer, review, smoke = [records[name] for name in
        ("training", "prepared", "contract", "inference", "data_review", "smoke")]
    execution, smoke_review, memory, np_review = [records[name] for name in
        ("train_export_contract", "smoke_review", "memory_addendum", "np_feature_review")]
    require(execution["training"] == EXPECTED_TRAINING, "Frozen training settings changed")
    require(train["train_export_contract_sha256"] == infer["train_export_contract_sha256"] ==
            hashes["train_export_contract"], "Training/export contract binding changed")
    require(execution["init_checkpoint_sha256"] == INIT_SHA and
            execution["model_config"] == con["initialization"]["model_config"] == smoke["model_config"],
            "Initialization or full encoder configuration changed")
    require(execution["training_source_sha256"] == hashes["train_source"] and
            execution["export_source_sha256"] == hashes["export_source"] and
            execution["smoke_source_sha256"] == hashes["smoke_source"], "Execution source binding changed")
    required = [paths[name] for name in (
        "prepared", "contract", "features", "train_source", "export_source", "smoke_source",
        "data_review", "smoke", "smoke_review", "memory_addendum", "np_feature_review", "evaluation_source",
        "recovery", "serialization_failure", "preserved_partial", "recovery_source", "recovery_review")]
    required += [ROOT / "scripts/recover_mist2026_sparse_preparation.py",
                 ROOT / "scripts/audit_mist2026_sparse_finetune.py"]
    required += [ROOT / "scripts" / f"{stage}_mist2026_sparse_encoder.py"
                 for stage in ("train", "export", "smoke")]
    check_bindings(execution["bindings"], required)
    for stage in ("train", "export", "smoke"):
        require(sha(ROOT / "scripts" / f"{stage}_mist2026_sparse_encoder.py") == hashes[f"{stage}_source"],
                f"Tracked {stage} source differs from the executed snapshot")
    recovery, failure, recovery_review = [records[name] for name in ("recovery", "serialization_failure", "recovery_review")]
    require(recovery_review["all_checks_passed"] is True and
            recovery_review["recovery_source_sha256"] == hashes["recovery_source"] and
            recovery_review["preserved_partial_required_sha256"] == hashes["preserved_partial"],
            "Independent recovery code review changed")
    parent = con["parent_preparation"]
    require(parent["source_sha256"] == sha(folder.parent / "executed_prepare.py") and
            parent["contract_sha256"] == sha(folder.parent / "contract.json") and
            parent["failure_sha256"] == sha(folder.parent / "preparation_failure.json"),
            "Original failed preparation lineage changed")
    require(recovery["all_checks_passed"] is True and recovery["source_sha256"] == hashes["recovery_source"] ==
            sha(ROOT / "scripts/recover_mist2026_sparse_preparation.py"), "Recovery execution source changed")
    require(recovery["new_prepared_sha256"] == hashes["prepared"] and
            recovery["contract_sha256"] == hashes["contract"] and
            recovery["serialization_failure_sha256"] == hashes["serialization_failure"],
            "Recovery preparation/failure bindings changed")
    require(recovery["partial_prepared_sha256"] == recovery["preserved_partial_sha256"] ==
            failure["partial_sha256"] == failure["preserved_partial_sha256"] == hashes["preserved_partial"] ==
            "6da16ec43a3b1b77bd875bf0c8fd7ddfcbfe8142c2900696a4d991dbe640694e" and
            paths["preserved_partial"].stat().st_size == failure["partial_bytes"] == 35412,
            "Original partial serialization evidence changed")
    require(recovery["frozen_prepare_source_sha256"] == failure["source_sha256"] ==
            sha(folder / "executed_prepare.py") == sha(ROOT / "scripts/experiment_mist2026_sparse_prepare_corrected.py") ==
            "891d2bf85aa8202b0943b6035b092429144f74c56cd3ee112e9439d971ddd863" and
            failure["recovery_source_sha256"] == hashes["recovery_source"], "Frozen preparation source changed")
    require(failure["status"] == "FAILED_FINAL_JSON_SERIALIZATION" and failure["exit_code"] == 1 and
            failure["field"] == "instrument_type" and failure["unknown_index_raw_None_stored"] == 4 and
            failure["outputs_verified_before_recovery"] is True and failure["optimizer_steps"] == 0 and
            failure["NP_scores_read"] is False, "Serialization failure scope changed")
    require(recovery["identity_cache_selection_used"] is False and recovery["all_model_tensors_unchanged"] is True and
            recovery["all_identity_representations_unchanged"] is True and
            recovery["instrument_histogram_model_indices_unchanged"] is True and
            recovery["prevalidated_complete_JSON"] is True and recovery["optimizer_steps"] == 0 and
            recovery["NP_scores_read"] is False and Path(recovery["exact_replaced_path"]).resolve() == paths["prepared"].resolve(),
            "Recovery changed scientific outputs or selection")
    require(recovery["identity_cache_sha256"] == sha(folder / "identities.json") and
            set(recovery["verified_json"]) == {"contract.json", "representations.json", "subformulae.json",
                                                "identities.json", "exclusions.json", "proposals.json"} and
            set(recovery["verified_npz"]) == {"features.npz", "candidate_fingerprints.npz"},
            "Recovery comparison proof is incomplete")
    for name, digest in recovery["original_output_hashes"].items():
        require((hashes["preserved_partial"] if name == "prepared.json" else sha(folder / name)) == digest,
                f"Recovery changed original completed output: {name}")
    corrections = recovery["instrument_null_corrections"]
    require(len(corrections) == recovery["instrument_null_correction_count"] ==
            failure["instrument_null_correction_count"] > 0, "Instrument correction census changed")
    for correction in corrections:
        row = prepared["rows"][correction["positive_row"]]
        require(correction["field"] == "instrument_type" and correction["replacement"] is None and
                correction["unchanged_model_instrument_index"] == 4 and row["instrument_type"] is None and
                row["key"] == correction["key"] and row["source_absolute_row"] == correction["source_absolute_row"],
                "Recovered auxiliary instrument metadata changed model inputs")
    for name in ("np_training_selection_forbidden", "source_audit_sha256",
                 "msg_all_source_absent_keys", "msg_stable_source_absent_keys"):
        require(execution["deployment_gates"][name] == con["deployment_gate_prespecified"][name],
                f"Promotion population binding changed: {name}")
    require(train["checkpoint_sha256"] == hashes["checkpoint"] == infer["checkpoint_sha256"],
            "Selected checkpoint differs between training and inference")
    require(train["init_checkpoint_sha256"] == infer["init_checkpoint_sha256"] == INIT_SHA,
            "Initialization differs from the prespecified MSG v2 EMA")
    require(train["contract_sha256"] == prepared["contract_sha256"] == infer["contract_sha256"] == hashes["contract"],
            "Preparation, training or export contract changed")
    require(train["prepared_sha256"] == infer["prepared_sha256"] == hashes["prepared"],
            "Training/export preparation binding changed")
    require(train["feature_sha256"] == prepared["output_hashes"]["features.npz"] == hashes["features"],
            "Training features differ from the prepared features")
    require(train["source_sha256"] == hashes["train_source"], "Training execution source changed")
    require(infer["export_source_sha256"] == hashes["export_source"], "Export execution source changed")
    require(infer["training_sha256"] == hashes["training"], "Export training binding changed")
    require(infer["scores_sha256"] == hashes["scores"] and
            infer["predictions_sha256"] == hashes["predictions"], "Exported scores or predictions changed")
    require(train["selection_used_NP"] is False and infer["selection_used_NP"] is False and
            infer["truth_read"] is False and infer["control"] is False, "Invalid adapted-model export or NP selection")
    expected_report = {name: value for name, value in EXPECTED_TRAINING.items() if name in (
        "seed", "lr", "weight_decay", "batch", "accum", "max_epochs", "patience", "precision",
        "loss", "intermediate_reduction", "additional_augmentation")}
    expected_report.update(parameter_count=72296996, active_gradient_parameter_count=72296960,
                           structurally_inactive_parameters={"encoder.instrument_embedder": 36},
                           gradient_clip=5.0, optimizer="AdamW(foreach=False,fused=False)",
                           validation_denominator="all fixed validation structures; zero-decoy RR0",
                           tie_policy="worst", gpu_model_copies=1, gpu_extra_ema_copy=False,
                           selected_state="raw selected model serialized as ema_model; no extra EMA")
    for name, value in expected_report.items():
        require(train[name] == value, f"Training receipt setting changed: {name}")
    require(0 < train["selected_epoch"] <= train["epochs_completed"] <= 8 and train["optimizer_steps"] > 0,
            "Checkpoint was selected outside the prespecified training schedule")
    require(np.isfinite(train["initial_validation_MRR25"]) and np.isfinite(train["selected_validation_MRR25"]) and
            train["selected_validation_MRR25"] > train["initial_validation_MRR25"],
            "Training did not strictly improve the independent epoch0 validation comparator")
    require(prepared["decision"] == "PREPARED_AWAIT_REVIEW" and prepared["optimizer_steps"] == 0,
            "Preparation did not complete before training")
    require(prepared["summary"]["train"]["eligible_structures"] >= 2000 and
            prepared["summary"]["val"]["eligible_structures"] >= 200,
            "Training or validation eligibility below the fixed minimum")
    for field in ("all_identity_train_val_intersection", "all_used_identity_np_intersection",
                  "positive_identity_np_canopus_msg_oldFT_intersection"):
        require(prepared[field] == 0, f"Identity exclusion failed: {field}")
    require(review["all_checks_passed"] is True and review["no_NP_parameter_selection"] is True,
            "Independent data audit failed")
    require(review["contract_sha256"] == hashes["contract"] and
            review["prepared_sha256"] == hashes["prepared"] and
            review["output_hashes"] == prepared["output_hashes"] and
            review["preparation_recovery_sha256"] == hashes["recovery"] and
            review["recovery_source_sha256"] == hashes["recovery_source"] and
            review["preserved_partial_sha256"] == hashes["preserved_partial"] and
            review["serialization_failure_sha256"] == hashes["serialization_failure"] and
            review["instrument_null_corrections_proven"] == len(corrections),
            "Independent data proof binding changed")
    require(smoke["contract_sha256"] == memory["contract_sha256"] == hashes["contract"] and
            smoke["prepared_sha256"] == memory["prepared_sha256"] == hashes["prepared"],
            "Gradient smoke or memory addendum input binding changed")
    require(smoke["memory_smoke_addendum_sha256"] == hashes["memory_addendum"] and
            smoke["smoke_source_sha256"] == memory["smoke_source_sha256"] == hashes["smoke_source"] and
            memory["peer_review_data_sha256"] == hashes["data_review"], "Memory/source evidence changed")
    require(smoke["checkpoint_sha256"] == INIT_SHA and smoke["optimizer_steps"] == 0 and
            smoke["model_was_updated"] is False and smoke["all_six_inputs_exact"] is True and
            smoke["frozen_forward_exact"] is True and smoke["finite_gradients"] is True,
            "Feature/gradient smoke did not pass")
    require(smoke["parameters"] == 72296996 and smoke["active_gradient_parameter_count"] == 72296960 and
            smoke["structurally_inactive_parameters"] == {"encoder.instrument_embedder": 36} and
            smoke["inactive_parameter_names"] == ["encoder.instrument_embedder"] and
            smoke["inactive_parameter_count"] == 36 and smoke["all_parameters_require_grad"] is True,
            "Unexpected inactive or untrained encoder parameters")
    require(smoke["precision"] == "fp32" and smoke["batch_size"] == 8 and smoke["seed"] == 20261212 and
            smoke["gpu_model_copies"] == 1 and smoke["gpu_extra_ema_copy"] is False,
            "Gradient smoke settings changed")
    require(smoke["adam_two_state_additional_bytes_estimate"] == 2 * 72296996 * 4 and
            smoke["adam_step_temporaries_estimate_bytes"] == 3 * smoke["largest_parameter_bytes"] and
            smoke["estimated_peak_with_adam_states_bytes"] == smoke["max_allocated_bytes"] +
            smoke["adam_two_state_additional_bytes_estimate"] + smoke["adam_step_temporaries_estimate_bytes"] and
            smoke["estimated_peak_with_adam_states_bytes"] < min(smoke["gpu_total_bytes"], 4 * 1024**3),
            "Conservative gradient/Adam memory proof failed")
    require(smoke_review["all_checks_passed"] is True and
            smoke_review["contract_sha256"] == hashes["contract"] and
            smoke_review["prepared_sha256"] == hashes["prepared"] and
            smoke_review["feature_sha256"] == hashes["features"] and
            smoke_review["output_hashes"] == prepared["output_hashes"] and
            smoke_review["data_sha256"] == hashes["data_review"] and
            smoke_review["smoke_sha256"] == hashes["smoke"] and
            smoke_review["memory_smoke_addendum_sha256"] == hashes["memory_addendum"] and
            smoke_review["smoke_source_sha256"] == hashes["smoke_source"], "Independent smoke review changed")
    require(sha(ROOT / "scripts/audit_mist2026_sparse_finetune.py") == smoke_review["source_sha256"] ==
            review["evaluation_source_sha256"], "Independent audit source changed")
    require(hashes["np_feature_review"] == NP_FEATURE_REVIEW_SHA and np_review["all_checks_passed"] is True and
            np_review["all_six_inputs_exact"] is True and np_review["formula_pairs"] == 6282 and
            np_review["active_records"] == 1619 and np_review["export_source_sha256"] == hashes["export_source"],
            "Independent NP feature audit changed")
    check_bindings(np_review["bindings"])
    trees = np_review["individual_subform_sha256"]
    require(len(trees) == 6282, "Independent NP feature proof is incomplete")
    for name, digest in trees.items():
        require(sha(cohort / "inference/subforms" / f"{name}.json") == digest,
                f"NP subformula changed: {name}")
    require(np_review["source_MSG_matched_control_required"] is False and
            all(value == 0 for value in np_review["old_adapter_different_cells_by_tensor"].values()) and
            np_review["old_adapter_changed_pairs"] == 0 and
            np_review["new_official_feature_combined_sha256"] == np_review["reference_feature_combined_sha256"] ==
            np_review["historical_feature_combined_sha256"], "Frozen NP historical feature equivalence failed")
    for name, digest in prepared["output_hashes"].items():
        require(sha(folder / name) == digest, f"Prepared output changed: {name}")
    check_bindings(con["hashes"])
    gate = con["deployment_gate_prespecified"]
    require(gate["source_audit_sha256"] == sha(msg_overlap), "MSG source audit differs from the frozen gate")
    require(sha(cohort / "inference/candidate_plan.json") == PLAN_SHA == infer["candidate_plan_sha256"],
            "NP inference candidate plan changed")
    require(infer["formula_source"] == "candidate_pool", "Truth formula used in NP inference")
    require(infer["formula_pairs"] == 6282 and infer["active_records"] == 1619 and infer["score_count"] == 98624 and
            infer["all_formula_pairs_predicted"] is True and infer["all_plan_molecules_scored"] is True and
            infer["all_six_inputs_exact"] is True and infer["official_feature_parity_checked_inputs"] == 6282 and
            infer["subform_combined_sha256"] == np_review["subform_combined_sha256"] and
            infer["old_adapter_different_intensity_cells"] == 0 and infer["parameter_count"] == 72296996 and
            infer["precision"] == "fp32" and infer["batch"] == 8 and infer["model_state"] == "ema_model strict=True",
            "Incomplete or incompatible frozen NP inference")
    require(infer["labels_sha256"] == sha(cohort / "inference/multi_labels.tsv"), "NP prediction labels changed")
    return {
        "paths": {name: str(path.resolve()) for name, path in paths.items()}, "sha256": hashes,
        "summary": prepared["summary"], "source_counts": prepared["source_counts"],
        "training_settings": execution["training"], "memory_evidence_via_contract": True,
        "selected_epoch": train["selected_epoch"], "epochs_completed": train["epochs_completed"],
        "initial_validation_MRR25": train["initial_validation_MRR25"],
        "selected_validation_MRR25": train["selected_validation_MRR25"], "selection_used_NP": False,
        "limitation": "NP-free adaptation cannot erase the initialization's known released-training exposure to 515 of 612 NP identities.",
    }


def rank_rows(baseline, specs, scores, canopus_absent, msg_absent):
    require(rdBase.rdkitVersion == "2026.03.3", "RDKit must be exactly 2026.03.3")
    rows = []
    for record in baseline:
        mid = record["mid"]
        original = record["ordered_smiles"]
        original_keys = record["ordered_official_keys"]
        require(len(original_keys) == len(original), f"Candidate identity alignment changed: {mid}")
        require("all_positive" in record, f"Missing polarity gate: {mid}")
        spectrum = specs.get(mid)
        usable = False
        if spectrum is not None:
            mz, it = np.asarray(spectrum["mz"], dtype=float), np.asarray(spectrum["intensity"], dtype=float)
            require(mz.ndim == 1 and mz.shape == it.shape, f"Malformed frozen spectrum: {mid}")
            usable = (np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)).sum() >= 8
        eligible = bool(usable and record["d_max"] < .825 and record["all_positive"])
        first = original[:25]
        candidate = rerank_same_formula(first, scores.get(mid, {}) if eligible else {},
                                       record["d_max"], candidate_keys=original_keys[:25])
        require(Counter(candidate) == Counter(first), f"Candidate set changed: {mid}")
        require([molecular_formula(s) for s in candidate] == [molecular_formula(s) for s in first],
                f"Formula positions changed: {mid}")
        by_smiles = dict(zip(original, original_keys))
        after_keys = [by_smiles[s] for s in candidate] + original_keys[25:]
        truth = record["truth_official_key14"]
        before = original_keys.index(truth) + 1 if truth in original_keys else -1
        after = after_keys.index(truth) + 1 if truth in after_keys else -1
        require(before == record["baseline_rank"], f"Frozen truth rank changed: {mid}")
        rows.append({
            "mid": mid, "tier": record["tier"], "truth_official_key14": truth,
            "baseline_rank": before, "mist_rank": after, "eligible": eligible,
            "changed": candidate != first, "all_positive": record["all_positive"],
            "official_alias_query": record["official_alias_query"],
            "raw_identity_changed": record["raw_identity_changed"],
            "known_alias_reference_leak": record["known_alias_reference_leak"],
            "absent_from_measured_canopus": truth in canopus_absent,
            "absent_from_measured_msg": truth in msg_absent,
        })
    return rows


def population(rows, predicate):
    return {tier: paired([row for row in rows if row["tier"] == tier and predicate(row)])
            for tier in ("DC", "D1", "D2")}


def promotion_checks(populations):
    dc_improved = all(
        result["DC"]["delta_MRR@25"] > 0 or
        (name in MSG_POPULATIONS and result["DC"]["eligible"] == 0 and
         abs(result["DC"]["delta_MRR@25"]) <= 1e-12)
        for name, result in populations.items())
    d1_nonregression = all(result["D1"]["delta_MRR@25"] >= -1e-12
                           for result in populations.values())
    return dc_improved, d1_nonregression


def run(args):
    require(not args.output.exists(), "Use a new immutable result path")
    frozen_bindings = frozen_inputs(args.cohort, args.overlap)
    prov = provenance(args.artifacts, args.scores, args.cohort, args.msg_overlap)
    baseline_path = args.cohort / "baseline_rows.json"
    baseline = load(baseline_path)
    if isinstance(baseline, dict):
        baseline = baseline["rows"]
    require(len(baseline) == 1836, "Frozen baseline denominator changed")
    inputs, plan, scores = [load(path) for path in
                           (args.cohort / "mist_inputs_unordered.json",
                            args.cohort / "inference/candidate_plan.json", args.scores)]
    require(set(scores) == {row["mid"] for row in plan} and len(scores) == 1619,
            "Candidate-plan molecule identities changed")
    for row in plan:
        require(set(scores[row["mid"]]) == set(row["smiles_by_key"]), "Candidate-plan keyset changed")
        require(all(np.isfinite(v) for v in scores[row["mid"]].values()), "Nonfinite NP score")
    require(sum(map(len, scores.values())) == 98624, "Candidate score count changed")
    canopus, msg, con = load(args.overlap), load(args.msg_overlap), load(args.artifacts / "contract.json")
    require(msg["all_checks_passed"] is True, "MSG source overlap audit failed")
    ca = set(canopus["canopus_all_source_no_overlap_official_keys"])
    ma = set(msg["all_processed_measured_source"]["np_official_absent_keys"])
    ms = set(msg["identity_stable_and_absent_all_source_keys"])
    require(len(ca) == 212 and len(ma) == 36 and len(ms) == 33, "Prespecified source populations changed")
    frozen = con["deployment_gate_prespecified"]
    require(set(frozen["msg_all_source_absent_keys"]) == ma and
            set(frozen["msg_stable_source_absent_keys"]) == ms, "MSG gate population changed after training")
    rows = rank_rows(baseline, {r["mid"]: r for r in inputs["specs"]}, scores, ca, ma)
    populations = {
        "by_tier": population(rows, lambda r: True),
        "excluding_tautomer_alias_query": population(rows, lambda r: not r["official_alias_query"]),
        "identity_stable_sensitivity": population(rows, lambda r: not r["raw_identity_changed"]),
        "no_measured_canopus_source_overlap": population(rows, lambda r: r["absent_from_measured_canopus"]),
        "no_measured_canopus_source_overlap_and_identity_stable": population(rows, lambda r: r["absent_from_measured_canopus"] and not r["raw_identity_changed"]),
        "no_measured_msg_source_overlap": population(rows, lambda r: r["absent_from_measured_msg"]),
        "no_measured_msg_source_overlap_and_identity_stable": population(rows, lambda r: r["truth_official_key14"] in ms),
    }
    require([populations[name]["DC"]["baseline"]["n"] for name in populations] == [612, 611, 580, 212, 199, 36, 33],
            "Prespecified unconditional population sizes changed")
    # Only the two additional MSG source slices may be neutral when none is eligible.
    dc_improved, d1_nonregression = promotion_checks(populations)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "model_id": MODEL, "method_id": METHOD,
        "baseline": "local legacy31-feature/12-ranker/2-FPNet, not deployed v158 parity",
        "change": "One full MSG encoder adaptation; fixed equal RRF60 same-formula top25 permutation with existing gates",
        "denominator": "All612 official identities per main tier; unsupported, absent and empty retain zero credit",
        "identity": "RDKit2026.03.3 default canonical tautomer InChIKey14",
        "rdkit": rdBase.rdkitVersion, "frozen_inputs": frozen_bindings,
        "formula_provenance": "candidate structures only; no truth formula supplied to model",
        "runtime_source_sha256": sha(ROOT / "src/inference/mist_channel.py"),
        "evaluation_source_sha256": sha(Path(__file__)), "metrics_source_sha256": sha(ROOT / "scripts/evaluate_mist_np_pair.py"),
        "checkpoint_sha256": prov["sha256"]["checkpoint"], "scores_path": str(args.scores.resolve()),
        "scores_sha256": sha(args.scores), "baseline_rows_sha256": sha(baseline_path),
        "overlap_report_sha256": sha(args.overlap), "msg_overlap_report_sha256": sha(args.msg_overlap),
        "adaptation_provenance": prov, **populations,
        "dc_improved": dc_improved, "d1_nonregression": d1_nonregression,
        "decision": "KEEP" if dc_improved and d1_nonregression else "REJECT",
        "caveats": [
            "Initialization has known released-training exposure to515/612NPidentities; NP-free adaptation does not remove it.",
            "Released source membership does not identify every actual historical training draw.",
            "MSG36/33 absence screens are small; estimates have high uncertainty.",
            "DC candidate coverage is manufactured by fixed truth deletion; D1 includes query-library evidence.",
            "Local31-feature baseline is not parity with the deployed0.524stack; independent numerical proof and deployed-stack validation are required before activation.",
        ],
        "kernel_version": None, "submission_ref": None, "kaggle_score": None, "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"decision": report["decision"], "populations": {
        name: {tier: {field: result[field] for field in ("delta_MRR@25", "rescues", "rank1_damage")}
               for tier, result in values.items()} for name, values in populations.items()}}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/mist2026_sparse_finetune_20261212/corrected_preparation")
    parser.add_argument("--cohort", type=Path, default=ROOT / "artifacts/mist_np_gate_20261212")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, default=ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json")
    parser.add_argument("--msg-overlap", type=Path, default=ROOT / "artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
