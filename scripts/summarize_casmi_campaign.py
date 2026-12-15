"""Summarize immutable CASMI experiment evidence without modifying source runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(output: Path):
    validation = ROOT / "artifacts/validation"
    paths = [validation / "mist_np_gate_decision_20261212.json",
             validation / "mist2026_np_gate_decision_20261212.json",
             ROOT / "artifacts/mist_contrastive_eval_20261212/full_gpu/paired_gate.json",
             validation / "mist2026_projection_np_gate_decision_20261212.json",
             validation / "mist2026_msg_np_gate_decision_20261212.json"]
    models = {}
    for report_path in paths:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        population = {}
        for field in ("by_tier", "excluding_tautomer_alias_query", "identity_stable_sensitivity",
                      "no_measured_canopus_source_overlap", "no_measured_canopus_source_overlap_and_identity_stable"):
            if report[field] is None:
                continue
            population[field] = {
                tier: {key: result[key] for key in ("baseline", "mist", "delta_MRR@25", "rescues", "rank1_damage",
                                                    "eligible", "changed", "paired_bootstrap_95pct_delta_MRR@25")}
                for tier, result in report[field].items()
            }
        models[report["model_id"]] = {
            "decision": report["decision"], "populations": population,
            "source": str(report_path), "source_sha256": digest(report_path),
            "checkpoint_sha256": report["checkpoint_sha256"], "scores_sha256": report["scores_sha256"],
            "baseline_rows_sha256": report["baseline_rows_sha256"],
            "projection_provenance": report.get("projection_provenance"),
        }
    runtime = json.loads((validation / "gpu_runtime_20261212.json").read_text(encoding="utf-8"))
    push = json.loads((validation / "v161_push_audit_20261212.json").read_text(encoding="utf-8"))
    kaggle_runtime_path = validation / "mist2026_kaggle_actual_runtime_verified_20261212.json"
    kaggle_runtime = json.loads(kaggle_runtime_path.read_text(encoding="utf-8")) if kaggle_runtime_path.exists() else None
    projection_verification_path = ROOT / "artifacts/mist2026_projection_20261212/independent_verification.json"
    projection_verification = json.loads(projection_verification_path.read_text(encoding="utf-8"))
    assert projection_verification["all_checks_passed"] is True

    msg_dir = ROOT / "artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212"
    msg_proof_path = msg_dir / "independent_verification.json"
    msg_standalone_path = msg_dir / "standalone.json"
    msg_execution_path = msg_dir / "execution_receipt.json"
    msg_proof = json.loads(msg_proof_path.read_text(encoding="utf-8"))
    msg_standalone = json.loads(msg_standalone_path.read_text(encoding="utf-8"))
    msg_execution = json.loads(msg_execution_path.read_text(encoding="utf-8"))
    msg = models["modern_msg_noaug"]
    assert msg_proof["all_checks_passed"] is True and msg_proof["decision"] == msg["decision"]
    assert msg_standalone["model_id"] == msg_proof["model_id"] == "modern_msg_noaug"
    assert msg_standalone["scores_sha256"] == msg["scores_sha256"]
    assert msg_execution["PASS"] is True and msg_execution["checkpoint_sha256"] == msg["checkpoint_sha256"]
    for source in (msg_standalone_path, paths[-1]):
        assert msg_proof["files"][str(source)]["sha256"] == digest(source)
    msg["independent_verification"] = {"source": str(msg_proof_path), "sha256": digest(msg_proof_path),
                                       "result": msg_proof}
    msg["execution_receipt"] = {"source": str(msg_execution_path), "sha256": digest(msg_execution_path),
                                 "result": msg_execution}
    msg["standalone"] = {
        "source": str(msg_standalone_path), "sha256": digest(msg_standalone_path),
        "evaluation_kind": msg_standalone["evaluation_kind"], "ranking": msg_standalone["ranking"],
        "denominator": msg_standalone["denominator"], "source_limit": msg_standalone["source_limit"],
        "by_slice": {name: {tier: values["models"]["modern_msg_noaug"] for tier, values in tiers.items()}
                     for name, tiers in msg_standalone["by_slice"].items()},
    }
    msg_overlap_path = validation / "mist2026_msg_v2_known_measured_overlap_20261212.json"
    if msg_overlap_path.exists():
        overlap = json.loads(msg_overlap_path.read_text(encoding="utf-8"))
        assert overlap["all_checks_passed"] is True and overlap["checkpoint_sha256"] == msg["checkpoint_sha256"]
        msg["measured_source_census"] = {
            "source": str(msg_overlap_path), "sha256": digest(msg_overlap_path),
            "processed_source_labels": overlap["processed_source_labels"],
            "processed_source_split_rows": overlap["processed_source_split_rows"],
            "distinct_literal_smiles_canonicalized": overlap["distinct_literal_smiles_canonicalized"],
            "all_source_official_structures": overlap["all_processed_measured_source"]["official_structures"],
            "all_source_np_overlap": overlap["all_processed_measured_source"]["np_official_overlap"],
            "np_query_n": msg["populations"]["by_tier"]["DC"]["baseline"]["n"],
            "all_source_np_absent": (msg["populations"]["by_tier"]["DC"]["baseline"]["n"]
                                     - overlap["all_processed_measured_source"]["np_official_overlap"]),
            "by_split": {name: {key: values[key] for key in ("official_structures", "np_official_overlap")}
                         for name, values in overlap["processed_source_by_split"].items()},
            "identity_stable_and_absent_all_source_n": len(overlap["identity_stable_and_absent_all_source_keys"]),
            "diagnostic_post_census_sensitivities": overlap["new_msg_source_absent_sensitivity"],
            "limits": overlap["limits"],
            "promotion_decision_unchanged": msg["decision"],
        }
    status_paths = sorted(validation.glob("v161_status_*.json"))
    status_reports = [json.loads(path.read_text(encoding="utf-8")) for path in status_paths]
    frontier_status = status_reports[-1] if status_reports else None
    usable_statuses = [report for report in status_reports if report.get("response", {}).get("status")]
    last_recorded_frontier_status = usable_statuses[-1] if usable_statuses else None
    all_rejected = all(value["decision"] == "REJECT" for value in models.values())
    conclusion = (f"All {len(models)} fixed overlays fail the prespecified sensitivity promotion rule; retain verified 0.524 competition output. "
                  "Offline Kaggle strict-EMA inference has been verified independently. No improved competition score exists."
                  if all_rejected else
                  "A fixed mechanism passed its local screen; verify deployed-stack complementarity and the competition outcome before claiming an improvement.")
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "models": models,
        "source_population_limit": "CANOPUS 212/199 are CANOPUS measured-source absence cohorts and do not establish MSG absence. The MSG-specific 36/33 post-census diagnostics do not change the fixed five-model decisions.",
        "gpu": {key: runtime[key] for key in ("status", "torch", "device", "parameter_count", "predicted_formula_pairs",
                                                "input_plan_rows", "prediction_seconds", "peak_allocated_bytes",
                                                "max_absolute_prediction_delta", "max_absolute_candidate_score_delta")},
        "regression": {"full_suite_passed": 826, "skipped": 5, "full_seconds": 434.92,
                       "subsequent_focused_passed": 38,
                       "source_jobs": ["pwsh-c83e6b88b10e4e40", "pwsh-af70c5633dee497b"],
                       "integration_scope": "Documentation and consolidator only; historical regression results retained without a full rerun."},
        "kaggle": {"verified_best": 0.524, "verified_leader": 0.591, "kernel": push["kernel"],
                   "kernel_version": push["response"]["versionNumber"], "kernel_url": push["response"]["url"],
                   "mode": push["mode"], "notebook_sha256": push["build_manifest"]["notebook_sha256"],
                   "competition_submission_ref": None, "new_competition_score": None,
                   "version_limit": "The status/current-output endpoints do not establish a pinned output version; immutable push and embedded runtime hashes bound attribution."},
        "actual_kaggle_runtime": kaggle_runtime,
        "latest_frontier_status": frontier_status,
        "last_verified_frontier_status": last_recorded_frontier_status,
        "latest_frontier_query_status_recorded": bool(frontier_status and frontier_status.get("response", {}).get("status")),
        "projection_independent_verification": projection_verification,
        "planned_sixth_experiment": {"mechanism": "sparse full-encoder fine-tune", "status": "implementation review; not yet trained",
                                     "np_released_msg_training_overlap": 515, "result": None, "competition_submission_ref": None},
        "conclusion": conclusion,
        "formula_oracle": {"source": str(validation / "formula_group_oracle_20261212.json"),
                           "source_absent212_DC_delta_MRR25": 0.00203092,
                           "source_absent_identity_stable199_DC_delta_MRR25": 0.00216360,
                           "population_source": "CANOPUS measured-source absence only",
                           "model_trained_or_tested": False,
                           "decision": "No MIST-CF integration; conservative oracle ceiling is small."},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({"models": {k: v["decision"] for k, v in models.items()}, "gpu": result["gpu"],
                      "regression": result["regression"], "kaggle": result["kaggle"]}, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/validation/casmi_campaign_20261212_msg_result.json")
    summarize(parser.parse_args().output)
