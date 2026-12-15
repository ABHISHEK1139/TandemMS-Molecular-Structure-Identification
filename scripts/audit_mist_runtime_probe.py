"""Independently validate downloaded Kaggle MIST parity outputs and provenance."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(download: Path, output: Path):
    push_path = ROOT / "artifacts/validation/mist2026_runtime_probe_push_v2_20261212.json"
    push = read(push_path)
    report_path = download / "mist_runtime_probe_audit.json"
    report = read(report_path)
    download_receipt = read(download / "download-receipt.json")
    manifest = push["manifest"]
    assert report["status"] == "PASS"
    assert report["assets_sha256"] == manifest["assets_sha256"]
    assert report["reference_sha256"] == manifest["reference_sha256"]
    inference = report["inference"]
    assert inference["adapter_source_sha256"] == manifest["adapter_sha256"]
    assert inference["checkpoint_sha256"] == manifest["assets_sha256"]["mist_canopus_aug.ckpt"]
    assert inference["candidate_plan_sha256"] == manifest["fixture_files_sha256"]["candidate_plan.json"]
    assert inference["parameter_count"] == 72_296_996
    assert inference["rdkit"] == "2026.03.3" and inference["checkpoint_state"] == "ema_model"
    assert inference["formula_source"] == "candidate_pool" and not inference["rejected_inputs"]
    assert inference["requested_pairs"] == inference["predicted_pairs"] == 5
    for item in download_receipt["downloaded"]:
        assert sha(download / item["file"]) == item["sha256"]
    scores_path = download / "mist_runtime_probe/prediction/scores.json"
    reference_path = ROOT / "artifacts/mist2026_runtime_smoke_20261212/scores.json"
    assert sha(reference_path) == manifest["reference_sha256"]
    scores, reference = read(scores_path), read(reference_path)
    assert set(scores) == set(reference) and len(scores) == 4
    errors = []
    for mid, values in scores.items():
        assert set(values) == set(reference[mid])
        for key, value in values.items():
            assert math.isfinite(value)
            errors.append(abs(value - reference[mid][key]))
    maximum = max(errors)
    assert len(errors) == 20 and maximum < 1e-5
    assert maximum == report["max_absolute_score_error"]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "PASS",
        "kernel": manifest["kernel"], "accepted_version": push["response"]["versionNumber"],
        "kernel_id": push["response"]["kernelId"], "push_receipt_sha256": sha(push_path),
        "script_sha256": manifest["script_sha256"], "remote_report_sha256": sha(report_path),
        "download_receipt_sha256": sha(download / "download-receipt.json"),
        "download_api_verified_version": False,
        "attribution": "Current-output API; bound by immutable accepted-v2 push, matching adapter/asset/fixture hashes and numerical parity. No later version has been pushed.",
        "molecules": 4, "formula_pairs": 5, "candidate_scores": len(errors),
        "max_absolute_score_error": maximum, "remote_python": inference["python"],
        "remote_torch": inference["torch"], "remote_rdkit": inference["rdkit"],
        "checkpoint_sha256": inference["checkpoint_sha256"],
        "competition_submission": False, "competition_score": None,
        "conclusion": "Offline Kaggle strict-EMA inference is operational. This is runtime evidence; model promotion remains a separate accuracy decision.",
    }
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, default=ROOT / "artifacts/mist2026_probe_v2_output_20261212")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/validation/mist2026_kaggle_actual_runtime_verified_20261212.json")
    args = parser.parse_args()
    audit(args.download, args.output)
