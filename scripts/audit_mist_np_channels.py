"""Audit standalone legacy/modern MIST on one frozen NP candidate plan.

This is channel-only ranking evidence, separate from the DC/D1 fusion gate.
Existing official identities and primary-query flags are authoritative; no
chemistry, inference, truth-formula conditioning, or candidate injection occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("DC", "D1", "D2")
KEY = re.compile(r"[A-Z]{14}\Z")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys)


def worst_rank(values, truth):
    if truth not in values:
        return -1
    target = values[truth]
    # Every exactly tied alternative precedes truth. No optimistic tie-breaking.
    return sum(value >= target for value in values.values())


def rr(rank):
    return 1.0 / rank if 1 <= rank <= 25 else 0.0


def metrics(rows, model):
    ranks = [row["ranks"][model] for row in rows]
    n = len(rows)
    if not n:
        raise ValueError("Empty requested sensitivity cohort")
    result = {
        "n": n,
        "MRR@25": math.fsum(rr(rank) for rank in ranks) / n,
        "candidate_coverage": sum(row["truth_in_scoreable_plan"] for row in rows) / n,
        "candidate_coverage_definition": "truth in shared scoreable canonical plan; unsupported/empty inputs have no plan and zero credit",
        "prediction_coverage": sum(bool(row["n_scored_candidates"]) for row in rows) / n,
        "unsupported_protonated_input": sum(not row["mist_supported"] for row in rows),
        "empty_raw_candidate_windows": sum(row["n_candidates_raw"] == 0 for row in rows),
        "supported_without_scoreable_plan": sum(row["mist_supported"] and not row["n_scored_candidates"] for row in rows),
        "truth_present_count": sum(row["truth_in_scoreable_plan"] for row in rows),
        "truth_with_score_ties": sum(row["truth_tie_sizes"][model] > 1 for row in rows),
        "rank_distribution": dict(Counter(
            "unscored_input" if not row["n_scored_candidates"] else
            "truth_absent" if rank < 1 else "1" if rank == 1 else "2-5" if rank <= 5 else
            "6-25" if rank <= 25 else "26-100" if rank <= 100 else
            "101-500" if rank <= 500 else ">500"
            for row, rank in zip(rows, ranks))),
    }
    for k in (1, 5, 10, 25, 100, 500):
        result[f"Recall@{k}"] = sum(1 <= rank <= k for rank in ranks) / n
    return result


def compare(rows):
    old = [row["ranks"]["legacy_ft"] for row in rows]
    new = [row["ranks"]["modern_canopus_aug"] for row in rows]
    model_metrics = {model: metrics(rows, model) for model in ("legacy_ft", "modern_canopus_aug")}
    return {
        **model_metrics,
        "modern_minus_legacy_MRR@25": model_metrics["modern_canopus_aug"]["MRR@25"] - model_metrics["legacy_ft"]["MRR@25"],
        "rescues": {f"{rank}->1": sum(a == rank and b == 1 for a, b in zip(old, new)) for rank in (2, 3, 4, 5)},
        "rank1_damage": sum(a == 1 and b != 1 for a, b in zip(old, new)),
        "reciprocal_rank_improved": sum(rr(b) > rr(a) for a, b in zip(old, new)),
        "reciprocal_rank_worsened": sum(rr(b) < rr(a) for a, b in zip(old, new)),
        "reciprocal_rank_unchanged": sum(rr(b) == rr(a) for a, b in zip(old, new)),
    }


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Immutable experiment already exists: {args.output}")
    paths = {
        "truth_with_identity_flags": args.truth,
        "primary_queries": args.primary,
        "candidate_plan": args.plan,
        "candidate_formula_labels": args.labels,
        "legacy_scores": args.legacy_scores,
        "modern_scores": args.modern_scores,
        "legacy_inference_audit": args.legacy_audit,
        "modern_score_audit": args.modern_audit,
        "modern_inference_report": args.modern_scores.parent / "inference.json",
        "canopus_overlap_audit": args.overlap,
        "legacy_checkpoint": ROOT / "artifacts/kaggle_dataset_mist/mist_ft_best.ckpt",
        "modern_checkpoint": ROOT / "assets/mist2026/mist_canopus_aug.ckpt",
        "legacy_runtime_source": ROOT / "src/inference/mist_channel.py",
        "modern_adapter_source": ROOT / "scripts/experiment_mist2026.py",
        "evaluation_script": Path(__file__).resolve(),
    }
    hashes = {name: {"path": str(path.resolve()), "sha256": sha256(path)} for name, path in paths.items()}
    primary_all = read_json(args.primary)["rows"]
    primary = [row for row in primary_all if row["included_in_primary_metrics"]]
    by_raw = {row["raw_key14"]: row for row in primary}
    if len(primary) != 612 or len(by_raw) != 612 or len({r["official_key14"] for r in primary}) != 612:
        raise ValueError("Primary selection must contain exactly612unique official identities")
    truth = read_json(args.truth)["rows"]
    if len(truth) != 612 * len(TIERS) or len({row["mid"] for row in truth}) != len(truth):
        raise ValueError("Truth must have exactly one row per primary identity and tier")
    for tier in TIERS:
        group = [row for row in truth if row["tier"] == tier]
        if len(group) != 612 or {row["raw_truth_key14"] for row in group} != set(by_raw):
            raise ValueError(f"Primary representatives differ in tier {tier}")
    for row in truth:
        source = by_raw[row["raw_truth_key14"]]
        if row["mid"] != f"{row['raw_truth_key14']}_{row['tier']}" or row["truth_official_key14"] != source["official_key14"]:
            raise ValueError(f"Truth/primary identity disagreement: {row['mid']}")
        for flag in ("raw_identity_changed", "mist_supported", "known_alias_reference_leak"):
            if row[flag] != source[flag]:
                raise ValueError(f"Truth/primary flag disagreement: {row['mid']} {flag}")
    plan_list = read_json(args.plan)
    plan = {record["mid"]: record for record in plan_list}
    truth_by_mid = {row["mid"]: row for row in truth}
    if len(plan) != len(plan_list) or not set(plan) <= set(truth_by_mid):
        raise ValueError("Candidate plan has duplicate or nonprimary molecule records")
    names = {}
    for mid, record in plan.items():
        if not truth_by_mid[mid]["mist_supported"]:
            raise ValueError(f"Plan unexpectedly scores unsupported query: {mid}")
        flat = [key for keys in record["by_formula"].values() for key in keys]
        if len(flat) != len(set(flat)) or set(flat) != set(record["smiles_by_key"]) or any(not KEY.fullmatch(key) for key in flat):
            raise ValueError(f"Malformed canonical candidate set: {mid}")
        if set(record["by_formula"]) != set(record["prediction_name"]):
            raise ValueError(f"Missing formula-conditioned prediction name: {mid}")
        for formula, name in record["prediction_name"].items():
            if name in names:
                raise ValueError(f"Duplicate formula-prediction name: {name}")
            names[name] = formula
    with args.labels.open(encoding="utf-8", newline="") as handle:
        labels = list(csv.DictReader(handle, delimiter="\t"))
    if len(labels) != len(names) or {r["spec"]: r["formula"] for r in labels} != names:
        raise ValueError("Labels disagree with frozen candidate-derived formulas")
    models = {"legacy_ft": read_json(args.legacy_scores), "modern_canopus_aug": read_json(args.modern_scores)}
    for model, scores in models.items():
        if set(scores) != set(plan):
            raise ValueError(f"{model} does not score exactly the shared active plan")
        for mid, values in scores.items():
            if set(values) != set(plan[mid]["smiles_by_key"]):
                raise ValueError(f"{model} candidate key set differs at {mid}")
            if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values()):
                raise ValueError(f"{model} has nonfinite candidate scores at {mid}")
    modern_audit = read_json(args.modern_audit)
    if modern_audit["candidate_plan_sha256"] != hashes["candidate_plan"]["sha256"] or modern_audit["scores_sha256"] != hashes["modern_scores"]["sha256"]:
        raise ValueError("Modern audit hashes do not match current frozen inputs")
    legacy_audit = read_json(args.legacy_audit)
    if legacy_audit["checkpoint_sha256"] != hashes["legacy_checkpoint"]["sha256"]:
        raise ValueError("Legacy inference checkpoint audit mismatch")
    modern_inference = read_json(paths["modern_inference_report"])
    if modern_inference["checkpoint_sha256"] != hashes["modern_checkpoint"]["sha256"] or modern_inference["formula_source"] != "candidate_pool":
        raise ValueError("Modern inference provenance mismatch")
    overlap = read_json(args.overlap)
    absent = set(overlap["canopus_all_source_no_overlap_official_keys"])
    if len(absent) != 212 or not absent <= {row["official_key14"] for row in primary}:
        raise ValueError("Measured-source absent cohort must have212primary official identities")
    rows = []
    for item in truth:
        mid, identity = item["mid"], item["truth_official_key14"]
        values = {model: scores.get(mid, {}) for model, scores in models.items()}
        count = len(values["legacy_ft"])
        row = {"mid": mid, "tier": item["tier"], "truth_official_key14": identity,
               "raw_truth_key14": item["raw_truth_key14"], "mist_supported": item["mist_supported"],
               "raw_identity_changed": item["raw_identity_changed"],
               "known_alias_reference_leak": item["known_alias_reference_leak"],
               "absent_from_all_measured_canopus_source": identity in absent,
               "n_candidates_raw": item["n_candidates_raw"], "n_scored_candidates": count,
               "truth_in_scoreable_plan": identity in values["legacy_ft"],
               "ranks": {model: worst_rank(scores, identity) for model, scores in values.items()},
               "truth_tie_sizes": {model: sum(v == scores[identity] for v in scores.values()) if identity in scores else 0 for model, scores in values.items()}}
        rows.append(row)
    predicates = {
        "full612": lambda row: True,
        "identity_stable580": lambda row: not row["raw_identity_changed"],
        "absent_from_all_measured_canopus212": lambda row: row["absent_from_all_measured_canopus_source"],
        "identity_stable_and_absent_measured_canopus": lambda row: not row["raw_identity_changed"] and row["absent_from_all_measured_canopus_source"],
    }
    by_slice = {name: {tier: compare([row for row in rows if row["tier"] == tier and predicate(row)]) for tier in TIERS}
                for name, predicate in predicates.items()}
    if any(by_slice["identity_stable580"][tier]["legacy_ft"]["n"] != 580 for tier in TIERS):
        raise ValueError("Identity-stable primary cohort differs from580")
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "legacy domain-fine-tuned MIST standalone cosine ranking",
        "change": "official modern CANOPUS augmented EMA standalone cosine ranking; same candidate plan",
        "evaluation_kind": "standalone mechanism diagnostic; not the paired fixed-fusion DC/D1 promotion gate",
        "identity": "root's RDKit2026.03.3 tautomer-canonical InChIKey14 plan and truth; not re-enumerated",
        "ranking": "descending cosine of formula-conditioned predicted fingerprint and candidate Morgan4096; exact ties use worst possible rank",
        "formula_provenance": "candidate-derived formulas only; this evaluator reads no truth_formula or truth_smiles fields",
        "denominator": "every primary official NP identity per tier, including unsupported, empty and absent truth as zero reciprocal rank",
        "hashes": hashes,
        "validation": {"primary_official_identities": 612, "excluded_nonprimary_raw_alias_queries": len(primary_all) - len(primary),
                       "truth_tier_rows": len(truth), "active_plan_records": len(plan),
                       "formula_pairs": len(names), "candidate_scores_per_model": sum(len(s) for s in models["legacy_ft"].values()),
                       "same_mid_and_candidate_key_sets_both_models": True,
                       "strict_primary_join_and_label_formula_checks": True},
        "by_slice": by_slice,
        "pretrained_overlap": {"modern_measured_compact_training_overlap": overlap["measured_train_overlap_structures"],
                               "modern_any_measured_source_overlap": overlap["canopus_all_source_overlap_structures"],
                               "synthetic_training_overlap": "unmeasured for both modern and legacy augmented pretraining",
                               "exact_checkpoint_manifest": overlap["training_membership_limitation"]},
        "caveats": ["Absence from released measured CANOPUS labels does not establish synthetic-training disjointness.",
                    "Identity-stable sensitivity excludes raw-vs-official changed truth identities; full reference canonical identity audit is not claimed.",
                    "DC truth deletion manufactures a coverage ceiling; channel results cannot be extrapolated to the hidden competition.",
                    "D1 and D2 MIST standalone scores use the same spectra and pool when truth retained; their equality is expected.",
                    "Scoreable candidate coverage excludes unsupported inputs/formulas; this is not full raw-pool canonical coverage.",
                    "The domain-shift comparison uses candidate-derived formula conditioning unlike earlier oracle-formula diagnostics.",
                    "No fusion weights, thresholds, candidate windows, or training parameters were selected from these metrics."],
        "kernel_version": None, "submission_ref": None, "kaggle_score": None,
        "conclusion": "Standalone channel results quantify candidate-plan ordering and coverage; fixed-fusion DC/D1 comparison remains the promotion decision.",
        "decision": "KEEP diagnostic evidence; NO PROMOTION from standalone model metrics",
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({"output": str(args.output), "validation": report["validation"], "by_slice": by_slice}, indent=2), flush=True)


def main():
    cohort = ROOT / "artifacts/mist_np_gate_20261212"
    modern = ROOT / "artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, default=cohort / "truth_with_identity_flags.json")
    parser.add_argument("--primary", type=Path, default=cohort / "primary_queries.json")
    parser.add_argument("--plan", type=Path, default=cohort / "inference/candidate_plan.json")
    parser.add_argument("--labels", type=Path, default=cohort / "inference/multi_labels.tsv")
    parser.add_argument("--legacy-scores", type=Path, default=cohort / "inference/scores.json")
    parser.add_argument("--legacy-audit", type=Path, default=cohort / "inference/audit.json")
    parser.add_argument("--modern-scores", type=Path, default=modern / "scores.json")
    parser.add_argument("--modern-audit", type=Path, default=modern / "score_audit.json")
    parser.add_argument("--overlap", type=Path, default=ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/validation/mist2026_20261212_np_standalone_channels.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
