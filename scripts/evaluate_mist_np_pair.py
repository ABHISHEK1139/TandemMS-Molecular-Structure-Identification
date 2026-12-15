"""Score one fixed MIST mechanism against frozen per-molecule NP rankings."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.inference.mist_channel import molecular_formula, official_key14, rerank_same_formula


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=int)
    valid = ranks > 0
    rr = np.zeros(len(ranks), dtype=float)
    eligible = valid & (ranks <= 25)
    rr[eligible] = 1 / ranks[eligible]
    result = {"n": len(ranks), "MRR@25": float(rr.mean()), "candidate_coverage": float(valid.mean())}
    result.update({f"Recall@{k}": float((valid & (ranks <= k)).mean()) for k in (1, 5, 10, 25, 100, 500)})
    result["rank_distribution"] = dict(Counter(
        "absent" if r <= 0 else "1" if r == 1 else "2-5" if r <= 5 else "6-25" if r <= 25 else
        "26-100" if r <= 100 else "101-500" if r <= 500 else ">500" for r in ranks))
    return result


def rank_of(smiles, truth):
    keys = [official_key14(s) for s in smiles]
    return keys.index(truth) + 1 if truth in keys else -1


def paired(rows):
    b = np.asarray([r["baseline_rank"] for r in rows])
    a = np.asarray([r["mist_rank"] for r in rows])
    result = {"baseline": metrics(b), "mist": metrics(a),
              "rescues": {f"{k}->1": int(((b == k) & (a == 1)).sum()) for k in (2, 3, 4, 5)},
              "rank1_damage": int(((b == 1) & (a != 1)).sum()),
              "changed": sum(r["changed"] for r in rows), "eligible": sum(r["eligible"] for r in rows)}
    result["delta_MRR@25"] = result["mist"]["MRR@25"] - result["baseline"]["MRR@25"]
    base_rr = np.where((b > 0) & (b <= 25), 1 / np.maximum(b, 1), 0)
    new_rr = np.where((a > 0) & (a <= 25), 1 / np.maximum(a, 1), 0)
    delta = new_rr - base_rr
    rng = np.random.default_rng(20261212)
    bootstrap = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(2000)])
    result["paired_bootstrap_95pct_delta_MRR@25"] = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    return result


def projection_provenance(args, scores):
    if args.model != "modern_canopus_frozen_projection":
        return None
    folder = args.projection_artifacts
    if folder is None:
        raise ValueError("Projection evaluation requires --projection-artifacts")
    paths = {name: folder / filename for name, filename in {
        "head": "head.pt", "training": "training.json", "prepared": "prepared.json",
        "encoding": "encoding.json", "inference": "inference.json",
        "representations": "representations.json", "encoded": "encoded.npz",
    }.items()}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    records = {name: json.loads(paths[name].read_text(encoding="utf-8"))
               for name in ("training", "prepared", "encoding", "inference")}
    training, prepared, encoding, inference = [records[k] for k in ("training", "prepared", "encoding", "inference")]
    assert training["head_sha256"] == hashes["head"] == inference["projection_head_sha256"]
    assert inference["scores_sha256"] == hashlib.sha256(args.scores.read_bytes()).hexdigest()
    assert prepared["hashes"]["representations"] == hashes["representations"]
    assert encoding["prepared_sha256"] == hashes["prepared"] and encoding["encoded_sha256"] == hashes["encoded"]
    assert encoding["encoder_frozen"] and encoding["encoder_eval"]
    assert training["selection_used_NP"] is False and training["seed"] == 20261212
    assert prepared["identity_intersection"] == 0
    assert inference["checkpoint_sha256"] == encoding["checkpoint_sha256"] == "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"
    assert inference["formula_source"] == "candidate_pool"
    assert inference["candidate_plan_sha256"] == "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
    assert inference["h0_shape"] == [6282, 1024]
    assert training["source_sha256"] == hashlib.sha256((folder / "executed_train.py").read_bytes()).hexdigest()
    assert inference["export_source_sha256"] == hashlib.sha256((folder / "executed_export.py").read_bytes()).hexdigest()
    assert training["parameter_count"] == 4195328 and training["batch_size"] == 64
    assert training["lr"] == .001 and training["temperature"] == .07 and training["max_epochs"] == 20
    plan = json.loads((args.cohort / "inference/candidate_plan.json").read_text(encoding="utf-8"))
    assert len(scores) == len(plan) == 1619
    assert set(scores) == {row["mid"] for row in plan}
    for row in plan:
        assert set(scores[row["mid"]]) == set(row["smiles_by_key"])
        assert all(np.isfinite(value) for value in scores[row["mid"]].values())
    assert sum(map(len, scores.values())) == 98624
    return {"paths": {k: str(v.resolve()) for k, v in paths.items()}, "sha256": hashes,
            "train_validation_summary": prepared["summary"], "best_epoch": training["best_epoch"],
            "selection_used_NP": False, "pretraining_limitation": prepared["pretraining_limitation"]}


def run(args):
    baseline_path = args.cohort / "baseline_rows.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if isinstance(baseline, dict):
        baseline = baseline["rows"]
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    projection = projection_provenance(args, scores)
    inputs = json.loads((args.cohort / "mist_inputs_unordered.json").read_text(encoding="utf-8"))
    specs = {r["mid"]: r for r in inputs["specs"]}
    overlap = json.loads(args.overlap.read_text(encoding="utf-8")) if args.overlap else None
    absent_from_measured = set(overlap["canopus_all_source_no_overlap_official_keys"]) if overlap else None
    rows = []
    for record in baseline:
        mid = record["mid"]
        original = record["ordered_smiles"][:25]
        spectrum = specs.get(mid)
        eligible = False
        if spectrum is not None:
            mz = np.asarray(spectrum["mz"], dtype=float)
            intensity = np.asarray(spectrum["intensity"], dtype=float)
            eligible = (np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)).sum() >= 8
        if "all_positive" not in record:
            raise ValueError(f"Missing explicit all-positive gate evidence: {mid}")
        eligible = bool(eligible and record["d_max"] < 0.825 and record["all_positive"])
        signal = scores.get(mid, {}) if eligible else {}
        candidate = rerank_same_formula(original, signal, record["d_max"],
                                        candidate_keys=record["ordered_official_keys"][:25])
        assert set(candidate) == set(original) and len(candidate) == len(original)
        assert [molecular_formula(s) for s in original] == [molecular_formula(s) for s in candidate]
        # Recall@100/500 is evaluated on the original full ranking with the same
        # first-25 slots permuted; ranks beyond 25 cannot change in deployment.
        full_candidate = candidate + record["ordered_smiles"][25:]
        truth = record["truth_official_key14"]
        original_keys = record["ordered_official_keys"]
        if len(original_keys) != len(record["ordered_smiles"]):
            raise ValueError(f"Frozen identity and candidate counts differ: {mid}")
        keys_by_smiles = dict(zip(record["ordered_smiles"], original_keys))
        before = original_keys.index(truth) + 1 if truth in original_keys else -1
        after_keys = [keys_by_smiles[s] for s in full_candidate]
        after = after_keys.index(truth) + 1 if truth in after_keys else -1
        assert before == record["baseline_rank"], mid
        rows.append(dict(mid=mid, tier=record["tier"], eligible=eligible,
                         truth_official_key14=truth,
                         official_alias_query=record["official_alias_query"],
                         baseline_rank=before, mist_rank=after,
                         raw_identity_changed=record["raw_identity_changed"],
                         known_alias_reference_leak=record["known_alias_reference_leak"],
                         absent_from_measured_canopus=truth in absent_from_measured if absent_from_measured is not None else None,
                         changed=candidate != original, all_positive=record["all_positive"]))
    by_tier = {tier: paired([r for r in rows if r["tier"] == tier]) for tier in ("DC", "D1", "D2")}
    clean = {tier: paired([r for r in rows if r["tier"] == tier and not r["official_alias_query"]]) for tier in ("DC", "D1", "D2")}
    identity_stable = {tier: paired([r for r in rows if r["tier"] == tier and not r["raw_identity_changed"]]) for tier in ("DC", "D1", "D2")}
    screens = [by_tier, clean, identity_stable]
    measured_absent = measured_absent_stable = None
    if absent_from_measured is not None:
        measured_absent = {tier: paired([r for r in rows if r["tier"] == tier and r["absent_from_measured_canopus"]]) for tier in ("DC", "D1", "D2")}
        measured_absent_stable = {tier: paired([r for r in rows if r["tier"] == tier and r["absent_from_measured_canopus"] and not r["raw_identity_changed"]]) for tier in ("DC", "D1", "D2")}
        screens.extend([measured_absent, measured_absent_stable])
    dc_improved = all(result["DC"]["delta_MRR@25"] > 0 for result in screens)
    d1_nonregression = all(result["D1"]["delta_MRR@25"] >= -1e-12 for result in screens)
    decision = "KEEP" if dc_improved and d1_nonregression else "REJECT"
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "baseline": "local legacy 31-feature/12 rankers/2 FPNet, not v158",
              "change": "Equal RRF k60, same-formula first25 slots, library_max<.825, measured protonated spectrum>=8peaks",
              "formula_provenance": "candidate structures only; no truth formula supplied to MIST",
              "identity": "RDKit2026.03.3 canonical tautomer InChIKey14", "denominator": "all612 official NP identities per tier",
              "model_id": args.model,
              "method_id": "same_formula_rrf60_top25_lib0825_pos_hplus8_v1",
              "runtime_source_sha256": hashlib.sha256((ROOT / "src/inference/mist_channel.py").read_bytes()).hexdigest(),
              "scores_path": str(args.scores.resolve()),
              "checkpoint_sha256": hashlib.sha256({
                  "legacy_ft": ROOT / "artifacts/kaggle_dataset_mist/mist_ft_best.ckpt",
                  "modern_canopus_aug": ROOT / "assets/mist2026/mist_canopus_aug.ckpt",
                  "modern_canopus_frozen_projection": ROOT / "assets/mist2026/mist_canopus_aug.ckpt",
                  "modern_msg_noaug": ROOT / "artifacts/external_models/mist2026/mist_msg_noaug.ckpt",
              }[args.model].read_bytes()).hexdigest(),
              "projection_provenance": projection,
              "scores_sha256": hashlib.sha256(args.scores.read_bytes()).hexdigest(),
              "baseline_rows_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
              "by_tier": by_tier, "excluding_tautomer_alias_query": clean,
              "identity_stable_sensitivity": identity_stable,
              "no_measured_canopus_source_overlap": measured_absent,
              "no_measured_canopus_source_overlap_and_identity_stable": measured_absent_stable,
              "overlap_report_sha256": hashlib.sha256(args.overlap.read_bytes()).hexdigest() if args.overlap else None,
              "measured_source_slice_limit": "Absence from all measured CANOPUS source labels does not establish synthetic-training disjointness or exact checkpoint training membership.",
              "identity_stable_limit": "Excludes raw-vs-official changed queries; this is not a complete reference canonical-identity audit.",
              "dc_improved": bool(dc_improved), "d1_nonregression": bool(d1_nonregression), "decision": decision,
              "caveats": ["Legacy baseline spectrum selection uses labeled mass agreement; not deployment parity.",
                          "DC coverage is manufactured by dropping52.8% of raw truths.",
                          "D1 includes query library evidence.", "Pretrained legacy MIST structure overlap not fully audited.",
                          "Full0.524 deployed-stack complementarity is unmeasured; a KEEP is a mechanism-screen result.",
                          "No Kaggle score forecast is supported by this evaluation."],
              "kernel_version": None, "submission_ref": None, "kaggle_score": None,
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROOT / "artifacts/mist_np_gate_20261212")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("legacy_ft", "modern_canopus_aug", "modern_msg_noaug", "modern_canopus_frozen_projection"), required=True)
    parser.add_argument("--projection-artifacts", type=Path, help="Required for the frozen projection experiment; binds trained head, source representations and encoded rows")
    parser.add_argument("--overlap", type=Path, help="Measured CANOPUS source overlap audit; required for a modern model promotion screen")
    args = parser.parse_args()
    if args.model.startswith("modern_") and args.overlap is None:
        parser.error("Modern model evaluation requires --overlap to report the measured-source sensitivity")
    run(args)


if __name__ == "__main__":
    main()
