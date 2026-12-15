"""Isolated MSG v2 standalone and independent cosine/exact RRF verification.

Reuses frozen generic cohort, metric and rational-RRF helpers in memory; never
edits the closed projection audit, a checkpoint, scores, or paired receipts.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path
import math
import time

import numpy as np
from rdkit import Chem, DataStructs, rdBase
import audit_mist2026_projection as generic

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212"
PAIRED = ROOT / "artifacts/validation/mist2026_msg_np_gate_decision_20261212.json"
MODEL = "modern_msg_noaug"
CHECKPOINT_SHA = "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447"
SCORES_SHA = "43a32ae5e2004866d86653a4427174533fdd1e1bb7178bb7633df23480d81294"
LIMIT = "CANOPUS absence cohorts do not establish MSG absence. MSG-specific measured source overlap is reported separately; noaug excludes synthetic training, not peak/intensity regularization."


def main():
    started = time.monotonic()
    assert rdBase.rdkitVersion == "2026.03.3"
    for filename in ("standalone.json", "independent_verification.json"):
        if (FOLDER / filename).exists():
            raise FileExistsError(FOLDER / filename)
    generic.MODEL = MODEL  # Runtime parameter for generic helpers; source untouched.
    plan, primary, truth, absent = generic.cohort()
    models, paths = generic.references(FOLDER)
    inference = generic.load(FOLDER / "inference.json")
    assert inference["checkpoint_sha256"] == CHECKPOINT_SHA == generic.sha(Path(inference["checkpoint"]))
    assert inference["checkpoint_dataset"] == "msg_all" and inference["checkpoint_step"] == 12000
    assert inference["checkpoint_state"] == "ema_model"
    assert inference["candidate_plan_sha256"] == generic.PLAN_HASH
    assert inference["requested_pairs"] == inference["predicted_pairs"] == 6282
    assert not inference["rejected_inputs"]
    assert generic.sha(FOLDER / "scores.json") == SCORES_SHA
    by_mid = {row["mid"]: row for row in plan}
    for name, mapping in models.items():
        assert set(mapping) == set(by_mid), name
        for mid, values in mapping.items():
            assert set(values) == set(by_mid[mid]["smiles_by_key"]), (name, mid)
            assert all(math.isfinite(v) for v in values.values())
    rows = []
    for item in truth:
        key, mid = item["truth_official_key14"], item["mid"]
        values = {name: mapping.get(mid, {}) for name, mapping in models.items()}
        rows.append({
            **{field: item[field] for field in ("mid", "tier", "truth_official_key14", "raw_truth_key14", "mist_supported", "raw_identity_changed", "known_alias_reference_leak", "n_candidates_raw")},
            "absent_from_all_measured_canopus_source": key in absent,
            "n_scored_candidates": len(values[MODEL]), "truth_in_scoreable_plan": key in values[MODEL],
            "ranks": {name: generic.shared_standalone.worst_rank(value, key) for name, value in values.items()},
            "truth_tie_sizes": {name: sum(v == value[key] for v in value.values()) if key in value else 0 for name, value in values.items()},
        })
    groups = {}
    metric_groups = rank_checks = 0
    errors = []
    for row in rows:
        key, mid = row["truth_official_key14"], row["mid"]
        for name, mapping in models.items():
            values = mapping.get(mid, {})
            ordered = sorted(values.values(), reverse=True)
            rank = ordered.index(values[key]) + ordered.count(values[key]) if key in values else -1
            assert row["ranks"][name] == rank
            rank_checks += 1
    for cohort_name, (expected_n, predicate) in generic.slices().items():
        groups[cohort_name] = {}
        for tier in generic.TIERS:
            subset = [r for r in rows if r["tier"] == tier and predicate(r)]
            assert len(subset) == expected_n
            metrics = {name: generic.shared_standalone.metrics(subset, name) for name in models}
            for name, result in metrics.items():
                exact = generic.exact_metrics([r["ranks"][name] for r in subset])
                for field, value in exact.items():
                    generic.check_number(result[field], value, errors)
                metric_groups += 1
            comparisons = {}
            for reference in models.keys() - {MODEL}:
                before = [r["ranks"][reference] for r in subset]
                after = [r["ranks"][MODEL] for r in subset]
                delta = metrics[MODEL]["MRR@25"] - metrics[reference]["MRR@25"]
                exact_delta = float(sum((generic.rr(y) - generic.rr(x) for x, y in zip(before, after)), Fraction(0)) / len(subset))
                generic.check_number(delta, exact_delta, errors)
                comparisons[reference] = {"delta_MRR@25": delta, "rescues": {f"{k}->1": sum(a == k and b == 1 for a, b in zip(before, after)) for k in (2, 3, 4, 5)}, "rank1_damage": sum(a == 1 and b != 1 for a, b in zip(before, after))}
            groups[cohort_name][tier] = {"models": metrics, "msg_vs_reference": comparisons}
    report = {"created_utc": generic.now(), "model_id": MODEL, "evaluation_kind": "standalone diagnostic; not promotion or Kaggle evidence", "ranking": "descending cosine; worst exact ties", "denominator": "all primary identities including unsupported and absent truth zeros", "formula_source": "candidate_pool", "candidate_plan_sha256": generic.PLAN_HASH, "scores_sha256": SCORES_SHA, "source_limit": LIMIT, "model_score_sources": {name: {"path": str(path), "sha256": generic.sha(path)} for name, path in paths.items()}, "evaluation_source_sha256": generic.sha(__file__), "by_slice": groups, "rows": rows}
    generic.save(FOLDER / "standalone.json", report)
    predictions = np.load(FOLDER / "predictions.npz", allow_pickle=False)
    names = predictions["names"].tolist()
    probabilities = predictions["preds"]
    assert probabilities.shape == (6282, 4096) and probabilities.dtype == np.float32
    assert len(set(names)) == 6282 and np.isfinite(probabilities).all()
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    index = {name: i for i, name in enumerate(names)}
    assert set(index) == {name for r in plan for name in r["prediction_name"].values()}
    fingerprints = {}
    for row in plan:
        for literal in row["smiles_by_key"].values():
            if literal not in fingerprints:
                molecule = Chem.MolFromSmiles(literal)
                if molecule is None:
                    raise ValueError(literal)
                bits = np.zeros(4096, dtype=np.uint8)
                DataStructs.ConvertToNumpyArray(generic.FPGEN.GetFingerprint(molecule), bits)
                assert bits.sum() > 0
                fingerprints[literal] = bits
    score_checks = 0
    max_cosine_error = 0.0
    for row in plan:
        for formula, keys in row["by_formula"].items():
            predicted = probabilities[index[row["prediction_name"][formula]]].astype(np.float64)
            candidates = np.stack([fingerprints[row["smiles_by_key"][key]] for key in keys]).astype(np.float64)
            norms = np.linalg.norm(candidates, axis=1) * np.linalg.norm(predicted)
            assert (norms > 1e-12).all()
            reconstructed = (candidates @ predicted) / norms
            saved = np.asarray([models[MODEL][row["mid"]][key] for key in keys])
            error = float(np.max(np.abs(reconstructed - saved)))
            assert error < 3e-7, (row["mid"], error)
            max_cosine_error = max(max_cosine_error, error)
            score_checks += len(keys)
    assert score_checks == 98624 and len(fingerprints) == 31435
    paired = generic.verify_paired(FOLDER, PAIRED, models[MODEL], errors)
    files = [Path(__file__), ROOT / "scripts/audit_mist2026_projection.py", ROOT / "scripts/audit_mist_np_channels.py", FOLDER / "scores.json", FOLDER / "predictions.npz", FOLDER / "inference.json", FOLDER / "standalone.json", PAIRED]
    verification = {"created_utc": generic.now(), "all_checks_passed": True, "model_id": MODEL, "method": "Independent literal Morgan4096 and float64 cosine; sorted worst-tie standalone ranks; exact Fraction MRR and rational RRF60/eligibility/formula slots/bootstrap", "formula_pairs": 6282, "candidate_literal_fingerprints": len(fingerprints), "score_checks": score_checks, "max_float64_cosine_score_error": max_cosine_error, "standalone_rank_checks": rank_checks, "standalone_metric_groups": metric_groups, **paired, "max_metric_error": max(errors, default=0), "source_limit": LIMIT, "files": {str(path): {"sha256": generic.sha(path), "bytes": path.stat().st_size} for path in files}, "seconds": time.monotonic() - started}
    generic.save(FOLDER / "independent_verification.json", verification)
    print({key: value for key, value in verification.items() if key != "files"}, flush=True)
    print({name: {tier: value["models"][MODEL]["MRR@25"] for tier, value in tiers.items()} for name, tiers in groups.items()}, flush=True)


if __name__ == "__main__":
    main()
