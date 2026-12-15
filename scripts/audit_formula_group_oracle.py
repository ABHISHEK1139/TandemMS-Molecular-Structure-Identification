"""Reproduce the 2026-12-12 formula-group oracle ceiling on frozen NP rankings.

This is a truth-formula diagnostic, not a learned formula model. The fixed gates
and stable partition reproduce formula_group_oracle_20261212.json. All cohorts
retain their unconditional denominators; truths absent from the first25 stay put.
The default output is exclusive and refuses to overwrite the historical result.

Follow-up decision: do not implement/download MIST-CF for this campaign. The
source-absent212/stable199 DC oracle ceilings were only +.00203/+.00216.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import rdBase

from src.inference.mist_channel import molecular_formula

TIERS = ("DC", "D1", "D2")
EXPECTED = {
    "full612": 612,
    "identity_stable580": 580,
    "no_measured_canopus_source_overlap212": 212,
    "no_measured_canopus_source_overlap_and_identity_stable199": 199,
}


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=int)
    valid = ranks > 0
    rr = np.zeros(len(ranks))
    bounded = valid & (ranks <= 25)
    rr[bounded] = 1 / ranks[bounded]
    return {
        "n": len(ranks), "MRR@25": float(rr.mean()),
        "candidate_coverage": float(valid.mean()),
        **{f"Recall@{k}": float((valid & (ranks <= k)).mean())
           for k in (1, 5, 10, 25, 100, 500)},
        "rank_distribution": dict(Counter(
            "absent" if r < 1 else str(r) if r <= 25 else "26-100" if r <= 100
            else "101-500" if r <= 500 else ">500" for r in ranks)),
    }


def distribution(values):
    values = np.asarray(values, dtype=int)
    return {
        "n": len(values),
        "histogram": dict(sorted(Counter(map(str, values)).items(), key=lambda kv: int(kv[0]))),
        "min": int(values.min()) if len(values) else None,
        "median": float(np.median(values)) if len(values) else None,
        "mean": float(values.mean()) if len(values) else None,
        "max": int(values.max()) if len(values) else None,
    }


def paired(items):
    before = np.asarray([r["baseline_rank"] for r in items])
    after = np.asarray([r["oracle_rank"] for r in items])
    br = np.where((before > 0) & (before <= 25), 1 / np.maximum(before, 1), 0)
    ar = np.where((after > 0) & (after <= 25), 1 / np.maximum(after, 1), 0)
    delta = ar - br
    rng = np.random.default_rng(20261212)
    bootstrap = np.array([
        delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(2000)
    ])
    return {
        "baseline": metrics(before), "oracle": metrics(after),
        "delta_MRR@25": float(delta.mean()),
        "paired_bootstrap_95pct_delta_MRR@25": np.quantile(bootstrap, [.025, .975]).tolist(),
        "rescues": {f"{k}->1": int(((before == k) & (after == 1)).sum()) for k in (2, 3, 4, 5)},
        "rescues_from_6_to_25_to_1": int(((before >= 6) & (before <= 25) & (after == 1)).sum()),
        "rank1_damage": int(((before == 1) & (after != 1)).sum()),
        "any_truth_rank_damage": int(((before > 0) & (after > before)).sum()),
        "rank1_gain": int((after == 1).sum() - (before == 1).sum()),
        "changed": sum(r["changed"] for r in items),
        "eligible": sum(r["eligible"] for r in items),
        "eligible_truth_in_top25": sum(r["oracle_applied"] for r in items),
        "eligible_with_multiple_formula_groups_top25": sum(
            r["eligible"] and r["candidate_formula_group_count_top25"] > 1 for r in items),
        "candidate_formula_group_counts_top25_unconditional": distribution([
            r["candidate_formula_group_count_top25"] for r in items]),
        "candidate_formula_group_counts_top25_eligible": distribution([
            r["candidate_formula_group_count_top25"] for r in items if r["eligible"]]),
        "candidate_formula_group_counts_top25_eligible_truth_in_top25": distribution([
            r["candidate_formula_group_count_top25"] for r in items if r["oracle_applied"]]),
        "truth_formula_candidates_top25_eligible_truth_in_top25": distribution([
            r["truth_formula_candidates_top25"] for r in items if r["oracle_applied"]]),
    }


def oracle_rows(baseline, spectra, absent):
    specs = {r["mid"]: r for r in spectra}
    assert len(specs) == len(spectra)
    assert all(r["adduct"] == "[M+H]+" for r in spectra)
    rows = []
    for record in baseline:
        mid = record["mid"]
        smiles, keys = record["ordered_smiles"], record["ordered_official_keys"]
        truth = record["truth_official_key14"]
        assert len(smiles) == len(keys) == len(set(keys))
        before = keys.index(truth) + 1 if truth in keys else -1
        assert before == record["baseline_rank"]
        spectrum, n_peaks = specs.get(mid), 0
        if spectrum is not None:
            mz = np.asarray(spectrum["mz"], dtype=float)
            intensity = np.asarray(spectrum["intensity"], dtype=float)
            assert mz.shape == intensity.shape
            n_peaks = int((np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)).sum())
        eligible = bool(spectrum is not None and n_peaks >= 8 and record["all_positive"]
                        and np.isfinite(record["d_max"]) and record["d_max"] < .825)
        prefix = keys[:25]
        formulas = [molecular_formula(s) for s in smiles[:25]]
        truth_formula = molecular_formula(record["truth_smiles"])
        order = list(range(len(prefix)))
        applied = eligible and 1 <= before <= 25
        if applied:
            assert truth_formula == formulas[before - 1], mid
            order = ([i for i, f in enumerate(formulas) if f == truth_formula]
                     + [i for i, f in enumerate(formulas) if f != truth_formula])
        new_prefix = [prefix[i] for i in order]
        new_formulas = [formulas[i] for i in order]
        assert set(new_prefix) == set(prefix) and len(new_prefix) == len(prefix)
        for formula in set(formulas):
            assert ([k for k, f in zip(prefix, formulas) if f == formula]
                    == [k for k, f in zip(new_prefix, new_formulas) if f == formula])
        after_keys = new_prefix + keys[25:]
        after = after_keys.index(truth) + 1 if truth in after_keys else -1
        assert before < 1 or after <= before
        assert not applied or after == sum(f == truth_formula for f in formulas[:before])
        if before < 1 or before > 25 or not eligible:
            assert new_prefix == prefix and after == before
        rows.append({
            "mid": mid, "tier": record["tier"], "truth_official_key14": truth,
            "raw_identity_changed": record["raw_identity_changed"],
            "known_alias_reference_leak": record["known_alias_reference_leak"],
            "absent_from_measured_canopus": truth in absent,
            "eligible": eligible, "valid_Hplus_peaks": n_peaks,
            "d_max": record["d_max"], "all_positive": record["all_positive"],
            "baseline_rank": before, "oracle_rank": after,
            "changed": new_prefix != prefix, "oracle_applied": applied,
            "truth_formula": truth_formula,
            "candidate_formula_group_count_top25": len(set(formulas)),
            "top25_candidates": len(prefix), "truth_formula_candidates_top25": formulas.count(truth_formula),
            "nontruth_formula_candidates_before_truth": (
                sum(f != truth_formula for f in formulas[:before - 1]) if 1 <= before <= 25 else None),
            "ordered_formula_groups_before": list(dict.fromkeys(formulas)),
            "ordered_official_keys_top25_before": prefix,
            "ordered_official_keys_top25_oracle": new_prefix,
        })
    assert len(rows) == 1836 and len({r["mid"] for r in rows}) == 1836
    assert Counter(r["tier"] for r in rows) == {"DC": 612, "D1": 612, "D2": 612}
    return rows


def cohort_summaries(rows):
    selectors = {
        "full612": lambda r: True,
        "identity_stable580": lambda r: not r["raw_identity_changed"],
        "no_measured_canopus_source_overlap212": lambda r: r["absent_from_measured_canopus"],
        "no_measured_canopus_source_overlap_and_identity_stable199": (
            lambda r: r["absent_from_measured_canopus"] and not r["raw_identity_changed"]),
    }
    cohorts = {}
    for name, select in selectors.items():
        cohorts[name] = {}
        for tier in TIERS:
            selected = [r for r in rows if r["tier"] == tier and select(r)]
            assert len(selected) == EXPECTED[name]
            cohorts[name][tier] = paired(selected)
    assert all(s["rank1_damage"] == 0 and s["any_truth_rank_damage"] == 0
               for cohort in cohorts.values() for s in cohort.values())
    return cohorts


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Exclusive output already exists: {args.output}")
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Official identity requires RDKit2026.03.3, found {rdBase.rdkitVersion}")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["rows"]
    spectra = json.loads(args.spectra.read_text(encoding="utf-8"))["specs"]
    absent = set(json.loads(args.overlap.read_text(encoding="utf-8"))["canopus_all_source_no_overlap_official_keys"])
    assert len(absent) == 212
    rows = oracle_rows(baseline, spectra, absent)
    cohorts = cohort_summaries(rows)
    headroom = cohorts["identity_stable580"]["DC"]["delta_MRR@25"]
    files = [args.baseline, args.spectra, args.overlap,
             ROOT / "scripts/evaluate_mist_np_pair.py", ROOT / "src/inference/mist_channel.py"]
    report = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": "formula_group_oracle_20261212",
        "baseline": "local legacy31feature/12rankers/2FPNet; not v158 0.524 deployment parity",
        "mechanism": "Truth molecular-formula group promoted ahead of other groups by stable partition of existing first25 only; within-formula candidate orders, candidate identities, and full tail remain fixed.",
        "deployment_gate": "all_positive AND measured richest selected [M+H]+ spectrum with >=8 finite positive m/z,intensity pairs AND finite d_max<0.825",
        "truth_scope": "Explicit oracle ceiling: truth formula read only for this diagnostic. Query absent from first25 stays unchanged. This is not an implementable predictor or measured MIST-CF score.",
        "identity": "RDKit2026.03.3 canonical-tautomer InChIKey14 frozen in baseline; candidate formulas from unmodified candidate SMILES.",
        "denominators": "Unconditional prespecified cohort per tier, including unsupported spectra, absent truths and empty windows.",
        "files": [{"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                   "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p in files],
        "cohorts": cohorts, "identity_stable580_DC_headroom": headroom,
        "stop_threshold_DC_headroom": .005,
        "decision": "STOP_FORMULA_RANKING_BRANCH" if headroom <= .005 else "FORMULA_RANKING_IMPLEMENTATION_WARRANTS_REVIEW",
        "conclusion": (
            "Oracle DC headroom on580 is at or below0.005; stop this branch without downloading a model."
            if headroom <= .005 else
            "Oracle DC headroom on580 exceeds0.005; report group counts to lead for an implementation decision. Real predictor will recover only part of this ceiling."),
        "caveats": [
            "Local legacy baseline is not v158; no leaderboard forecast.",
            "Legacy maximum4 spectrum selection uses labeled structure mass agreement.",
            "DC removes raw truths deterministically and does not measure hidden-test coverage.",
            "D1 contains query library evidence.",
            "580 excludes raw-identity changes but is not a complete canonical reference audit.",
            "212/199 measured-source absence does not certify absence from synthetic pretraining.",
            "An oracle can expose potential gains but does not establish learned formula ranking accuracy or rule compliance of any future model.",
        ],
        "kernel_version": None, "submission_ref": None, "kaggle_score": None, "rows": rows,
    }
    # No directory creation or replacement: the only mutation is one exclusive result.
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({
        "decision": report["decision"], "identity_stable580_DC_headroom": headroom,
        "summary": {name: {tier: {
            "n": s["baseline"]["n"], "baseline_MRR@25": s["baseline"]["MRR@25"],
            "oracle_MRR@25": s["oracle"]["MRR@25"], "headroom": s["delta_MRR@25"],
            "rescues": s["rescues"], "rank1_damage": s["rank1_damage"],
            "eligible": s["eligible"], "changed": s["changed"],
            "group_counts_eligible": s["candidate_formula_group_counts_top25_eligible"],
        } for tier, s in cohort.items()} for name, cohort in cohorts.items()},
        "output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/mist_np_gate_20261212/baseline_rows.json")
    parser.add_argument("--spectra", type=Path, default=ROOT / "artifacts/mist_np_gate_20261212/mist_inputs_unordered.json")
    parser.add_argument("--overlap", type=Path, default=ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/validation/formula_group_oracle_20261212.json",
                        help="New exclusive result path; an existing file is never overwritten")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
