"""Apply the audited MIST channel after the frozen v158 notebook finishes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

# This file is materialized alongside the authoritative module in Kaggle.
try:
    from mist_channel import compute_mist_scores, molecular_formula, rerank_same_formula
except ModuleNotFoundError:
    from src.inference.mist_channel import compute_mist_scores, molecular_formula, rerank_same_formula


def run(competition, work, dataset, apply=False, expected_assets=None, max_library=0.825,
        model="legacy_ft"):
    start = time.monotonic()
    competition, work, dataset = Path(competition), Path(work), Path(dataset)
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"Scorer requires RDKit 2026.03.3, found {rdBase.rdkitVersion}")
    for name, digest in (expected_assets or {}).items():
        actual = hashlib.sha256((dataset / name).read_bytes()).hexdigest()
        if actual != digest:
            raise RuntimeError(f"Attached MIST asset differs from validated version: {name}")
    baseline = work / "submission.csv"
    frame = pd.read_csv(baseline, dtype=str, keep_default_na=False)
    if frame.columns.tolist() != ["molecule_id", "smiles"] or not frame.molecule_id.is_unique:
        raise ValueError("Invalid baseline submission schema")
    query = pd.read_parquet(competition / "test.parquet")
    query["molecule_id"] = query.molecule_id.astype(str)
    evidence = pd.read_parquet(work / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max", "processed"])
    evidence["molecule_id"] = evidence.molecule_id.astype(str)
    library = evidence.groupby("molecule_id").library_max.max().to_dict()
    processed = evidence.groupby("molecule_id").processed.any().to_dict()
    groups = dict(tuple(query.groupby("molecule_id", sort=False)))
    spectra, candidates = [], []
    selection = []
    # Fixed model domain and confidence gates. No hidden-test formula or truth is available.
    for mid, text in frame.itertuples(index=False):
        original = text.split(";")
        if not 1 <= len(original) <= 25 or len(set(original)) != len(original):
            raise ValueError(f"Invalid baseline candidate list: {mid}")
        lm = library.get(mid)
        reason = None
        if not processed.get(mid, False):
            reason = "baseline_not_processed"
        elif lm is None or not np.isfinite(lm):
            reason = "missing_library_evidence"
        elif lm >= max_library:
            reason = "library_shield"
        elif mid not in groups:
            reason = "query_missing"
        else:
            q = groups[mid]
            all_positive = q.ionization_mode.astype(str).str.lower().str.startswith("pos").all()
            compatible = q[q.adduct.astype(str).eq("[M+H]+")]
            if not all_positive:
                reason = "nonpositive_molecule"
            elif compatible.empty:
                reason = "no_protonated_spectrum"
            elif len(set(molecular_formula(s) for s in original)) == len(original):
                reason = "no_same_formula_confusion"
            else:
                # Richest measured compatible spectrum; stable ties use original row order.
                rows = list(compatible.itertuples(index=False))
                best = max(rows, key=lambda row: int(np.sum(np.asarray(row.ms2_normalized_intensities) > 0)))
                mz = np.asarray(best.ms2_mzs, dtype=float)
                intensity = np.asarray(best.ms2_normalized_intensities, dtype=float)
                valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
                if valid.sum() < 8:
                    reason = "fewer_than_eight_positive_peaks"
                else:
                    spectra.append(dict(mid=mid, mz=mz[valid], intensity=intensity[valid],
                                        precursor_mz=float(best.precursor_mz), adduct="[M+H]+"))
                    candidates.append(original)
                    reason = "selected"
        selection.append(dict(molecule_id=mid, reason=reason,
                              library_max=float(lm) if lm is not None and np.isfinite(lm) else None))
    import torch
    if model not in ("legacy_ft", "modern_canopus_aug"):
        raise ValueError(f"Unknown MIST model: {model}")
    scores, inference = compute_mist_scores(spectra, candidates, dataset, work / "mist_inference",
                                             device="cuda" if torch.cuda.is_available() else "cpu",
                                             modern=model == "modern_canopus_aug")
    if spectra and len(scores) != len(spectra):
        raise RuntimeError("Incomplete MIST molecule coverage")
    rows, movements = [], []
    for mid, text in frame.itertuples(index=False):
        original = text.split(";")
        new = rerank_same_formula(original, scores.get(mid, {}), library.get(mid, np.nan), max_library=max_library)
        if len(new) != len(original) or set(new) != set(original):
            raise RuntimeError(f"Candidate universe changed for {mid}")
        if [molecular_formula(s) for s in new] != [molecular_formula(s) for s in original]:
            raise RuntimeError(f"Inter-formula slots changed for {mid}")
        rows.append((mid, ";".join(new)))
        movements.append(dict(molecule_id=mid, changed=original != new, rank1_changed=original[0] != new[0],
                              scored_candidates=len(scores.get(mid, {}))))
    candidate = pd.DataFrame(rows, columns=frame.columns)
    assert candidate.molecule_id.tolist() == frame.molecule_id.tolist()
    baseline_copy = work / "submission_pre_mist.csv"
    if baseline_copy.exists():
        raise FileExistsError(str(baseline_copy))
    shutil.copy2(baseline, baseline_copy)
    candidate_path = work / "submission_mist_candidate.csv"
    candidate.to_csv(candidate_path, index=False)
    if apply:
        temporary = work / "submission_mist_tmp.csv"
        candidate.to_csv(temporary, index=False)
        os.replace(temporary, baseline)
    report = dict(schema_version=1, mode="apply" if apply else "audit", baseline="v158 verified 0.524 lineage",
                  model_id=model,
                  baseline_sha256=hashlib.sha256(baseline_copy.read_bytes()).hexdigest(),
                  candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
                  method="Equal RRF k=60 within same-formula slots, library_max<0.825, all-positive molecules, richest measured [M+H]+ spectrum",
                  no_oracle_formula=True, candidate_set_preserved=True, inter_formula_slots_preserved=True,
                  molecule_count=len(frame), selected_count=len(spectra),
                  changed=sum(r["changed"] for r in movements), rank1_changed=sum(r["rank1_changed"] for r in movements),
                  inference=inference, selection=selection, movements=movements,
                  seconds=time.monotonic()-start, kaggle_score=None)
    (work / "mist_overlay_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("selection", "movements")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--competition", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config else {}
    run(args.competition, args.work, args.dataset, apply=args.apply,
        expected_assets=config.get("assets"), model=config.get("model_id", "legacy_ft"))


if __name__ == "__main__":
    main()
