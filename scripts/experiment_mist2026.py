"""Evaluate the official 2026 MIST checkpoint on explicit CASMI formula inputs.

This standalone process avoids importing the incompatible legacy ``mist`` package.
Inputs are labels plus existing assigned subformula JSON files.  Formula provenance
must be declared; oracle-formula results are diagnostics, never promotion evidence.
Optional ranking uses one unchanged candidate universe for modern and reference
predictions, canonical tautomer key14 identities, and every truth as denominator.

Example (legacy val is an oracle-formula, drug-enriched diagnostic):
    venv/Scripts/python scripts/experiment_mist2026.py \
      --labels temp_probe/mist/val/val_labels.tsv \
      --subforms temp_probe/mist/val/subforms \
      --output artifacts/mist2026_eval/val_diagnostic \
      --formula-source oracle --limit 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / "artifacts/external_models/mist2026"
EXPECTED_SHA256 = {
    "mist_msg_noaug.ckpt": "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447",
    "mist_msg_aug.ckpt": "9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177",
    "mist_canopus_noaug.ckpt": "ff1f6897ca3b77eeed5ee17efc46ede61f80db0579bf028fffb85b86cb07752c",
    "mist_canopus_aug.ckpt": "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195",
}
RECALL_K = (1, 5, 10, 25, 100, 500)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_new_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _base_name(name: str) -> str:
    return name.split("__", 1)[0]


def predict(args: argparse.Namespace, out: Path) -> tuple[list[str], np.ndarray, dict]:
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError(f"official identity requires RDKit2026.03.3, found {rdBase.rdkitVersion}")
    repo = args.repo.resolve()
    source = repo / "src"
    if not (source / "mist/models/scaled_mist.py").is_file():
        raise FileNotFoundError(f"official ScaledMIST source not found: {source}")
    if "mist" in sys.modules:
        raise RuntimeError("run as a standalone process; a mist package is already loaded")
    sys.path.insert(0, str(source))
    from mist.models.scaled_mist import ScaledMIST, count_parameters
    from mist.utils import chem_utils

    labels = pd.read_csv(args.labels, sep="\t", dtype=str, keep_default_na=False)
    if "spec" not in labels:
        raise ValueError("labels require a spec column")
    if labels.spec.duplicated().any():
        raise ValueError("prediction label names must be unique")
    plan_rows = None
    if args.candidate_plan is not None:
        if args.formula_source != "candidate_pool":
            raise ValueError("candidate-plan scoring requires --formula-source candidate_pool")
        plan_rows = json.loads(args.candidate_plan.read_text())
        if not isinstance(plan_rows, list):
            raise ValueError("candidate plan must be a list of molecule records")
        if args.limit:
            plan_rows = plan_rows[:args.limit]
        selected_names = {name for row in plan_rows for name in row["prediction_name"].values()}
        for row in plan_rows:
            if set(row["by_formula"]) != set(row["prediction_name"]):
                raise ValueError(f"formula/name plan mismatch for {row['mid']}")
        absent = selected_names - set(labels.spec)
        if absent:
            raise ValueError(f"candidate-plan prediction labels absent: {sorted(absent)[:5]}")
        if not args.limit and set(labels.spec) != selected_names:
            raise ValueError("full candidate plan and label prediction names differ")
        formula_of = labels.set_index("spec").formula.to_dict()
        for row in plan_rows:
            for formula, name in row["prediction_name"].items():
                if formula_of[name] != formula:
                    raise ValueError(f"candidate-plan/label formula mismatch: {name}")
        labels = labels[labels.spec.isin(selected_names)]
    elif args.limit:
        selected_queries = set(list(dict.fromkeys(labels.spec.map(_base_name)))[:args.limit])
        labels = labels[labels.spec.map(_base_name).isin(selected_queries)]
    if labels.empty:
        raise ValueError("no prediction labels selected")
    checkpoint_hash = digest(args.checkpoint)
    expected_hash = EXPECTED_SHA256.get(args.checkpoint.name)
    if expected_hash is None:
        raise ValueError("checkpoint filename is not in the official release catalog")
    if checkpoint_hash != expected_hash:
        raise ValueError(f"checkpoint hash differs from official Dec8 release: {checkpoint_hash}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = ScaledMIST(**config["model"])
    model.load_state_dict(checkpoint["ema_model"], strict=True)
    count = count_parameters(model)
    if count != 72296996:
        raise ValueError(f"unexpected official release model size: {count}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this interpreter has no CUDA device")
    torch.set_num_threads(args.threads)
    model.to(device).eval()
    max_peaks = args.max_peaks
    names, features, rejected = [], [], []
    input_hash = hashlib.sha256()
    for row in labels.to_dict("records"):
        name = row["spec"]
        path = args.subforms / f"{name}.json"
        if not path.is_file():
            rejected.append({"name": name, "reason": "subformula file missing"})
            continue
        raw = path.read_bytes()
        input_hash.update(name.encode("utf-8") + b"\0" + raw)
        tree = json.loads(raw)
        formula, ion = tree["cand_form"], tree["cand_ion"]
        if row.get("formula") and row["formula"] != formula:
            raise ValueError(f"formula mismatch for {name}: label={row['formula']} tree={formula}")
        if ion not in chem_utils.ION_LST:
            rejected.append({"name": name, "reason": f"unsupported positive-mode ion: {ion}"})
            continue
        table = tree.get("output_tbl")
        if table is None:
            fragment_forms, fragment_ions, fragment_intens = [], [], []
        else:
            n = len(table.get("mz", []))
            if any(len(table.get(field, [])) != n for field in ("formula", "ions", "ms2_inten")):
                raise ValueError(f"unassigned/misaligned subformula table for {name}")
            indices = np.argsort(np.asarray(table["ms2_inten"], dtype=float))[::-1][:max_peaks]
            fragment_forms = [table["formula"][i] for i in indices]
            fragment_ions = [table["ions"][i] for i in indices]
            fragment_intens = [float(table["ms2_inten"][i]) for i in indices]
        formulas = [*fragment_forms, formula]
        ions = [*fragment_ions, ion]
        if any(value not in chem_utils.ION_LST for value in ions):
            rejected.append({"name": name, "reason": "unsupported fragment ion"})
            continue
        form_vec = np.asarray([chem_utils.formula_to_dense(f) for f in formulas], dtype=np.float32)
        if np.any(form_vec < 0) or np.any(form_vec >= 255):
            rejected.append({"name": name, "reason": "formula element count outside [0,254]"})
            continue
        length = len(formulas)
        width = max_peaks + 1
        feature = {
            "form_vec": np.zeros((width, 18), dtype=np.float32),
            "ion_vec": np.zeros(width, dtype=np.int64),
            "intens": np.zeros(width, dtype=np.float32),
            "types": np.zeros(width, dtype=np.int64),
            "num_peaks": np.int64(length),
            "instruments": np.int64(chem_utils.get_instr_idx(row.get("instrument", "Unknown"))),
        }
        feature["form_vec"][:length] = form_vec
        feature["ion_vec"][:length] = [chem_utils.get_ion_idx(value) for value in ions]
        # Released compact caches store float16 and official collation casts to float32.
        feature["intens"][:length] = np.asarray([*fragment_intens, 1.0], dtype=np.float16).astype(np.float32)
        feature["types"][length - 1] = 3
        if not np.all(np.isfinite(feature["intens"])):
            raise ValueError(f"nonfinite intensities: {name}")
        features.append(feature)
        names.append(name)
    if plan_rows is not None and (rejected or set(names) != selected_names):
        raise RuntimeError(f"candidate-plan inference incomplete: {len(names)}/{len(selected_names)} pairs; rejected={rejected[:3]}")
    if not names:
        raise ValueError("no supported formula/spectrum inputs remain")
    # Cross-check actual upstream features, not a second copy of this adapter.
    import h5py
    from mist.data.data import Spectra
    from mist.data.featurizers import PeakFormula
    check_root = out / "official_feature_parity"
    (check_root / "subformulae").mkdir(parents=True)
    checked_names = names[:min(3, len(names))]
    with h5py.File(check_root / "subformulae/no_subform.hdf5", "w") as handle:
        for name in checked_names:
            handle.create_dataset(f"{name}.json", data=(args.subforms / f"{name}.json").read_text())
    official = PeakFormula(dataset_root=check_root, max_peaks=max_peaks)
    by_name = labels.set_index("spec")
    for name, ours in zip(checked_names, features):
        row = by_name.loc[name]
        expected = official.featurize(Spectra(
            spectra_name=name, spectra_formula=str(row.formula),
            ionization=str(row.ionization), instrument=str(row.instrument),
        ))
        length = int(ours["num_peaks"])
        assert length == len(expected["peak_type"]), f"official length mismatch: {name}"
        for ours_key, official_key in (("form_vec", "form_vec"), ("ion_vec", "ion_vec"),
                                       ("types", "peak_type")):
            np.testing.assert_array_equal(ours[ours_key][:length], expected[official_key])
        np.testing.assert_array_equal(ours["intens"][:length],
                                      expected["frag_intens"].astype(np.float16).astype(np.float32))
        assert int(ours["instruments"]) == expected["instrument"]
    probabilities = []
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(features), args.batch_size):
            rows = features[offset:offset + args.batch_size]
            batch = {key: torch.from_numpy(np.stack([r[key] for r in rows])).to(device)
                     for key in rows[0]}
            predicted, _ = model(batch)
            values = predicted.float().cpu().numpy()
            if values.shape != (len(rows), 4096) or not np.all(np.isfinite(values)):
                raise RuntimeError("incomplete or nonfinite model predictions")
            probabilities.append(values)
            print(f"[MIST2026] {min(offset+len(rows),len(features))}/{len(features)} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    probabilities = np.concatenate(probabilities)
    np.savez_compressed(out / "predictions.npz", names=np.asarray(names), preds=probabilities)
    report = {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_step": checkpoint.get("step"), "checkpoint_dataset": config.get("data", {}).get("dataset_name"),
        "checkpoint_state": "ema_model", "parameter_count": count, "model_config": config["model"],
        "labels": str(args.labels.resolve()), "labels_sha256": digest(args.labels),
        "subform_combined_sha256": input_hash.hexdigest(), "formula_source": args.formula_source,
        "requested_pairs": len(labels), "predicted_pairs": len(names),
        "requested_queries": len(plan_rows) if plan_rows is not None else len(set(labels.spec.map(_base_name))),
        "candidate_plan_sha256": digest(args.candidate_plan) if args.candidate_plan is not None else None,
        "rejected_inputs": rejected,
        "max_fragments": max_peaks, "device": str(device), "threads": args.threads,
        "intensity_storage_roundtrip": "float16 -> float32, matching released compact cache collation",
        "official_feature_parity_checked_inputs": checked_names,
        "adapter_source_sha256": digest(Path(__file__)),
        "official_model_source_sha256": digest(source / "mist/models/scaled_mist.py"),
        "prediction_seconds": time.monotonic()-start,
        "pretrained_training_overlap": "not yet independently measured; not assumed absent",
        "python": platform.python_version(), "torch": torch.__version__, "rdkit": rdBase.rdkitVersion,
        "numpy": np.__version__,
        "interpretation": "oracle-formula diagnostic only" if args.formula_source == "oracle" else "not a Kaggle score; paired held-out validation required",
    }
    return names, probabilities, report


def metrics(ranks: list[float], coverage: list[bool]) -> dict:
    r = np.asarray(ranks, dtype=float)
    rr25 = np.where(np.isfinite(r) & (r >= 1) & (r <= 25), 1.0 / r, 0.0)
    return {
        "n": len(r), "candidate_coverage": float(np.mean(coverage)) if len(r) else 0.0,
        "mrr_at_25": float(np.mean(rr25)) if len(r) else 0.0,
        **{f"recall_at_{k}": float(np.mean(r <= k)) if len(r) else 0.0 for k in RECALL_K},
        "rank_distribution": {str(k): int(np.sum(r == k)) for k in range(1, 26)},
        "missing_or_below_25": int(np.sum(~np.isfinite(r) | (r > 25))),
    }


def read_predictions(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return dict(zip(data["names"].astype(str), np.asarray(data["preds"], dtype=np.float64)))
    with path.open("rb") as handle:
        data = pickle.load(handle)
    return dict(zip(map(str, data["names"]), np.asarray(data["preds"], dtype=np.float64)))


def rank_and_compare(args: argparse.Namespace, out: Path, names: list[str], probabilities: np.ndarray) -> dict:
    if args.truth is None or args.pool is None:
        raise ValueError("ranking requires --truth and --pool")
    truth = pd.read_csv(args.truth, sep="\t", dtype=str, keep_default_na=False)
    labels = pd.read_csv(args.labels, sep="\t", dtype=str, keep_default_na=False)
    if args.limit:
        selected = set(list(dict.fromkeys(labels.spec.map(_base_name)))[:args.limit])
        truth = truth[truth.spec.isin(selected)]
    truth_smi_col = "normalized_smiles" if "normalized_smiles" in truth else "smiles"
    if truth.spec.duplicated().any():
        raise ValueError("truth requires one row per query")
    pred_maps = {"modern": dict(zip(names, probabilities))}
    if args.reference is not None:
        pred_maps["legacy_reference"] = read_predictions(args.reference)
    labels = pd.read_csv(args.labels, sep="\t", dtype=str, keep_default_na=False)
    window_data = json.loads(args.windows.read_text()) if args.windows else None
    if window_data is None and args.formula_source != "oracle":
        raise ValueError("non-oracle ranking requires the frozen candidate --windows mapping")
    pool = np.load(args.pool, allow_pickle=True)
    pool_keys = pool["keys"].astype(str)
    pool_smiles = pool["smiles"].astype(str)
    key_to_index = {key: i for i, key in enumerate(pool_keys)}
    mass = pool["mass"].astype(float)
    mass_order = np.argsort(mass)
    sorted_mass = mass[mass_order]
    tau = rdMolStandardize.TautomerEnumerator()
    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)

    @lru_cache(maxsize=100000)
    def structure(smiles: str) -> tuple[str, np.ndarray, float]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid candidate SMILES: {smiles!r}")
        key = Chem.MolToInchiKey(tau.Canonicalize(mol))[:14]
        fp = fp_gen.GetFingerprint(mol)
        indices = np.asarray(fp.GetOnBits(), dtype=np.int64)
        return key, indices, math.sqrt(len(indices))

    pm_of = dict(zip(labels.spec, labels.get("parentmass", pd.Series(dtype=str))))
    rows = []
    top_lists = {}
    for row in truth.to_dict("records"):
        spec = row["spec"]
        truth_key, _, _ = structure(row[truth_smi_col])
        if window_data is None:
            neutral = float(pm_of[spec]) - 1.007276
            tol = neutral * args.ppm / 1e6
            indices = mass_order[np.searchsorted(sorted_mass, neutral-tol, side="left"):
                                 np.searchsorted(sorted_mass, neutral+tol, side="right")]
            by_formula = {"oracle": [pool_keys[i] for i in indices]}
        else:
            by_formula = window_data.get(spec, {})
        scores_by_method = {method: {} for method in pred_maps}
        candidate_keys = set()
        for formula, keys in by_formula.items():
            candidate_name = spec if window_data is None else f"{spec}__{formula}"
            for key in keys:
                index = key_to_index.get(str(key))
                if index is None:
                    continue
                official_key, bits, norm = structure(pool_smiles[index])
                candidate_keys.add(official_key)
                for method, pred_of in pred_maps.items():
                    p = pred_of.get(candidate_name)
                    if p is None:
                        continue
                    p = np.asarray(p, dtype=float)
                    cosine = float(p[bits].sum() / (np.linalg.norm(p)*norm+1e-12))
                    prev = scores_by_method[method].get(official_key, -np.inf)
                    scores_by_method[method][official_key] = max(prev, cosine)
        rec = {"spec": spec, "truth_key14": truth_key, "candidate_count": len(candidate_keys),
               "in_pool": truth_key in candidate_keys, "formula_count": len(by_formula)}
        top_lists[spec] = {}
        for method, scores in scores_by_method.items():
            truth_score = scores.get(truth_key)
            # Worst-case rank for exact ties, following upstream conservative retrieval.
            rank = (sum(score >= truth_score for score in scores.values()) if truth_score is not None else math.inf)
            rec[f"{method}_rank"] = rank
            rec[f"{method}_scored_count"] = len(scores)
            top_lists[spec][method] = sorted(scores, key=lambda key: (-scores[key], key))[:25]
        rows.append(rec)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "ranks.csv", index=False)
    save_new_json(out / "top25_keys.json", top_lists)
    result = {method: metrics(frame[f"{method}_rank"].tolist(), frame.in_pool.tolist()) for method in pred_maps}
    result.update({"scorer_identity": "RDKit TautomerEnumerator.Canonicalize -> InChIKey first14",
                   "rank_ties": "worst-case", "denominator": "all selected truth rows, including unscored/absent",
                   "truth_sha256": digest(args.truth), "pool_sha256": digest(args.pool),
                   "formula_source": args.formula_source})
    if "legacy_reference" in pred_maps:
        b = frame.legacy_reference_rank.to_numpy()
        a = frame.modern_rank.to_numpy()
        result["paired_modern_vs_legacy"] = {
            **{f"rescue_{k}_to_1": int(np.sum((b == k) & (a == 1))) for k in (2, 3, 4, 5)},
            "rank1_damage": int(np.sum((b == 1) & (a > 1))),
            "modern_better_rank": int(np.sum(a < b)), "modern_worse_rank": int(np.sum(a > b)),
            "mrr_at_25_delta": result["modern"]["mrr_at_25"]-result["legacy_reference"]["mrr_at_25"],
        }
    return result


def score_candidate_plan(args: argparse.Namespace, out: Path, names: list[str],
                         probabilities: np.ndarray) -> dict:
    """No truth access: preserve root's frozen official-key candidate universe."""
    plan = json.loads(args.candidate_plan.read_text())
    if args.limit:
        plan = plan[:args.limit]
    pred_of = dict(zip(names, probabilities))
    expected_names = {name for row in plan for name in row["prediction_name"].values()}
    if len(names) != len(pred_of) or set(pred_of) != expected_names:
        raise RuntimeError("predictions must cover every formula pair in the selected frozen plan exactly")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)

    @lru_cache(maxsize=100000)
    def fingerprint(smiles: str) -> tuple[np.ndarray, float]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid frozen candidate SMILES: {smiles!r}")
        bits = np.asarray(generator.GetFingerprint(mol).GetOnBits(), dtype=np.int64)
        return bits, math.sqrt(len(bits))

    scores, scored_candidates = {}, 0
    for record in plan:
        mid = str(record["mid"])
        if mid in scores:
            raise ValueError(f"duplicate molecule in frozen candidate plan: {mid}")
        values = {}
        for formula, keys in record["by_formula"].items():
            name = record["prediction_name"][formula]
            if name not in pred_of:
                raise RuntimeError(f"incomplete predictions for frozen plan: {mid}/{formula}/{name}")
            p = np.asarray(pred_of[name], dtype=float)
            pn = np.linalg.norm(p)
            if p.shape != (4096,) or not np.isfinite(p).all() or pn <= 0:
                raise RuntimeError(f"invalid prediction for {mid}/{formula}")
            for key in keys:
                # Plan identities were created by official_key14 in root's module.
                if not isinstance(key, str) or len(key) != 14 or not key.isalpha() or not key.isupper():
                    raise ValueError(f"malformed official key in frozen plan: {key!r}")
                if key in values:
                    raise ValueError(f"duplicate canonical identity in molecule plan: {mid}/{key}")
                bits, norm = fingerprint(record["smiles_by_key"][key])
                values[key] = float(p[bits].sum() / max(1e-12, pn * norm))
        if set(values) != set(record["smiles_by_key"]):
            raise RuntimeError(f"frozen candidate identities were lost or added: {mid}")
        scores[mid] = values
        scored_candidates += len(values)
    save_new_json(out / "scores.json", scores)
    audit = {"scored_molecules": len(scores), "scored_candidates": scored_candidates,
             "candidate_plan_sha256": digest(args.candidate_plan),
             "scores_sha256": digest(out / "scores.json"),
             "prediction_pairs": len(names), "expected_formula_pairs": len(expected_names),
             "all_formula_pairs_predicted": True, "all_plan_molecules_scored": len(scores) == len(plan),
             "canonical_key_format_validated": True, "canonical_identity_source": "root's authoritative frozen candidate plan; not re-enumerated",
             "no_oracle_formula": True, "rdkit": rdBase.rdkitVersion,
             "identity": "RDKit TautomerEnumerator.Canonicalize -> InChIKey first14 inherited from root plan",
             "scoring": "cosine(predicted probability, radius2 Morgan4096 without chirality)",
             "truth_read": False, "candidate_universe_preserved": True}
    save_new_json(out / "score_audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--subforms", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_ASSETS / "mist_msg_noaug.ckpt")
    parser.add_argument("--repo", type=Path, default=DEFAULT_ASSETS / "MIST-main")
    parser.add_argument("--limit", type=int, default=0, help="Maximum distinct base query names, not formula-pair count")
    parser.add_argument("--formula-source", choices=("oracle", "candidate_pool", "unknown"), default="unknown")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-peaks", type=int, default=10)
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--candidate-plan", type=Path,
                        help="Root-exported frozen list: mid/by_formula/smiles_by_key/prediction_name; emits scores.json")
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--ppm", type=float, default=8.5,
                        help="Oracle-diagnostic legacy window only; non-oracle windows are passed explicitly")
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("limit must be nonnegative; batch-size/threads positive")
    if args.candidate_plan is not None and args.truth is not None:
        raise ValueError("candidate-plan mode exports truth-free scores; root's frozen gate computes paired metrics")
    args.output.mkdir(parents=True, exist_ok=False)
    names, predictions, report = predict(args, args.output)
    save_new_json(args.output / "inference.json", report)
    if args.candidate_plan is not None:
        score_audit = score_candidate_plan(args, args.output, names, predictions)
        print(json.dumps(score_audit, indent=2), flush=True)
    if args.truth is not None:
        result = rank_and_compare(args, args.output, names, predictions)
        save_new_json(args.output / "metrics.json", result)
        print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {len(names)} predictions to {args.output}", flush=True)


if __name__ == "__main__":
    main()
