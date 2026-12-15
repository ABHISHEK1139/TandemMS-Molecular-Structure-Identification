"""Immutable standalone and independent audit for the frozen MIST projection.

Use --stage data after preparation, standalone after export, and verify after the
root-owned paired gate. This script never trains, changes inference or overwrites
a report. Canonical identities are independently recomputed for every positive,
actual candidate representative and accepted raw negative alias.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tarfile
import time

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import audit_mist_np_channels as shared_standalone

MODEL = "modern_canopus_frozen_projection"
LEGACY_CONTRASTIVE = "legacy_canopus_contrastive_pretrain"
COHORT = ROOT / "artifacts/mist_np_gate_20261212"
OVERLAP = ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json"
DEFAULT_OUT = ROOT / "artifacts/mist2026_projection_20261212"
DEFAULT_PAIRED = ROOT / "artifacts/validation/mist2026_projection_np_gate_decision_20261212.json"
PLAN_HASH = "1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08"
BASELINE_HASH = "876324448d9fef21cc07f4dd7c4273408cd20b1e50ce303b775b9990c73c7052"
CHECKPOINT_HASH = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"
TIERS = ("DC", "D1", "D2")
ELEMENTS = ("C", "H", "As", "B", "Br", "Cl", "Co", "F", "Fe", "I", "K", "N", "Na", "O", "P", "S", "Se", "Si")
FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096, includeChirality=False)
TAUTOMERS = None


def load(path):
    return shared_standalone.read_json(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def partition(key):
    value = int(hashlib.sha256(("20261212|" + key).encode()).hexdigest()[:16], 16)
    return "val" if value / 2**64 < .1 else "train"


def fingerprint(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid audited SMILES {smiles!r}")
    return FPGEN.GetFingerprint(mol)


def identity(smiles):
    global TAUTOMERS
    RDLogger.DisableLog("rdApp.warning")
    if TAUTOMERS is None:
        TAUTOMERS = rdMolStandardize.TautomerEnumerator()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid audited SMILES {smiles!r}")
    return smiles, {
        "raw": Chem.MolToInchiKey(mol)[:14],
        "key": Chem.MolToInchiKey(TAUTOMERS.Canonicalize(mol))[:14],
        "formula": re.sub(r"[+-]\d*$", "", rdMolDescriptors.CalcMolFormula(mol)),
    }


def formula_vector(formula):
    tokens = re.findall(r"([A-Z][a-z]*)([0-9]*)", formula)
    assert "".join(a + n for a, n in tokens) == formula
    result = np.zeros(18, dtype=np.int64)
    for element, count in tokens:
        result[ELEMENTS.index(element)] += int(count) if count else 1
    return result


def cohort():
    assert sha(COHORT / "inference/candidate_plan.json") == PLAN_HASH
    plan = load(COHORT / "inference/candidate_plan.json")
    primary_all = load(COHORT / "primary_queries.json")["rows"]
    primary = [r for r in primary_all if r["included_in_primary_metrics"]]
    truth = load(COHORT / "truth_with_identity_flags.json")["rows"]
    absent = set(load(OVERLAP)["canopus_all_source_no_overlap_official_keys"])
    assert len(primary_all) == 613 and len(primary) == 612
    assert len({r["official_key14"] for r in primary}) == 612
    assert len(truth) == 1836 and len({r["mid"] for r in truth}) == 1836
    assert len(plan) == 1619 and len(absent) == 212
    assert sum(len(r["prediction_name"]) for r in plan) == 6282
    assert sum(len(r["smiles_by_key"]) for r in plan) == 98624
    return plan, primary, truth, absent


def projection_bindings(folder):
    names = ("training.json", "prepared.json", "encoding.json", "inference.json")
    training, prepared, encoding, inference = [load(folder / name) for name in names]
    assert training["head_sha256"] == sha(folder / "head.pt") == inference["projection_head_sha256"]
    assert inference["scores_sha256"] == sha(folder / "scores.json")
    assert inference["candidate_plan_sha256"] == PLAN_HASH
    assert inference["h0_shape"] == [6282, 1024]
    assert inference["requested_records"] == 1619 and inference["candidate_scores"] == 98624
    assert inference["requested_pairs"] == inference["predicted_pairs"] == 6282
    assert not inference["rejected_inputs"]
    assert encoding["prepared_sha256"] == sha(folder / "prepared.json")
    assert encoding["encoded_sha256"] == sha(folder / "encoded.npz")
    assert encoding["checkpoint_sha256"] == CHECKPOINT_HASH == inference["checkpoint_sha256"]
    assert encoding["encoder_frozen"] is True and encoding["encoder_eval"] is True
    assert encoding["tf32"] is False and training["selection_used_NP"] is False
    assert training["seed"] == prepared["seed"] == 20261212
    assert prepared["identity_intersection"] == 0
    assert prepared["hashes"]["representations"] == sha(folder / "representations.json")
    scores = load(folder / "scores.json")
    plan, _, _, _ = cohort()
    assert set(scores) == {r["mid"] for r in plan}
    for row in plan:
        values = scores[row["mid"]]
        assert set(values) == set(row["smiles_by_key"])
        assert all(math.isfinite(v) for v in values.values())
    return training, prepared, encoding, inference, scores


def references(folder):
    paths = {
        "legacy_ft": COHORT / "inference/scores.json",
        "modern_canopus_aug": ROOT / "artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212/scores.json",
        LEGACY_CONTRASTIVE: ROOT / "artifacts/mist_contrastive_eval_20261212/full_gpu/scores.json",
        MODEL: folder / "scores.json",
    }
    return {name: load(path) for name, path in paths.items()}, paths


def slices():
    return {
        "full612": (612, lambda r: True),
        "identity_stable580": (580, lambda r: not r["raw_identity_changed"]),
        "absent_from_all_measured_canopus212": (212, lambda r: r["absent_from_all_measured_canopus_source"]),
        "identity_stable_and_absent_measured_canopus199": (199, lambda r: not r["raw_identity_changed"] and r["absent_from_all_measured_canopus_source"]),
    }


def standalone(folder):
    destination = folder / "standalone.json"
    if destination.exists():
        raise FileExistsError(destination)
    projection_bindings(folder)
    plan, primary, truth, absent = cohort()
    models, paths = references(folder)
    plan_of = {r["mid"]: r for r in plan}
    for name, scores in models.items():
        assert set(scores) == set(plan_of), name
        for mid, values in scores.items():
            assert set(values) == set(plan_of[mid]["smiles_by_key"]), (name, mid)
            assert all(math.isfinite(value) for value in values.values()), (name, mid)
    by_raw = {r["raw_key14"]: r for r in primary}
    rows = []
    for item in truth:
        mid, key = item["mid"], item["truth_official_key14"]
        assert by_raw[item["raw_truth_key14"]]["official_key14"] == key
        values = {name: scores.get(mid, {}) for name, scores in models.items()}
        rows.append({
            **{k: item[k] for k in ("mid", "tier", "truth_official_key14", "raw_truth_key14", "mist_supported", "raw_identity_changed", "known_alias_reference_leak", "n_candidates_raw")},
            "absent_from_all_measured_canopus_source": key in absent,
            "n_scored_candidates": len(values[MODEL]), "truth_in_scoreable_plan": key in values[MODEL],
            "ranks": {name: shared_standalone.worst_rank(v, key) for name, v in values.items()},
            "truth_tie_sizes": {name: sum(score == v[key] for score in v.values()) if key in v else 0 for name, v in values.items()},
        })
    groups = {}
    for name, (expected_n, predicate) in slices().items():
        groups[name] = {}
        for tier in TIERS:
            subset = [r for r in rows if r["tier"] == tier and predicate(r)]
            assert len(subset) == expected_n
            metrics = {name: shared_standalone.metrics(subset, name) for name in models}
            comparisons = {}
            for reference in models.keys() - {MODEL}:
                before = [r["ranks"][reference] for r in subset]
                after = [r["ranks"][MODEL] for r in subset]
                comparisons[reference] = {
                    "delta_MRR@25": metrics[MODEL]["MRR@25"] - metrics[reference]["MRR@25"],
                    "rescues": {f"{k}->1": sum(a == k and b == 1 for a, b in zip(before, after)) for k in (2, 3, 4, 5)},
                    "rank1_damage": sum(a == 1 and b != 1 for a, b in zip(before, after)),
                }
            groups[name][tier] = {"models": metrics, "projection_vs_reference": comparisons}
    report = {"created_utc": now(), "model_id": MODEL, "evaluation_kind": "standalone diagnostic; not promotion or Kaggle evidence",
              "ranking": "descending cosine; worst exact ties", "denominator": "all primary identities; unsupported, empty and absent truths receive zero credit",
              "formula_source": "candidate_pool", "candidate_plan_sha256": PLAN_HASH, "scores_sha256": sha(folder / "scores.json"),
              "pretraining_limitation": load(folder / "prepared.json")["pretraining_limitation"],
              "validation_limit": "Head validation uses its10percent identity partition and up to16 eligible decoys, with zero-decoy rows excluded. Its MRR is not full-pool performance and is not comparable to a Kaggle score.",
              "model_score_sources": {name: {"path": str(path.resolve()), "sha256": sha(path)} for name, path in paths.items()},
              "evaluation_source_sha256": sha(__file__), "shared_standalone_source_sha256": sha(ROOT / "scripts/audit_mist_np_channels.py"),
              "by_slice": groups, "rows": rows}
    save(destination, report)
    print(json.dumps({"standalone": str(destination), "MRR@25": {name: {tier: values["models"][MODEL]["MRR@25"] for tier, values in tiers.items()} for name, tiers in groups.items()}}), flush=True)
    return report


def verify_data(folder, workers):
    if rdBase.rdkitVersion != "2026.03.3":
        raise RuntimeError("Official RDKit2026.03.3 is required")
    destination = folder / "peer_review_data.json"
    if destination.exists():
        report = load(destination)
        assert report["prepared_sha256"] == sha(folder / "prepared.json")
        assert report["representations_sha256"] == sha(folder / "representations.json")
        return report
    started = time.monotonic()
    prepared = load(folder / "prepared.json"); reps = load(folder / "representations.json")
    assert sha(folder / "representations.json") == prepared["hashes"]["representations"]
    assert prepared["hashes"]["source"] == sha(folder / "executed_prepare.py")
    final_snapshot = folder / "executed_prepare_final.py"
    if final_snapshot.exists():
        assert prepared["hashes"]["source"] == sha(final_snapshot)
    primary = load(COHORT / "primary_queries.json")["rows"]
    forbidden = {v for r in primary for v in (r["raw_key14"], r["official_key14"])}
    for row in load(COHORT / "truth.json")["rows"]:
        forbidden.update(row["official_aliases"])
    assert len(primary) == 613 and len(forbidden) == prepared["np_forbidden_count"] == 645
    selected = prepared["selected"]; rows = prepared["rows"]
    positive_keys = {r["key"] for r in rows}
    assert len(rows) == 6283 and len(positive_keys) == 5754
    assert set(selected) == positive_keys
    first_positive = {}
    for row in rows:
        key = row["key"]
        if key not in first_positive or row["smiles"] < first_positive[key]:
            first_positive[key] = row["smiles"]
    assert all(reps[key]["smiles"] == smiles for key, smiles in first_positive.items())
    smiles = sorted({r["smiles"] for r in rows} | {r["smiles"] for r in reps.values()} | {d["raw_candidate_smiles"] for decoys in selected.values() for d in decoys})
    print(f"[independent-data] canonicalizing {len(smiles)} selected literal representations; cache is not trusted", flush=True)
    identities = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for n, (smiles_value, info) in enumerate(executor.map(identity, smiles, chunksize=1), 1):
            identities[smiles_value] = info
            if n % 5000 == 0:
                print(f"[independent-data] {n}/{len(smiles)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    for key, rep in reps.items():
        info = identities[rep["smiles"]]
        assert info["key"] == key and info["formula"] == rep["formula"]
        assert key not in forbidden and info["raw"] not in forbidden
    archive = ROOT / "assets/mist2026/canopus_metadata/canopus_compact.tar.gz"
    labels_path = ROOT / "assets/mist2026/canopus_metadata/labels.tsv"
    pool_path = ROOT / "artifacts/v3_clean/candidate_union.parquet"
    for key, path in (("archive", archive), ("labels", labels_path), ("pool", pool_path), ("primary_queries", COHORT / "primary_queries.json"), ("truth", COHORT / "truth.json")):
        assert prepared["hashes"][key] == sha(path)
    with labels_path.open(encoding="utf-8") as handle:
        labels_list = list(csv.DictReader(handle, delimiter="\t"))
    labels = {r["spec"]: r for r in labels_list}
    assert len(labels) == len(labels_list)
    with tarfile.open(archive) as handle:
        prefix = "data/compact/canopus/train/part_00000/"
        arrays = {name: np.load(io.BytesIO(handle.extractfile(prefix + name + ".npy").read()), allow_pickle=False)
                  for name in ("names", "structure_ids", "fingerprints", "lengths", "peak_type", "form_vec", "ion_vec")}
    assert len(arrays["names"]) == 6810
    ions = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M+H3N+H]+", "[M]+", "[M-H4O2+H]+")
    assert len({r["row"] for r in rows}) == len(rows)
    split_ids = {"train": set(), "val": set()}; negative_pairs = 0
    for row in rows:
        idx = row["row"]; key = row["key"]; smi = row["smiles"]; info = identities[smi]
        assert 0 <= idx < 6810 and str(arrays["names"][idx]) == row["name"]
        assert str(arrays["names"][idx]).rsplit("_collision ", 1)[0] == row["spec"]
        label = labels[row["spec"]]
        assert label["smiles"] == smi and label["formula"] == row["formula"]
        assert label["inchikey"][:14] == str(arrays["structure_ids"][idx]) == row["raw"] == info["raw"]
        assert info["key"] == key and info["formula"] == row["formula"] == reps[key]["formula"]
        assert info["raw"] not in forbidden and key not in forbidden
        split = partition(key); assert row["split"] == split
        bits = FPGEN.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))
        np.testing.assert_array_equal(np.packbits(bits, bitorder="little"), arrays["fingerprints"][idx])
        length = int(arrays["lengths"][idx]); cls = np.flatnonzero(arrays["peak_type"][idx, :length] == 3)
        assert cls.tolist() == [length - 1]
        np.testing.assert_array_equal(arrays["form_vec"][idx, cls[0]], formula_vector(label["formula"]))
        assert int(arrays["ion_vec"][idx, cls[0]]) == ions.index(label["ionization"])
        decoys = selected[key]; keys = [d["key"] for d in decoys]
        assert len(keys) <= 16 and len(set(keys)) == len(keys) and key not in keys
        split_ids[split].update([key, *keys])
    for key, decoys in selected.items():
        for decoy in decoys:
            other = decoy["key"]; info = identities[decoy["raw_candidate_smiles"]]
            assert info["key"] == other and info["formula"] == reps[key]["formula"] == reps[other]["formula"]
            assert info["raw"] not in forbidden and other not in forbidden and partition(other) == partition(key)
            negative_pairs += 1
    assert not split_ids["train"] & split_ids["val"]
    assert (split_ids["train"] | split_ids["val"]) == set(reps)
    assert not (set(reps) & forbidden)
    for split in ("train", "val"):
        subset = [r for r in rows if r["split"] == split]; keys = {r["key"] for r in subset}
        counts = [len(selected[k]) for k in keys]; summary = prepared["summary"][split]
        assert summary["all_rows"] == len(subset) and summary["all_structures"] == len(keys)
        assert summary["eligible_rows"] == sum(bool(selected[r["key"]]) for r in subset)
        assert summary["eligible_structures"] == sum(c > 0 for c in counts)
        assert summary["zero_decoy_structures"] == counts.count(0)
        assert summary["decoy_histogram"] == dict(Counter(map(str, counts)))
        assert summary["eligible_structures"] >= (1000 if split == "train" else 100)
        assert prepared["training_identity_count_including_negatives" if split == "train" else "validation_identity_count_including_negatives"] == len(split_ids[split])
    report = {"created_utc": now(), "all_checks_passed": True, "method": "Independent RDKit canonicalization of all actual head reps, positives and raw accepted aliases; source compact train row/FP/root/ion checks; independent partition and forbidden-set reconstruction",
              "canonicalized_literal_smiles": len(identities), "positive_rows_checked": len(rows), "positive_identities_checked": len(positive_keys), "actual_representative_identities_checked": len(reps),
              "unique_positive_negative_identity_pairs_checked": negative_pairs, "identity_intersection": 0, "forbidden_identity_intersection": 0,
              "train_validation_summary": prepared["summary"], "prepared_sha256": sha(folder / "prepared.json"), "representations_sha256": sha(folder / "representations.json"),
              "evaluation_source_sha256": sha(__file__), "rdkit": rdBase.rdkitVersion, "seconds": time.monotonic()-started,
              "limits": "Independently verifies all accepted identities and source-row features; does not repeat the full catalog hard-negative miner or claim frozen encoder pretraining disjointness."}
    save(destination, report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def rr(rank):
    return Fraction(1, rank) if 1 <= rank <= 25 else Fraction(0)


def exact_metrics(ranks):
    n = len(ranks); assert n
    return {"n": n, "MRR@25": float(sum(map(rr, ranks), Fraction(0)) / n), "candidate_coverage": sum(r > 0 for r in ranks) / n,
            **{f"Recall@{k}": sum(1 <= r <= k for r in ranks) / n for k in (1, 5, 10, 25, 100, 500)}}


def check_number(actual, expected, errors):
    error = abs(actual-expected); errors.append(error)
    assert error < 5e-15, (actual, expected, error)


def verify_embeddings(folder, scores, head):
    plan, _, _, _ = cohort()
    q = np.load(folder / "np_h0.npz", allow_pickle=False)
    c = np.load(folder / "np_candidate_embeddings.npz", allow_pickle=False)
    query_of = dict(zip(q["names"].astype(str), q["h0"]))
    candidate_of = dict(zip(c["smiles"].astype(str), c["embeddings"]))
    assert len(query_of) == len(q["names"]) == 6282
    assert set(query_of) == {name for row in plan for name in row["prediction_name"].values()}
    assert set(candidate_of) == {s for row in plan for s in row["smiles_by_key"].values()}
    assert len(candidate_of) == len(c["smiles"]) == 31435
    assert q["h0"].shape == (6282, 1024) and c["embeddings"].shape == (31435, 1024)
    assert q["h0"].dtype == c["embeddings"].dtype == np.float32
    assert np.isfinite(q["h0"]).all() and np.isfinite(c["embeddings"]).all()
    assert np.all(np.linalg.norm(q["h0"], axis=1) > 1e-12)
    assert np.max(np.abs(np.linalg.norm(c["embeddings"], axis=1)-1)) < 2e-6
    literals = load(folder / "np_literal_representations.json")
    assert literals == {row["mid"]: row["smiles_by_key"] for row in plan}
    weights = head["state_dict"]; assert set(weights) == {"weight", "bias"}
    assert tuple(weights["weight"].shape) == (1024, 4096) and tuple(weights["bias"].shape) == (1024,)
    weight = weights["weight"].numpy().astype(np.float64); bias = weights["bias"].numpy().astype(np.float64)
    assert np.isfinite(weight).all() and np.isfinite(bias).all()
    max_vector_error = 0.0
    for index, (smiles, saved) in enumerate(candidate_of.items(), 1):
        bits = list(fingerprint(smiles).GetOnBits())
        value = weight[:, bits].sum(axis=1) + bias
        norm = np.linalg.norm(value); assert math.isfinite(norm) and norm > 1e-12
        error = float(np.max(np.abs(value/norm-saved)))
        max_vector_error = max(max_vector_error, error)
        assert error < 2e-6, (smiles, error)
        if index % 10000 == 0:
            print(f"[independent-head] {index}/{len(candidate_of)} max_error={max_vector_error:.3g}", flush=True)
    count = 0; max_score_error = 0.0
    for row in plan:
        values = scores[row["mid"]]
        for formula, keys in row["by_formula"].items():
            query = query_of[row["prediction_name"][formula]].astype(np.float64)
            candidates = np.stack([candidate_of[row["smiles_by_key"][key]] for key in keys]).astype(np.float64)
            cosine = (candidates @ query) / (np.linalg.norm(candidates, axis=1)*np.linalg.norm(query))
            stored = np.asarray([values[key] for key in keys])
            error = float(np.max(np.abs(cosine-stored)))
            max_score_error = max(max_score_error, error)
            assert np.isfinite(stored).all() and error < 3e-7, (row["mid"], error)
            count += len(keys)
    assert count == 98624
    return {"candidate_head_projections_checked": len(candidate_of), "max_float64_head_projection_vector_error": max_vector_error,
            "score_checks": count, "max_float64_cosine_score_error": max_score_error, "formula_query_embeddings": len(query_of)}


def verify_standalone(folder, scores, errors):
    report = load(folder / "standalone.json"); models, paths = references(folder)
    _, primary, truth, absent = cohort(); by_raw = {r["raw_key14"]: r for r in primary}
    truth_of = {r["mid"]: r for r in truth}; rank_checks = 0; metric_groups = 0
    assert report["model_id"] == MODEL and report["scores_sha256"] == sha(folder / "scores.json")
    assert report["candidate_plan_sha256"] == PLAN_HASH and len(report["rows"]) == 1836
    for name, path in paths.items():
        assert report["model_score_sources"][name]["sha256"] == sha(path)
    for row in report["rows"]:
        item = truth_of[row["mid"]]; source = by_raw[item["raw_truth_key14"]]
        key = item["truth_official_key14"]
        assert row["truth_official_key14"] == key == source["official_key14"]
        assert row["tier"] == item["tier"] and row["raw_truth_key14"] == item["raw_truth_key14"]
        assert row["n_scored_candidates"] == len(scores.get(row["mid"], {}))
        assert row["truth_in_scoreable_plan"] == (key in scores.get(row["mid"], {}))
        for flag in ("raw_identity_changed", "mist_supported", "known_alias_reference_leak"):
            assert row[flag] == item[flag] == source[flag]
        assert row["absent_from_all_measured_canopus_source"] == (key in absent)
        assert row["n_candidates_raw"] == item["n_candidates_raw"]
        for name, mapping in models.items():
            values = mapping.get(row["mid"], {})
            ordered = sorted(values.values(), reverse=True)
            rank = ordered.index(values[key]) + ordered.count(values[key]) if key in values else -1
            assert row["ranks"][name] == rank
            assert row["truth_tie_sizes"][name] == (ordered.count(values[key]) if key in values else 0)
            rank_checks += 1
    for name, (expected_n, predicate) in slices().items():
        for tier in TIERS:
            rows = [r for r in report["rows"] if r["tier"] == tier and predicate(r)]
            assert len(rows) == expected_n
            group = report["by_slice"][name][tier]
            for model in models:
                expected = exact_metrics([r["ranks"][model] for r in rows])
                for key, value in expected.items():
                    check_number(group["models"][model][key], value, errors)
                actual = group["models"][model]
                expected_counts = {
                    "prediction_coverage": sum(r["n_scored_candidates"] > 0 for r in rows)/len(rows),
                    "unsupported_protonated_input": sum(not r["mist_supported"] for r in rows),
                    "empty_raw_candidate_windows": sum(r["n_candidates_raw"] == 0 for r in rows),
                    "supported_without_scoreable_plan": sum(r["mist_supported"] and r["n_scored_candidates"] == 0 for r in rows),
                    "truth_present_count": sum(r["truth_in_scoreable_plan"] for r in rows),
                    "truth_with_score_ties": sum(r["truth_tie_sizes"][model] > 1 for r in rows),
                }
                for key, value in expected_counts.items():
                    check_number(actual[key], value, errors)
                expected_bins = Counter()
                for row in rows:
                    rank = row["ranks"][model]
                    label = ("unscored_input" if not row["n_scored_candidates"] else "truth_absent" if rank < 1 else
                             "1" if rank == 1 else "2-5" if rank <= 5 else "6-25" if rank <= 25 else
                             "26-100" if rank <= 100 else "101-500" if rank <= 500 else ">500")
                    expected_bins[label] += 1
                assert actual["rank_distribution"] == dict(expected_bins)
                metric_groups += 1
            for reference in models.keys() - {MODEL}:
                a = [r["ranks"][reference] for r in rows]; b = [r["ranks"][MODEL] for r in rows]
                comparison = group["projection_vs_reference"][reference]
                check_number(comparison["delta_MRR@25"], float(sum((rr(y)-rr(x) for x, y in zip(a, b)), Fraction(0))/len(rows)), errors)
                assert comparison["rescues"] == {f"{k}->1": sum(x == k and y == 1 for x, y in zip(a, b)) for k in (2, 3, 4, 5)}
                assert comparison["rank1_damage"] == sum(x == 1 and y != 1 for x, y in zip(a, b))
    return {"standalone_rank_checks": rank_checks, "standalone_metric_groups": metric_groups}


def verify_paired(folder, path, scores, errors):
    paired = load(path)
    assert paired["model_id"] == MODEL and paired["scores_sha256"] == sha(folder / "scores.json")
    assert paired["baseline_rows_sha256"] == sha(COHORT / "baseline_rows.json") == BASELINE_HASH
    assert paired["method_id"] == "same_formula_rrf60_top25_lib0825_pos_hplus8_v1"
    baseline = load(COHORT / "baseline_rows.json")["rows"]
    specs = {r["mid"]: r for r in load(COHORT / "mist_inputs_unordered.json")["specs"]}
    recorded = {r["mid"]: r for r in paired["rows"]}
    assert len(recorded) == len(paired["rows"]) == len(baseline) == 1836
    _, _, _, absent = cohort(); formulas = {}; independent = []
    def formula(smiles):
        if smiles not in formulas:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(smiles)
            formulas[smiles] = rdMolDescriptors.CalcMolFormula(mol)
        return formulas[smiles]
    for row in baseline:
        mid = row["mid"]; original = row["ordered_smiles"][:25]; keys = row["ordered_official_keys"][:25]
        spectrum = specs.get(mid)
        eligible = False
        if spectrum:
            mz = np.asarray(spectrum["mz"]); intens = np.asarray(spectrum["intensity"])
            eligible = ((np.isfinite(mz)&np.isfinite(intens)&(mz > 0)&(intens > 0)).sum() >= 8)
        eligible = bool(eligible and row["all_positive"] and row["d_max"] < .825)
        signal = scores.get(mid, {}) if eligible else {}; groups = defaultdict(list)
        for i, (smiles, key) in enumerate(zip(original, keys)):
            if key in signal and math.isfinite(signal[key]):
                groups[formula(smiles)].append(i)
        result = original.copy()
        for slots in groups.values():
            if len(slots) < 2 or max(signal[keys[i]] for i in slots)-min(signal[keys[i]] for i in slots) <= 1e-12:
                continue
            order = sorted(range(len(slots)), key=lambda j: (-signal[keys[slots[j]]], j))
            ranks = {j: index+1 for index, j in enumerate(order)}
            rational = {j: Fraction(1, 60+j+1)+Fraction(1, 60+ranks[j]) for j in range(len(slots))}
            fused = sorted(range(len(slots)), key=lambda j: -rational[j])
            for slot, j in zip(slots, fused):
                result[slot] = original[slots[j]]
        key_of = dict(zip(row["ordered_smiles"], row["ordered_official_keys"]))
        all_keys = [key_of[s] for s in result+row["ordered_smiles"][25:]]
        truth = row["truth_official_key14"]; expected = all_keys.index(truth)+1 if truth in all_keys else -1
        target = recorded[mid]
        assert target["mist_rank"] == expected and target["baseline_rank"] == row["baseline_rank"], mid
        assert target["truth_official_key14"] == truth and target["tier"] == row["tier"]
        assert target["eligible"] == eligible and target["changed"] == (result != original), mid
        assert target["absent_from_measured_canopus"] == (truth in absent)
        assert set(result) == set(original) and [formula(s) for s in result] == [formula(s) for s in original]
        for flag in ("raw_identity_changed", "official_alias_query", "known_alias_reference_leak", "all_positive"):
            assert target[flag] == row[flag]
        independent.append(target)
    predicates = {
        "by_tier": lambda r: True,
        "excluding_tautomer_alias_query": lambda r: not r["official_alias_query"],
        "identity_stable_sensitivity": lambda r: not r["raw_identity_changed"],
        "no_measured_canopus_source_overlap": lambda r: r["truth_official_key14"] in absent,
        "no_measured_canopus_source_overlap_and_identity_stable": lambda r: not r["raw_identity_changed"] and r["truth_official_key14"] in absent,
    }
    metric_groups = 0; dc_ok = True; d1_ok = True
    for name, predicate in predicates.items():
        for tier in TIERS:
            rows = [r for r in independent if r["tier"] == tier and predicate(r)]
            group = paired[name][tier]
            for method, field in (("baseline", "baseline_rank"), ("mist", "mist_rank")):
                expected = exact_metrics([r[field] for r in rows])
                for key, value in expected.items():
                    check_number(group[method][key], value, errors)
                expected_bins = Counter("absent" if rank <= 0 else "1" if rank == 1 else "2-5" if rank <= 5 else
                                        "6-25" if rank <= 25 else "26-100" if rank <= 100 else
                                        "101-500" if rank <= 500 else ">500" for rank in (r[field] for r in rows))
                assert group[method]["rank_distribution"] == dict(expected_bins)
                metric_groups += 1
            a = [r["baseline_rank"] for r in rows]; b = [r["mist_rank"] for r in rows]
            delta = sum((rr(y)-rr(x) for x, y in zip(a, b)), Fraction(0))/len(rows)
            check_number(group["delta_MRR@25"], float(delta), errors)
            deltas = np.asarray([float(rr(y)-rr(x)) for x, y in zip(a, b)])
            rng = np.random.default_rng(20261212)
            boot = [deltas[rng.integers(0, len(deltas), len(deltas))].mean() for _ in range(2000)]
            for actual, expected in zip(group["paired_bootstrap_95pct_delta_MRR@25"], np.quantile(boot, [.025, .975])):
                check_number(actual, float(expected), errors)
            assert group["rescues"] == {f"{k}->1": sum(x == k and y == 1 for x, y in zip(a, b)) for k in (2, 3, 4, 5)}
            assert group["rank1_damage"] == sum(x == 1 and y != 1 for x, y in zip(a, b))
            assert group["changed"] == sum(r["changed"] for r in rows) and group["eligible"] == sum(r["eligible"] for r in rows)
            if tier == "DC": dc_ok &= delta > 0
            if tier == "D1": d1_ok &= float(delta) >= -1e-12
    assert paired["dc_improved"] == dc_ok and paired["d1_nonregression"] == d1_ok
    assert paired["decision"] == ("KEEP" if dc_ok and d1_ok else "REJECT")
    return {"paired_rank_checks": len(independent), "paired_metric_groups": metric_groups, "decision": paired["decision"]}


def verify(folder, paired_path, workers):
    destination = folder / "independent_verification.json"
    if destination.exists():
        raise FileExistsError(destination)
    started = time.monotonic(); errors = []
    training, prepared, encoding, inference, scores = projection_bindings(folder)
    data = verify_data(folder, workers)
    import torch
    head = torch.load(folder / "head.pt", map_location="cpu", weights_only=False)
    for key, name in (("prepared_sha256", "prepared.json"), ("representations_sha256", "representations.json"), ("encoded_sha256", "encoded.npz"), ("encoding_sha256", "encoding.json"), ("audit_pretrain_sha256", "audit_pretrain.json")):
        assert head[key] == sha(folder / name)
    assert head["checkpoint_sha256"] == CHECKPOINT_HASH and head["seed"] == 20261212
    assert head["selected_epoch"] == training["best_epoch"]
    assert training["source_sha256"] == head["training_source_sha256"] == sha(folder / "executed_train.py")
    assert encoding["encoding_source_sha256"] == sha(folder / "executed_encode.py")
    assert inference["export_source_sha256"] == sha(folder / "executed_export.py")
    encoded = np.load(folder / "encoded.npz", allow_pickle=False)
    np.testing.assert_array_equal(encoded["rows"], [r["row"] for r in prepared["rows"]])
    assert encoded["h0"].shape == (len(prepared["rows"]), 1024) and np.isfinite(encoded["h0"]).all()
    epochs = training["epochs"]; assert 1 <= len(epochs) <= 20
    best = max(e["validation"]["structure_MRR@25"] for e in epochs)
    selected = next(e["epoch"] for e in epochs if e["validation"]["structure_MRR@25"] == best)
    assert selected == training["best_epoch"] and best == training["best_structure_MRR@25"]
    for epoch in epochs:
        assert epoch["validation"]["n_rows"] == prepared["summary"]["val"]["eligible_rows"]
        assert epoch["validation"]["n_structures"] == prepared["summary"]["val"]["eligible_structures"]
    report = {"created_utc": now(), "all_checks_passed": True,
              "method": "Independent all-selected RDKit identity/source-feature audit, float64 sparse Linear projection reconstruction, float64 cosine, sorted worst-tie ranks and exact Fraction MRR/RRF60",
              "data_audit": data, **verify_embeddings(folder, scores, head), **verify_standalone(folder, scores, errors), **verify_paired(folder, paired_path, scores, errors),
              "max_metric_error": max(errors, default=0.0), "seconds": time.monotonic()-started,
              "selection_used_NP": False, "pretraining_limitation": prepared["pretraining_limitation"],
              "files": {str(path.resolve()): {"sha256": sha(path), "size_bytes": path.stat().st_size} for path in
                        [Path(__file__), folder / "head.pt", folder / "prepared.json", folder / "training.json", folder / "encoding.json", folder / "encoded.npz", folder / "representations.json", folder / "audit_pretrain.json", folder / "inference.json", folder / "scores.json", folder / "np_h0.npz", folder / "np_candidate_embeddings.npz", folder / "np_literal_representations.json", folder / "standalone.json", folder / "peer_review_data.json", paired_path]}}
    save(destination, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "data_audit")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("data", "standalone", "verify"), required=True)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--paired", type=Path, default=DEFAULT_PAIRED)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "data": verify_data(args.artifacts, args.workers)
    elif args.stage == "standalone": standalone(args.artifacts)
    else: verify(args.artifacts, args.paired, args.workers)


if __name__ == "__main__":
    main()
