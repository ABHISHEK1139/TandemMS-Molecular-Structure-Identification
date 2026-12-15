"""Independent official-identity census of the published MSG measured source.

Run download_mist2026_msg_metadata.py first. This audit joins every released
compact logical row to its original label/split and canonicalizes every distinct
source/NP truth SMILES using RDKit2026.03.3 defaults. It does not run inference,
train, select a model, or overwrite a report.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "assets/mist2026/msg_metadata"
OUT = ROOT / "artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json"
COHORT = ROOT / "artifacts/mist_np_gate_20261212"
PAIRED = ROOT / "artifacts/validation/mist2026_msg_np_gate_decision_20261212.json"
CHECKPOINT = ROOT / "artifacts/external_models/mist2026/mist_msg_noaug.ckpt"
CHECKPOINT_SHA = "97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447"
EXPECTED = {"train": 194119, "val": 19429, "test": 17556}
TAUTOMERS = None


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonicalize(smiles):
    global TAUTOMERS
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    if TAUTOMERS is None:
        TAUTOMERS = rdMolStandardize.TautomerEnumerator()
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid source SMILES: {smiles!r}")
    raw = Chem.MolToInchiKey(molecule)[:14]
    official = Chem.MolToInchiKey(TAUTOMERS.Canonicalize(molecule))[:14]
    assert re.fullmatch(r"[A-Z]{14}", raw) and re.fullmatch(r"[A-Z]{14}", official)
    return smiles, (raw, official)


def summarize(keys, np_keys):
    shared = sorted(set(keys) & np_keys)
    absent = sorted(np_keys - set(keys))
    return {"official_structures": len(set(keys)), "np_official_overlap": len(shared), "np_official_overlap_keys": shared, "np_official_absent": len(absent), "np_official_absent_keys": absent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.monotonic()
    assert rdBase.rdkitVersion == "2026.03.3"
    assert sha(CHECKPOINT) == CHECKPOINT_SHA
    inventory_path = META / "inventory.json"
    inventory = load(inventory_path)
    files = [Path(__file__), ROOT / "scripts/download_mist2026_msg_metadata.py", inventory_path, CHECKPOINT]
    for artifact in inventory["artifacts"].values():
        assert sha(artifact["path"]) == artifact["sha256"]
        for item in artifact["selected_files"]:
            assert sha(item["path"]) == item["sha256"]
            files.append(Path(item["path"]))
    labels_path = META / "data/msg_all/labels.tsv"
    split_path = META / "data/msg_all/splits/split.tsv"
    with labels_path.open(encoding="utf-8", newline="") as handle:
        labels = list(csv.DictReader(handle, delimiter="\t"))
    with split_path.open(encoding="utf-8", newline="") as handle:
        split_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert labels and set(("spec", "smiles", "inchikey")) <= labels[0].keys()
    assert split_rows and set(split_rows[0]) == {"name", "split"}
    by_name = {r["spec"]: r for r in labels}
    split_of = {r["name"]: r["split"] for r in split_rows}
    assert len(by_name) == len(labels) and len(split_of) == len(split_rows)
    assert set(split_of) <= set(by_name)
    assert set(split_of.values()) <= set(EXPECTED)
    primary_path = COHORT / "primary_queries.json"
    truth_path = COHORT / "truth_with_identity_flags.json"
    primary = [r for r in load(primary_path)["rows"] if r["included_in_primary_metrics"]]
    np_keys = {r["official_key14"] for r in primary}
    truth = [r for r in load(truth_path)["rows"] if r["tier"] == "DC"]
    assert len(primary) == len(np_keys) == len(truth) == 612
    files.extend((primary_path, truth_path))
    all_smiles = sorted({r["smiles"] for r in labels} | {r["truth_smiles"] for r in truth})
    print(f"[MSG identity] {len(labels)} source labels; {len(all_smiles)} distinct source/NP literals", flush=True)
    identities = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for number, (smiles, identity) in enumerate(pool.map(canonicalize, all_smiles, chunksize=8), 1):
            identities[smiles] = identity
            if number % 5000 == 0:
                print(f"[MSG identity] {number}/{len(all_smiles)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    for row in truth:
        assert identities[row["truth_smiles"]][1] == row["truth_official_key14"]
    source_keys = {identities[r["smiles"]][1] for r in labels}
    source_by_split = defaultdict(set)
    source_split_counts = Counter()
    raw_mismatch = official_changed = 0
    for row in labels:
        raw, official = identities[row["smiles"]]
        raw_mismatch += raw != row["inchikey"].split("-")[0][:14]
        official_changed += raw != official
        split = split_of.get(row["spec"], "unassigned")
        source_by_split[split].add(official)
        source_split_counts[split] += 1
    compact = {}
    compact_keys = {}
    for split, expected in EXPECTED.items():
        cache = META / "data/compact/msg" / split
        manifest_path = cache / "manifest.json"
        manifest = load(manifest_path)
        assert manifest["rows"] == expected and manifest["dataset_name"] == "msg_all"
        assert manifest["kind"] == "real_spectrum" and manifest["split"] == split
        assert manifest["source_contract"]["source_type"] == "real"
        keys = set()
        sources = set()
        names_seen = set()
        count = 0
        for part in manifest["parts"]:
            part_path = (cache / part.get("source", part["path"])).resolve()
            assert part_path.is_relative_to(META.resolve())
            names = np.load(part_path / "names.npy", allow_pickle=False)
            structures = np.load(part_path / "structure_ids.npy", allow_pickle=False)
            assert len(names) == len(structures)
            if part.get("index") is not None:
                index_path = (cache / part["index"]).resolve()
                indices = np.load(index_path, allow_pickle=False)
                assert indices.shape == (part["rows"],)
                assert np.issubdtype(indices.dtype, np.integer)
                assert (indices >= 0).all() and (indices < len(names)).all()
                names, structures = names[indices], structures[indices]
            assert len(names) == part["rows"]
            for name, structure in zip(names.tolist(), structures.tolist()):
                assert name not in names_seen, (split, name)
                names_seen.add(name)
                assert "_collision " in name
                source = name.rsplit("_collision ", 1)[0]
                assert source in by_name and split_of[source] == split, (split, name)
                row = by_name[source]
                assert structure == row["inchikey"].split("-")[0][:14], (name, structure)
                sources.add(source)
                keys.add(identities[row["smiles"]][1])
                count += 1
        assert count == expected
        compact_keys[split] = keys
        compact[split] = {"logical_rows_verified": count, "source_spectrum_labels": len(sources), "source_manifest_sha256": manifest["source_manifest_sha256"], **summarize(keys, np_keys)}
    all_absent = np_keys - source_keys
    stable = {r["official_key14"] for r in primary if not r["raw_identity_changed"]}
    assert len(stable) == 580
    paired = load(PAIRED)
    assert paired["model_id"] == "modern_msg_noaug" and paired["checkpoint_sha256"] == CHECKPOINT_SHA
    sensitivity = {}
    for name, keys in {"absent_from_all_released_measured_msg_source": all_absent, "identity_stable_and_absent_all_released_measured_msg_source": all_absent & stable}.items():
        sensitivity[name] = {}
        for tier in ("DC", "D1", "D2"):
            subset = [r for r in paired["rows"] if r["tier"] == tier and r["truth_official_key14"] in keys]
            assert len(subset) == len(keys)
            def rr(rank):
                return Fraction(1, rank) if 1 <= rank <= 25 else Fraction(0)
            metrics = {}
            for method, field in (("baseline", "baseline_rank"), ("mist", "mist_rank")):
                ranks = [r[field] for r in subset]
                metrics[method] = {"n": len(ranks), "MRR@25": float(sum((rr(r) for r in ranks), Fraction(0)) / len(ranks)) if ranks else None}
                for k in (1, 5, 10, 25, 100, 500):
                    metrics[method][f"Recall@{k}"] = sum(1 <= r <= k for r in ranks) / len(ranks) if ranks else None
            metrics["delta_MRR@25"] = metrics["mist"]["MRR@25"] - metrics["baseline"]["MRR@25"] if subset else None
            metrics["rescues"] = {f"{k}->1": sum(r["baseline_rank"] == k and r["mist_rank"] == 1 for r in subset) for k in (2, 3, 4, 5)}
            metrics["rank1_damage"] = sum(r["baseline_rank"] == 1 and r["mist_rank"] != 1 for r in subset)
            sensitivity[name][tier] = metrics
    files.append(PAIRED)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "all_checks_passed": True, "model_id": "modern_msg_noaug_v2", "checkpoint_sha256": CHECKPOINT_SHA, "release": "https://zenodo.org/records/24964821", "identity": "RDKit2026.03.3 default TautomerEnumerator.Canonicalize -> InChIKey first14", "rdkit": rdBase.rdkitVersion, "distinct_literal_smiles_canonicalized": len(all_smiles), "processed_source_labels": len(labels), "processed_source_split_rows": len(split_rows), "processed_source_labels_by_split": dict(source_split_counts), "source_provided_vs_recomputed_raw_key_mismatch_rows": raw_mismatch, "source_official_identity_changed_rows": official_changed, "all_processed_measured_source": summarize(source_keys, np_keys), "processed_source_by_split": {name: summarize(keys, np_keys) for name, keys in source_by_split.items()}, "released_compact": compact, "compact_official_split_intersections": {f"{a}_{b}": len(compact_keys[a] & compact_keys[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}, "identity_stable_and_absent_all_source_keys": sorted(all_absent & stable), "new_msg_source_absent_sensitivity": sensitivity, "limits": ["These are overlaps with the published msg_all labels and released compact train/val/test selections, not proof of which individual rows received a gradient before step12000.", "The released checkpoint retains sanitized configuration and an original-checkpoint hash, not a complete training-draw ledger or a cryptographic binding to the released dataset manifest.", "Absence is scoped to all released measured MSG source labels. It is not a general chemical novelty or unknown-external-source guarantee.", "The noaug recipe uses measured real_train only; stochastic spectrum regularization is still enabled.", "CANOPUS212/199 remain CANOPUS-absence cohorts and are not renamed MSG-unseen.", "This source census and its new sensitivity do not alter the fixed negative promotion decision or select inference/fusion parameters."], "files": {str(path): {"sha256": sha(path), "bytes": path.stat().st_size} for path in dict.fromkeys(files)}, "seconds": time.monotonic() - started}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print({key: report[key] for key in ("all_checks_passed", "processed_source_labels", "distinct_literal_smiles_canonicalized", "source_provided_vs_recomputed_raw_key_mismatch_rows", "source_official_identity_changed_rows", "compact_official_split_intersections", "seconds")}, flush=True)
    print({name: {k: v for k, v in value.items() if not k.endswith("_keys")} for name, value in {"all_source": report["all_processed_measured_source"], **compact}.items()}, flush=True)
    print({name: {tier: (value["baseline"]["n"], value["delta_MRR@25"]) for tier, value in tiers.items()} for name, tiers in sensitivity.items()}, flush=True)


if __name__ == "__main__":
    main()
