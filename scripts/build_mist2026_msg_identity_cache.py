"""Build the complete hash-bound released MSG official-identity exclusion cache.

This augments the completed immutable NP-overlap census without changing it.
Every distinct measured-source literal is recomputed, not inferred from provided
InChIKeys. Only an exclusive new cache is written.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from rdkit import rdBase
import audit_mist2026_msg_overlap as source_audit

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "assets/mist2026/msg_metadata"
OUT = META / "official_identities_rdkit2026033.json"
CENSUS = ROOT / "artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json"


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.monotonic()
    assert rdBase.rdkitVersion == "2026.03.3"
    labels_path = META / "data/msg_all/labels.tsv"
    splits_path = META / "data/msg_all/splits/split.tsv"
    inventory_path = META / "inventory.json"
    inventory = source_audit.load(inventory_path)
    census = source_audit.load(CENSUS)
    assert census["all_checks_passed"] and census["all_processed_measured_source"]["official_structures"] == 28909
    expected = {}
    for artifact in inventory["artifacts"].values():
        for entry in artifact["selected_files"]:
            expected[Path(entry["path"]).resolve()] = entry["sha256"]
    assert source_audit.sha(labels_path) == expected[labels_path.resolve()]
    assert source_audit.sha(splits_path) == expected[splits_path.resolve()]
    with labels_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    with splits_path.open(encoding="utf-8", newline="") as handle:
        splits = {row["name"]: row["split"] for row in csv.DictReader(handle, delimiter="\t")}
    literals = sorted({row["smiles"] for row in rows})
    print(f"[MSG full-cache] independently canonicalizing {len(literals)} source literals", flush=True)
    identities = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for number, (smiles, identity) in enumerate(pool.map(source_audit.canonicalize, literals, chunksize=8), 1):
            identities[smiles] = {"raw_key14": identity[0], "official_key14": identity[1]}
            if number % 5000 == 0:
                print(f"[MSG full-cache] {number}/{len(literals)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    keys_by_split = defaultdict(set)
    for row in rows:
        keys_by_split[splits[row["spec"]]].add(identities[row["smiles"]]["official_key14"])
    all_keys = set().union(*keys_by_split.values())
    assert len(all_keys) == 28909
    for split, keys in keys_by_split.items():
        assert len(keys) == census["released_compact"][split]["official_structures"]
        reference_overlap = set(census["released_compact"][split]["np_official_overlap_keys"])
        assert reference_overlap <= keys
    assert set(census["all_processed_measured_source"]["np_official_overlap_keys"]) <= all_keys
    assert all_keys.isdisjoint(census["all_processed_measured_source"]["np_official_absent_keys"])
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not keys_by_split[a] & keys_by_split[b]
    bound_paths = [Path(__file__), Path(source_audit.__file__), labels_path, splits_path, inventory_path, CENSUS]
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "all_checks_passed": True, "purpose": "Complete independently canonicalized measured MSG source exclusion set; use before positive eligibility and before any gradient", "identity": "RDKit2026.03.3 default TautomerEnumerator.Canonicalize -> InChIKey first14", "rdkit": rdBase.rdkitVersion, "source_labels": len(rows), "distinct_literal_smiles": len(identities), "official_key_count": len(all_keys), "all_official_keys": sorted(all_keys), "official_keys_by_split": {split: sorted(keys) for split, keys in keys_by_split.items()}, "identities_by_literal_smiles": identities, "bindings": {str(path): {"sha256": source_audit.sha(path), "bytes": path.stat().st_size} for path in bound_paths}, "source_archives": {name: {"sha256": entry["sha256"], "bytes": entry["bytes"], "url": entry["url"]} for name, entry in inventory["artifacts"].items()}, "limits": "Released measured-source identity set; does not erase pretraining exposure or prove individual historical gradient draws.", "seconds": time.monotonic() - started}
    with OUT.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print({"output": str(OUT), "sha256": source_audit.sha(OUT), "official_keys": len(all_keys), "source_literals": len(identities), "seconds": result["seconds"]}, flush=True)


if __name__ == "__main__":
    main()
