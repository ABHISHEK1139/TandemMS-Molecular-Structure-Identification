"""Fetch checksum-verified published MSG source metadata and compact manifests.

No checkpoint inference, model selection, score changes, or archive extraction of
spectra is performed. All outputs are new or byte-identical reused files.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/mist2026/msg_metadata"
CATALOG = ROOT / "artifacts/external_models/mist2026/MIST-main/src/mist/artifacts.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for piece in iter(lambda: handle.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == payload, f"Existing file differs: {path}"
        return
    with path.open("xb") as handle:
        handle.write(payload)


def main() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))["artifacts"]
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"release": "10.5281/zenodo.24964821", "catalog_sha256": digest(CATALOG), "artifacts": {}}
    for artifact_name in ("msg-compact", "msg-source"):
        spec = catalog[artifact_name]
        archive = OUT / spec["filename"]
        if not archive.exists():
            print(f"[download] {artifact_name} {spec['url']}", flush=True)
            response = requests.get(spec["url"], stream=True, timeout=(30, 180))
            response.raise_for_status()
            total = 0
            with archive.open("xb") as handle:
                for piece in response.iter_content(4 << 20):
                    if piece:
                        handle.write(piece)
                        total += len(piece)
                        if total % (32 << 20) < len(piece):
                            print(f"[download] {artifact_name} {total:,} bytes", flush=True)
            response.close()
        actual = digest(archive)
        assert actual == spec["sha256"], (archive, actual, spec["sha256"])
        selected = []
        members = []
        with tarfile.open(archive, "r|gz") as tf:
            for member in tf:
                members.append({"name": member.name, "size": member.size})
                normalized = member.name.removeprefix("./")
                source_metadata = normalized in {
                    "data/msg_all/labels.tsv", "data/msg_all/splits/split.tsv"
                }
                compact_metadata = normalized.startswith("data/compact/msg/") and (
                    Path(normalized).name in {"manifest.json", "names.npy", "structure_ids.npy"}
                    or (normalized.endswith(".npy") and "index" in Path(normalized).name)
                )
                if not member.isfile() or not (source_metadata or compact_metadata):
                    continue
                target = (OUT / normalized).resolve()
                assert target.is_relative_to(OUT.resolve()), target
                stream = tf.extractfile(member)
                assert stream is not None
                payload = stream.read()
                assert len(payload) == member.size
                write_once(target, payload)
                selected.append({"archive_member": normalized, "path": str(target), "size": member.size, "sha256": hashlib.sha256(payload).hexdigest()})
        result["artifacts"][artifact_name] = {"url": spec["url"], "path": str(archive), "sha256": actual, "bytes": archive.stat().st_size, "archive_members": members, "selected_files": selected}
        print(f"[verified] {artifact_name} {archive.stat().st_size:,} bytes; {len(selected)} metadata files", flush=True)
    inventory = OUT / "inventory.json"
    write_once(inventory, (json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(f"[complete] {inventory}", flush=True)


if __name__ == "__main__":
    main()
