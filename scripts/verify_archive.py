"""Check the research archive with Python's standard library. Never load pickle data."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def checksum(path):
    if path.suffix in {".py", ".json", ".md", ".txt", ".ipynb"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    entries = json.loads((ROOT / "docs/archive_checksums.json").read_bytes())
    bad = [name for name, expected in entries.items()
           if not (ROOT / name).is_file() or checksum(ROOT / name) != expected]
    if bad:
        raise SystemExit("Missing or changed files\n" + "\n".join(bad))
    folders = list((ROOT / "kernels").glob("*/*/kernel-metadata.json"))
    for path in folders:
        source = path.parent / json.loads(path.read_bytes())["code_file"]
        if not source.is_file():
            raise SystemExit(f"Missing kernel source {source}")
        if source.suffix == ".ipynb":
            json.loads(source.read_bytes())
    if not folders:
        raise SystemExit("Missing kernel archive")
    print(f"Verified {len(entries)} checksums and {len(folders)} kernel entry points.")


if __name__ == "__main__":
    main()
