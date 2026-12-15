"""Offline lossless reassembly of spec2mol_np_best.pt from Git split parts."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
meta = json.loads((HERE / "spec2mol_np_best.sha256.json").read_text(encoding="utf-8"))
out = HERE / meta["filename"]
data = b"".join((HERE / p).read_bytes() for p in meta["parts"])
assert len(data) == meta["total_bytes"], f"Size mismatch: {len(data)} != {meta['total_bytes']}"
sha = hashlib.sha256(data).hexdigest()
assert sha == meta["sha256"], f"SHA256 mismatch: {sha} != {meta['sha256']}"
out.write_bytes(data)
print(f"Restored {out} ({len(data):,} bytes, sha256={sha})")
