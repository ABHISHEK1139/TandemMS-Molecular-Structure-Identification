"""Recover exact notebook excerpts without executing their contents."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = next((ROOT / "kernels").glob("*/kaggle_v162_kernel/*.ipynb"))


def extract(notebook, index, digest, target):
    cell = json.loads(notebook.read_bytes())["cells"][index]
    data = "".join(cell["source"]).replace("\r\n", "\n").encode()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected source for {target.name}")
    if target.exists() and target.read_bytes().replace(b"\r\n", b"\n") == data:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        output.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swx", type=Path, help="Local copy of the original swx7ppj notebook")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scratch")
    args = parser.parse_args()
    extract(ARCHIVE, 39, "d89dd2323e1c1b3efe2259c8df3b8b3a8a49fb753655a872983976f652afb6b6",
            args.output / "_tmp_src_c40.py")
    extract(ARCHIVE, 40, "205b3a94ddf7088b3a5b726b8ae65658cf7ba6eeb9b43c770ef748f51cb4a2ae",
            args.output / "_tmp_src_c41.py")
    if args.swx:
        extract(args.swx, 39, "da531d8d1bd856b8898577ba39a20bdc5c12b1aed52044faee437e157c9b0cf2",
                args.output / "swx7ppj_cell39.py")
