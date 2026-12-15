"""Build the strict, protected-leader v167 pool-rescue variant."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import build_v167_kernel as base

OUTPUT = ROOT / "artifacts/kaggle_v167_strict_kernel"
KERNEL = "abhishek6545/casmi26-v167-class3-pool-rescue-strict"
TITLE = "CASMI26 v167 Strict Class3 Pool Rescue"


def build(output: Path = OUTPUT, source: Path = base.SOURCE_DIR) -> None:
    base.build(
        source=source,
        output=output,
        strict_only=True,
        kernel=KERNEL,
        title=TITLE,
    )


if __name__ == "__main__":
    build()
