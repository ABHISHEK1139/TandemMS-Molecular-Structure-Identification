"""Package audited modern MIST assets for offline Kaggle inference."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    repo = ROOT / "artifacts/external_models/mist2026/MIST-main"
    assets = {
        "mist_canopus_aug.ckpt": ROOT / "assets/mist2026/mist_canopus_aug.ckpt",
        # Kaggle expands .zip uploads. An opaque suffix preserves the bytes.
        "MIST-main.zip.blob": repo.parent / "MIST-main.zip",
        "mist_src.zip.blob": ROOT / "artifacts/kaggle_dataset_mist/mist_src.zip",
        "mist_min_infer.py": ROOT / "scripts/mist_min_infer.py",
        "LICENSE.md": repo / "LICENSE.md",
        "NOTICE.md": repo / "NOTICE.md",
    }
    if digest(assets["mist_canopus_aug.ckpt"]) != EXPECTED:
        raise RuntimeError("Checkpoint differs from official December 8 release")
    hashes = {}
    for name, source in assets.items():
        target = output / name
        if target.exists() and digest(target) != digest(source):
            raise FileExistsError(f"Existing package asset differs: {target}")
        if not target.exists():
            shutil.copy2(source, target)
        hashes[name] = digest(target)
    manifest = {
        "schema_version": 1, "model_id": "modern_canopus_aug",
        "repository": "https://github.com/coleygroup/MIST",
        "source_commit": "16611b064d6879e1ee6e50a4f97413940835f3e4",
        "checkpoint_url": "https://zenodo.org/records/24964821/files/mist_canopus_aug.ckpt",
        "checkpoint_license_notice": "Official NOTICE.md declares separate Zenodo models and data MIT",
        "legacy_source_commit": "126649324655f00f8a8707f75a0c0492b11cbb4f",
        "legacy_source_use": "Candidate-formula subformula assignment only; no legacy model weights included",
        "legacy_source_license": "MIT, copyright 2022 Samuel Goldman; full notice in LICENSE.md",
        "training_overlap": "Measured CANOPUS train overlaps 331/612 NP queries; synthetic overlap unmeasured",
        "files_sha256": hashes,
    }
    (output / "asset-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    metadata = {
        "title": "CASMI26 official MIST 2026 CANOPUS runtime",
        "id": "abhishek6545/casmi26-mist2026-canopus-runtime",
        "licenses": [{"name": "other"}],
        "description": "Official MIT MIST CANOPUS-aug EMA weights and source; exact hashes and full copyright notice included. Candidate-formula assignment uses attributed legacy MIT code. No CASMI truth labels included.",
    }
    (output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/kaggle_dataset_mist2026")
    build(parser.parse_args().output)
