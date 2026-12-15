"""Verify an executed private CPU port against its exact local build.

The Kaggle API reserializes notebook JSON.  Source verification therefore uses
canonical code-cell content, while output verification downloads the requested
immutable notebook version through Kaggle's versioned output endpoint rather
than the current-session endpoint (which can point at a different run).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetKernelRequest,
    ApiDownloadKernelOutputRequest,
)

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "artifacts" / "validation"

PORTS = {
    "v168": {
        "kernel": "abhishek6545/casmi26-v168-sett79-strict-cpu",
        "local": ROOT / "artifacts/kaggle_v168_strict_cpu_kernel",
        "ranker_prefix": "v165_",
        "strict_rescue": True,
    },
    "v165": {
        "kernel": "abhishek6545/casmi26-v165-sett79-d2e1-cpu",
        "local": ROOT / "artifacts/kaggle_v165_cpu_kernel",
        "ranker_prefix": "v165_",
        "strict_rescue": False,
    },
    "v164": {
        "kernel": "abhishek6545/casmi26-v164-iter17-swap-d2-ens52-cpu",
        "local": ROOT / "artifacts/kaggle_v164_cpu_kernel",
        "ranker_prefix": "v164",
        "strict_rescue": False,
    },
}

OUTPUT_PATTERN = re.compile(
    r"(^|/)(?:submission\.csv|.*e160_12arch_fdb_audit\.json|.*e160_11arch_atompeak_audit\.json)$"
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_cells(notebook: dict) -> list[str]:
    return [
        "".join(cell.get("source", "") if isinstance(cell.get("source", ""), list)
                 else [cell.get("source", "")])
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") == "code"
    ]


def local_manifest(spec: dict) -> tuple[dict, Path, list[str]]:
    metadata_path = spec["local"] / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    notebook_path = spec["local"] / metadata["code_file"]
    notebook = json.loads(notebook_path.read_bytes())
    cells = canonical_cells(notebook)
    if len(cells) != 41:
        raise ValueError(f"expected 41 code cells, got {len(cells)}")
    for source in cells:
        compile(source, "<local CPU port>", "exec")
    return metadata, notebook_path, cells


def remote_kernel(api: KaggleApi, kernel: str) -> tuple[object, object]:
    owner, slug = kernel.split("/", 1)
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = owner, slug
    with api.build_kaggle_client() as client:
        info = client.kernels.kernels_api_client.get_kernel(request)
    return info.metadata, info.blob


def _safe_member(name: str) -> PurePosixPath:
    normalized = name.replace("\\", "/")
    parts = PurePosixPath(normalized)
    if parts.is_absolute() or ".." in parts.parts or ":" in normalized:
        raise ValueError(f"unsafe output path: {name}")
    return parts


def download_outputs(api: KaggleApi, kernel: str, version: int, output: Path) -> dict:
    """Download the selected files from one specific Kaggle notebook version."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    owner, slug = kernel.split("/", 1)
    downloaded = []
    with api.build_kaggle_client() as client:
        request = ApiDownloadKernelOutputRequest()
        request.owner_slug, request.kernel_slug = owner, slug
        request.version_number = version
        response = client.kernels.kernels_api_client.download_kernel_output(request)

    archive = response.content
    if not archive:
        raise RuntimeError(f"Kaggle returned no output archive for {kernel} v{version}")
    try:
        archive_zip = zipfile.ZipFile(io.BytesIO(archive))
        members = archive_zip.infolist()
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Kaggle returned a non-ZIP output for {kernel} v{version}") from exc
    listed = [member.filename.replace("\\", "/") for member in members]
    for member in members:
        name = member.filename.replace("\\", "/")
        if not OUTPUT_PATTERN.search(name):
            continue
        parts = _safe_member(name)
        if member.is_dir():
            continue
        target = output.joinpath(*parts.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = archive_zip.read(member)
        target.write_bytes(data)
        downloaded.append({"file": name, "bytes": len(data), "sha256": sha(data)})
    if not downloaded:
        raise RuntimeError(
            f"Kaggle output archive for {kernel} v{version} has no selected files; "
            f"members={listed}"
        )
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "kernel": kernel,
        "version": version,
        "endpoint": "versioned kernel output ZIP",
        "archive_bytes": len(archive),
        "archive_sha256": sha(archive),
        "listed": listed,
        "downloaded": downloaded,
    }
    (output / "download-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def find_output(folder: Path, suffix: str) -> Path:
    hits = sorted(folder.rglob(suffix))
    if len(hits) != 1:
        raise ValueError(f"expected one {suffix}, found {len(hits)} in {folder}")
    return hits[0]


def check_submission(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or set(rows[0]) != {"molecule_id", "smiles"}:
        raise ValueError("submission.csv has an unexpected header or no rows")
    if len(rows) != 400:
        raise ValueError(f"submission.csv has {len(rows)} rows; expected the 400-row test set")
    ids = [row["molecule_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("submission contains duplicate molecule IDs")
    lengths = []
    for row in rows:
        guesses = [s for s in row["smiles"].split(";") if s]
        if not 1 <= len(guesses) <= 25 or len(guesses) != len(set(guesses)):
            raise ValueError(f"malformed candidate list for {row['molecule_id']}")
        lengths.append(len(guesses))
    return {
        "rows": len(rows),
        "unique_ids": len(set(ids)),
        "candidate_count_min": min(lengths),
        "candidate_count_max": max(lengths),
        "candidate_count_histogram": {str(n): lengths.count(n) for n in sorted(set(lengths))},
        "sha256": sha(path.read_bytes()),
    }


def check_audit(path: Path, ranker_prefix: str, strict_rescue: bool) -> dict:
    audit = json.loads(path.read_bytes())
    required = ("status", "device", "all_eight_self_ok", "d2_ok", "meta_ranker_ok",
                "fp_stats", "graph_fail")
    if strict_rescue:
        required += ("s2m_ok", "c3_ok", "ext_rescue_ok")
    missing = [key for key in required if key not in audit]
    if missing:
        raise ValueError(f"audit missing keys: {missing}")
    if audit["status"] != "written" or audit["device"] != "cpu":
        raise ValueError(f"incomplete CPU audit: {audit.get('status')} / {audit.get('device')}")
    checks = ("all_eight_self_ok", "d2_ok", "meta_ranker_ok")
    if strict_rescue:
        checks += ("s2m_ok", "c3_ok", "ext_rescue_ok")
    for key in checks:
        if audit[key] is not True:
            raise ValueError(f"{key} did not pass")
    if audit["fp_stats"].get("rdkit_fail", 0) != 0 or audit["graph_fail"] != 0:
        raise ValueError("chemistry or graph feature failures in remote audit")
    version = str(audit.get("ranker_version", ""))
    if version and ranker_prefix not in version:
        raise ValueError(f"unexpected ranker version: {version}")
    return audit


def verify(name: str, version: int) -> Path:
    spec = PORTS[name]
    local_meta, local_notebook, local_cells = local_manifest(spec)
    api = KaggleApi()
    api.authenticate()
    metadata, blob = remote_kernel(api, spec["kernel"])
    status = api.kernels_status(spec["kernel"])
    status_name = status.status.name
    if metadata.current_version_number != version:
        raise ValueError(f"expected version {version}, got {metadata.current_version_number}")
    if status_name != "COMPLETE":
        raise RuntimeError(f"remote status is {status_name}")
    remote_source = json.loads(blob.source) if isinstance(blob.source, str) else blob.source
    remote_cells = canonical_cells(remote_source)
    if remote_cells != local_cells:
        raise ValueError("remote canonical code cells differ from local build")
    for attr in ("dataset_data_sources", "kernel_data_sources", "model_data_sources", "competition_data_sources"):
        local_key = {
            "dataset_data_sources": "dataset_sources",
            "kernel_data_sources": "kernel_sources",
            "model_data_sources": "model_sources",
            "competition_data_sources": "competition_sources",
        }[attr]
        if sorted(getattr(metadata, attr) or []) != sorted(local_meta.get(local_key) or []):
            raise ValueError(f"{attr} differs from local metadata")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "artifacts" / f"remote_{name}_cpu_{stamp}"
    output_receipt = download_outputs(api, spec["kernel"], version, out_dir)
    submission = check_submission(find_output(out_dir, "submission.csv"))
    audit_path = find_output(out_dir, "neon17_e160_12arch_fdb_audit.json")
    audit = check_audit(audit_path, spec["ranker_prefix"], spec["strict_rescue"])
    final_status = api.kernels_status(spec["kernel"]).status.name
    if final_status != "COMPLETE":
        raise RuntimeError(f"remote status changed to {final_status}")
    result = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "port": name,
        "kernel": spec["kernel"],
        "version": version,
        "status": final_status,
        "local_notebook": local_notebook.relative_to(ROOT).as_posix(),
        "local_notebook_sha256": sha(local_notebook.read_bytes()),
        "local_notebook_bytes": local_notebook.stat().st_size,
        "canonical_source_sha256": sha("".join(local_cells).encode()),
        "canonical_source_equal": True,
        "remote_source_sha256": sha("".join(remote_cells).encode()),
        "output_folder": out_dir.relative_to(ROOT).as_posix(),
        "output_receipt": output_receipt,
        "submission": submission,
        "audit": audit,
        "decision": "KEEP as authenticated remote execution evidence; no leaderboard score inferred",
    }
    receipt = VAL / f"cpu_{name}_remote_verified_{stamp}.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(receipt)
    print(json.dumps({"port": name, "rows": submission["rows"], "audit_status": audit["status"],
                      "d2_scored": audit.get("d2_scored"), "ranker": audit.get("ranker_version")}, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", choices=sorted(PORTS))
    parser.add_argument("--version", required=True, type=int)
    args = parser.parse_args()
    verify(args.port, args.version)


if __name__ == "__main__":
    main()
