"""Download selected current Kaggle outputs with pagination and an explicit version caveat."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest


def fetch(kernel: str, version: int, output: Path, pattern: str):
    if output.exists():
        raise FileExistsError(f"Use a fresh evidence directory: {output}")
    output.mkdir(parents=True)
    owner, slug = kernel.split("/")
    api = KaggleApi()
    api.authenticate()
    matcher = re.compile(pattern)
    files, downloaded, pages, token, seen_tokens = [], [], 0, None, set()
    with api.build_kaggle_client() as client:
        while True:
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner
            request.kernel_slug = slug
            # The SDK's version_label='1' returns HTTP404 on this endpoint.
            # Fetch current outputs; never claim the requested version was verified.
            request.page_size = 100
            if token:
                request.page_token = token
            response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            pages += 1
            if response.log:
                log_path = output / f"{slug}.log"
                if not log_path.exists():
                    log_path.write_text(response.log, encoding="utf-8")
            for item in response.files:
                name = item.file_name
                files.append(name)
                if not matcher.search(name):
                    continue
                parts = PurePosixPath(name.replace("\\", "/"))
                if parts.is_absolute() or ".." in parts.parts or ":" in name:
                    raise ValueError(f"Unsafe remote path: {name}")
                target = output.joinpath(*parts.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                hasher = hashlib.sha256()
                size = 0
                with requests.get(item.url, stream=True, timeout=(30, 120)) as download:
                    download.raise_for_status()
                    with target.open("xb") as handle:
                        for chunk in download.iter_content(1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                                hasher.update(chunk)
                                size += len(chunk)
                downloaded.append({"file": name, "bytes": size, "sha256": hasher.hexdigest()})
            token = response.next_page_token
            if not token:
                break
            if token in seen_tokens:
                raise RuntimeError("Kaggle repeated the output page token")
            seen_tokens.add(token)
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "kernel": kernel,
               "requested_version_reference": version, "resolved_version_verified": False,
               "version_limit": "Kaggle current-output endpoint; compare embedded runtime hashes and immutable push receipt before attribution.",
               "pages": pages, "pattern": pattern,
               "files": files, "downloaded": downloaded}
    (output / "download-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"kernel": kernel, "version": version, "pages": pages,
                      "available_count": len(files), "downloaded": downloaded}, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pattern", default=r"(^|/)(submission[^/]*\.csv|frozen_candidate_evidence\.parquet|mist_overlay_audit\.json|inference_audit\.json|inference\.json|scores\.json)$")
    args = parser.parse_args()
    fetch(args.kernel, args.version, args.output, args.pattern)
