"""Install a verified isolated CUDA wheel and compare real MIST GPU/CPU output.

Run download/install with the CPU project interpreter, then verify with venv_gpu.
No package in the CPU environment is changed. Downloads resume by bounded ranges.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import importlib.util
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from urllib.parse import unquote, urljoin, urlsplit, parse_qs
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "artifacts/cuda_wheels"
INDEX = "https://download.pytorch.org/whl/cu130/torch/"
WHEEL_NAME = "torch-2.14.1+cu130-cp312-cp312-win_amd64.whl"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href")


def official_wheel():
    with urlopen(INDEX, timeout=90) as response:
        raw = response.read()
    links = Links()
    links.feed(raw.decode("utf-8"))
    matches = [urljoin(INDEX, link) for link in links.links
               if unquote(urlsplit(link).path).split("/")[-1] == WHEEL_NAME]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one official wheel; found {matches}")
    url, fragment = matches[0].split("#", 1)
    expected = parse_qs(fragment).get("sha256", [None])[0]
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError(f"Official index lacks a SHA256: {expected}")
    WHEELS.mkdir(parents=True, exist_ok=True)
    (WHEELS / "official_index.html").write_bytes(raw)
    return url, expected


def download(workers=4, chunk_mib=32):
    started = time.monotonic()
    url, expected = official_wheel()
    request = Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=90) as response:
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes 0-0/(\d+)", content_range)
        if response.status != 206 or match is None:
            raise RuntimeError(f"Server does not honor resumable ranges: {response.status}, {content_range}")
        size = int(match.group(1))
        response.read()
    wheel = WHEELS / WHEEL_NAME
    if wheel.exists():
        if wheel.stat().st_size == size and digest(wheel) == expected:
            print(f"[WHEEL] existing complete SHA256 verified: {wheel}", flush=True)
            return wheel
        raise RuntimeError("Existing combined wheel is not valid; preserve and inspect before replacement")
    parts = WHEELS / "chunks"
    parts.mkdir(exist_ok=True)
    chunk_size = chunk_mib * 1024 * 1024
    ranges = [(i, lo, min(lo + chunk_size, size)) for i, lo in enumerate(range(0, size, chunk_size))]
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "index": INDEX,
                "url": url, "filename": WHEEL_NAME, "bytes": size, "sha256": expected,
                "workers": workers, "chunk_bytes": chunk_size, "status": "downloading"}
    save(WHEELS / "wheel_manifest.json", manifest)
    print(f"[WHEEL] {size:,} bytes, {len(ranges)} resumable chunks, {workers} workers", flush=True)

    def fetch(item):
        index, lo, hi = item
        path = parts / f"part_{index:04d}"
        for attempt in range(1, 11):
            completed = path.stat().st_size if path.exists() else 0
            if completed == hi - lo:
                return index, completed
            if completed > hi - lo:
                raise RuntimeError(f"Oversized partial range: {path}")
            begin = lo + completed
            req = Request(url, headers={"Range": f"bytes={begin}-{hi - 1}", "Accept-Encoding": "identity"})
            try:
                with urlopen(req, timeout=90) as response:
                    actual = response.headers.get("Content-Range", "")
                    wanted = f"bytes {begin}-{hi - 1}/{size}"
                    if response.status != 206 or actual != wanted:
                        raise RuntimeError(f"Wrong range {actual!r}; expected {wanted!r}")
                    with path.open("ab") as handle:
                        remaining = hi - begin
                        while remaining:
                            block = response.read(min(1024 * 1024, remaining))
                            if not block:
                                raise EOFError("Incomplete HTTP range")
                            handle.write(block)
                            remaining -= len(block)
                if path.stat().st_size == hi - lo:
                    return index, hi - lo
            except (OSError, EOFError) as exc:
                print(f"[WHEEL] range {index} attempt {attempt}: {type(exc).__name__}: {exc}", flush=True)
                if attempt == 10:
                    raise
        raise RuntimeError("Unreachable download failure")

    finished = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fetch, item) for item in ranges]):
            index, count = future.result()
            finished += 1
            print(f"[WHEEL] {finished}/{len(ranges)} complete, range {index}, elapsed={time.monotonic()-started:.1f}s", flush=True)
    temporary = WHEELS / (WHEEL_NAME + ".assembling")
    if temporary.exists():
        raise RuntimeError("A prior wheel assembly exists; inspect before overwriting")
    h = hashlib.sha256()
    with temporary.open("xb") as out:
        for index, lo, hi in ranges:
            with (parts / f"part_{index:04d}").open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    out.write(block)
                    h.update(block)
    actual = h.hexdigest()
    if actual != expected or temporary.stat().st_size != size:
        raise RuntimeError(f"Downloaded wheel SHA256 mismatch: {actual}")
    # Both checked absolute paths are confined to the requested wheel directory.
    assert temporary.resolve().parent == WHEELS.resolve() == wheel.resolve().parent
    temporary.rename(wheel)
    manifest.update(status="verified", actual_sha256=actual, seconds=time.monotonic()-started)
    save(WHEELS / "wheel_manifest.json", manifest)
    print(f"[WHEEL] VERIFIED SHA256 {actual}", flush=True)
    return wheel


def snapshot_cpu():
    import torch
    torch_file = Path(torch.__file__).resolve()
    report = {"torch": torch.__version__, "torch_file": str(torch_file),
              "torch_init_sha256": digest(torch_file), "cuda_available": torch.cuda.is_available(),
              "interpreter": sys.executable, "created_utc": datetime.now(timezone.utc).isoformat()}
    if Path(sys.prefix).resolve() != (ROOT / "venv").resolve():
        raise RuntimeError("CPU snapshot requires the project CPU environment")
    destination = WHEELS / "cpu_environment_before.json"
    if destination.exists():
        raise FileExistsError("Preserve the existing CPU environment snapshot")
    save(destination, report)
    print(json.dumps(report, indent=2), flush=True)


def install():
    manifest = json.loads((WHEELS / "wheel_manifest.json").read_text(encoding="utf-8"))
    wheel = WHEELS / WHEEL_NAME
    if manifest.get("status") != "verified" or digest(wheel) != manifest.get("sha256"):
        raise RuntimeError("A verified official wheel is required before installation")
    interpreter = ROOT / "venv_gpu/Scripts/python.exe"
    subprocess.run([str(interpreter), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
                   cwd=ROOT, check=True)


def verify(limit=16, batch_size=8):
    import numpy as np
    import torch
    from rdkit import rdBase

    expected_prefix = (ROOT / "venv_gpu").resolve()
    torch_file = Path(torch.__file__).resolve()
    if Path(sys.prefix).resolve() != expected_prefix or not torch_file.is_relative_to(expected_prefix):
        raise RuntimeError(f"Verification must use isolated CUDA torch, found {sys.prefix}, {torch_file}")
    if not torch.cuda.is_available():
        raise RuntimeError("Isolated interpreter has no CUDA device")
    run_root = WHEELS / "mist_verification"
    run_root.mkdir(exist_ok=True)
    out = run_root / f"gpu_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir()
    adapter_path = ROOT / "scripts/experiment_mist2026.py"
    spec = importlib.util.spec_from_file_location("gpu_mist_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    input_dir = ROOT / "artifacts/mist_np_gate_20261212/inference"
    checkpoint = ROOT / "assets/mist2026/mist_canopus_aug.ckpt"
    reference_dir = ROOT / "artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212"
    args = argparse.Namespace(repo=ROOT / "artifacts/external_models/mist2026/MIST-main",
                             labels=input_dir / "multi_labels.tsv", subforms=input_dir / "subforms",
                             candidate_plan=input_dir / "candidate_plan.json", checkpoint=checkpoint,
                             formula_source="candidate_pool", limit=limit, device="cuda", threads=2,
                             batch_size=batch_size, max_peaks=10)
    # FP32 avoids introducing an unmeasured mixed-precision inference mechanism.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    names, predictions, inference = adapter.predict(args, out)
    torch.cuda.synchronize()
    wall = time.monotonic() - start
    gpu_scores_audit = adapter.score_candidate_plan(args, out, names, predictions)
    with np.load(reference_dir / "predictions.npz", allow_pickle=False) as ref:
        by_name = {name: index for index, name in enumerate(ref["names"].astype(str))}
        if any(name not in by_name for name in names):
            raise RuntimeError("GPU formula names missing from full CPU reference")
        ref_predictions = ref["preds"]
        cpu_predictions = np.stack([ref_predictions[by_name[name]] for name in names])
    delta = np.abs(predictions.astype(np.float64) - cpu_predictions.astype(np.float64))
    np.testing.assert_allclose(predictions, cpu_predictions, rtol=1e-4, atol=2e-5)
    cpu_scores = json.loads((reference_dir / "scores.json").read_text())
    gpu_scores = json.loads((out / "scores.json").read_text())
    rank_rows, score_delta = [], []
    for mid, scores in gpu_scores.items():
        if set(scores) != set(cpu_scores[mid]):
            raise RuntimeError(f"Candidate identity mismatch: {mid}")
        cpu_order = sorted(scores, key=lambda key: (-cpu_scores[mid][key], key))
        gpu_order = sorted(scores, key=lambda key: (-scores[key], key))
        score_delta.extend(abs(scores[key] - cpu_scores[mid][key]) for key in scores)
        rank_rows.append({"mid": mid, "candidate_count": len(scores),
                          "full_order_equal": cpu_order == gpu_order,
                          "top1_equal": cpu_order[:1] == gpu_order[:1],
                          "top25_equal": cpu_order[:25] == gpu_order[:25]})
    props = torch.cuda.get_device_properties(0)
    driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                             "--format=csv,noheader"], check=True, capture_output=True, text=True).stdout.strip()
    cpu_init = ROOT / "venv/Lib/site-packages/torch/__init__.py"
    cpu_before = json.loads((WHEELS / "cpu_environment_before.json").read_text())
    if digest(cpu_init) != cpu_before["torch_init_sha256"]:
        raise RuntimeError("The CPU torch package changed during isolated GPU setup")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "PASS",
              "python": platform.python_version(), "interpreter": sys.executable,
              "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "torch_file": str(torch_file), "rdkit": rdBase.rdkitVersion,
              "device": props.name, "device_capability": list(torch.cuda.get_device_capability()),
              "total_vram_bytes": props.total_memory, "driver_query": driver,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "input_plan_rows": limit, "predicted_formula_pairs": len(names),
              "parameter_count": inference["parameter_count"], "checkpoint_state": "strict ema_model",
              "checkpoint_sha256": digest(checkpoint), "adapter_sha256": digest(adapter_path),
              "candidate_plan_sha256": digest(args.candidate_plan),
              "wheel_manifest": json.loads((WHEELS / "wheel_manifest.json").read_text()),
              "batch_size": batch_size, "float_precision": "FP32; TF32 disabled",
              "prediction_seconds": inference["prediction_seconds"], "load_feature_prediction_wall_seconds": wall,
              "max_absolute_prediction_delta": float(delta.max()), "mean_absolute_prediction_delta": float(delta.mean()),
              "prediction_comparison": {"rtol": 1e-4, "atol": 2e-5, "passed": True},
              "cpu_reference_inference": json.loads((reference_dir / "inference.json").read_text()),
              "cpu_reference_predictions_sha256": digest(reference_dir / "predictions.npz"),
              "cpu_reference_scores_sha256": digest(reference_dir / "scores.json"),
              "max_absolute_candidate_score_delta": max(score_delta, default=0.0),
              "rank_parity": rank_rows,
              "full_candidate_order_parity": all(row["full_order_equal"] for row in rank_rows),
              "top1_parity": all(row["top1_equal"] for row in rank_rows),
              "top25_parity": all(row["top25_equal"] for row in rank_rows),
              "cpu_environment_before": cpu_before, "cpu_torch_unchanged": True,
              "cpu_torch_init_sha256_after": digest(cpu_init),
              "output_directory": str(out), "gpu_scores_audit": gpu_scores_audit,
              "limitation": "Runtime/parity smoke test, not a model quality or Kaggle score improvement; CPU reference uses torch2.15+cpu, GPU uses torch2.14.1+cu130."}
    save(out / "inference.json", inference)
    destination = ROOT / "artifacts/validation/gpu_runtime_20261212.json"
    if destination.exists():
        raise FileExistsError("GPU runtime result already exists; preserve before another verification")
    save(destination, report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("rank_parity", "cpu_reference_inference", "wheel_manifest")}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "snapshot", "install", "verify"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=32)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.action == "download":
        download(args.workers, args.chunk_mib)
    elif args.action == "snapshot":
        snapshot_cpu()
    elif args.action == "install":
        install()
    else:
        verify(args.limit, args.batch_size)


if __name__ == "__main__":
    main()
