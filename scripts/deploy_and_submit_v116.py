"""Autonomous Deploy and Submit Script for Apex SOTA v116: Train-Spectrum Retrieval Frontier."""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
ROOT = Path(__file__).resolve().parent.parent
KERNEL_DIR = ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v116_kernel"
KERNEL_SLUG = "abhishek6545/casmi26-apex-sota-v116-train-retrieval"
SUBMISSION_MESSAGE = "Apex SOTA v116: Train-Spectrum Retrieval Frontier (1.15M train spectra cosine>=0.97 + Sovereign Shield + N-1c Network)"
RECORD_FILE = ROOT / "artifacts" / "validation" / "v116_result.json"

def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)

def push_kernel_with_retry(api: KaggleApi, kernel_dir: Path, kernel_slug: str) -> str:
    log(f"Pushing kernel from {kernel_dir} -> {kernel_slug}...")
    abs_dir = str(kernel_dir.resolve())
    for attempt in range(5):
        try:
            res = api.kernels_push(abs_dir)
            log(f"Push response: {res}")
            real_slug = kernel_slug
            if hasattr(res, "ref") and res.ref:
                real_slug = res.ref.replace("/code/", "")
            elif isinstance(res, dict) and "ref" in res:
                real_slug = res["ref"].replace("/code/", "")
            log(f"Resolved active kernel slug: {real_slug}")
            return real_slug
        except Exception as e:
            log(f"Attempt {attempt+1} push error for {kernel_slug}: {e}")
            time.sleep(6)
    raise RuntimeError(f"Failed to push {kernel_slug} after 5 attempts")

def submit_kernel_to_competition(api: KaggleApi, kernel_slug: str, message: str, version: int = 1):
    log(f"Dispatching competition submission: {kernel_slug} (version {version}) -> {COMPETITION}")
    sub_ref = None
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=kernel_slug,
                kernel_version=version,
                message=message,
            )
            log(f"competition_submit_code response: {res}")
            if hasattr(res, "ref") and res.ref:
                sub_ref = res.ref
            elif isinstance(res, dict) and "ref" in res:
                sub_ref = res["ref"]
            break
        except Exception as e:
            log(f"competition_submit_code attempt {attempt+1} notice: {e}")
            time.sleep(10)

    time.sleep(8)
    try:
        subs = api.competition_submissions(COMPETITION)
        if sub_ref:
            matched = [s for s in subs if str(s.ref) == str(sub_ref)]
            if matched:
                sub = matched[0]
                return sub.ref, str(sub.status), str(sub.date)
            return sub_ref, "SubmissionStatus.PENDING", str(datetime.datetime.now(datetime.timezone.utc))
        matched = [s for s in subs if s.description == message]
        if matched:
            sub = matched[0]
            log(f">>> Official Submission Registered: Ref {sub.ref} | Status {sub.status} | Date {sub.date} <<<")
            return sub.ref, str(sub.status), str(sub.date)
    except Exception as e:
        log(f"Subs lookup warning: {e}")
        if sub_ref:
            return sub_ref, "SubmissionStatus.PENDING", str(datetime.datetime.now(datetime.timezone.utc))
    return None, "FAILED_MATCH", None

def main():
    api = KaggleApi()
    api.authenticate()

    record = {
        "id": "v116",
        "name": "Apex SOTA v116 Train-Spectrum Retrieval Frontier",
        "slug": KERNEL_SLUG,
        "message": SUBMISSION_MESSAGE,
        "kernel_status": "STARTING",
        "submission_ref": None,
        "submission_status": None,
        "public_score": None,
        "submission_date": None,
    }
    RECORD_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_FILE, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # Step 1: Push kernel
    real_slug = push_kernel_with_retry(api, KERNEL_DIR, KERNEL_SLUG)
    record["slug"] = real_slug
    record["kernel_status"] = "RUNNING"
    with open(RECORD_FILE, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    # Step 2: Poll commit status
    log(f"Waiting for kernel {real_slug} to finish commit (fast commit ~90s)...")
    t0 = time.time()
    max_wait = 1800  # 30 min max
    while time.time() - t0 < max_wait:
        try:
            st = api.kernels_status(real_slug)
            raw = str(getattr(st, "_status", None) or getattr(st, "status", None)).upper()
            msg = getattr(st, "_failure_message", None) or getattr(st, "failure_message", None)
            log(f"Kernel {real_slug} status: {raw}")
            if "COMPLETE" in raw:
                log(f"Kernel {real_slug} SUCCEEDED!")
                record["kernel_status"] = "COMPLETE"
                break
            elif "ERROR" in raw or "FAILED" in raw:
                log(f"Kernel {real_slug} FAILED: {msg}")
                record["kernel_status"] = f"FAILED: {msg}"
                with open(RECORD_FILE, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
                return
        except Exception as e:
            log(f"Status check notice: {e}")
        time.sleep(20)

    # Step 3: Submit kernel
    log(f"Submitting {real_slug} to competition...")
    ref, sub_status, sub_date = submit_kernel_to_competition(api, real_slug, SUBMISSION_MESSAGE, version=1)
    record["submission_ref"] = ref
    record["submission_status"] = sub_status
    record["submission_date"] = sub_date
    with open(RECORD_FILE, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    if not ref:
        log("Submission could not be confirmed. Exiting.")
        return

    log(f"*** SUBMISSION CONFIRMED: Ref {ref} | Status: {sub_status} ***")

    # Step 4: Monitor scoring
    log("Now monitoring hidden test set scoring...")
    score_start = time.time()
    max_score_wait = 14400  # 4 hours
    while time.time() - score_start < max_score_wait:
        try:
            subs = api.competition_submissions(COMPETITION)
            matched = [s for s in subs if str(s.ref) == str(ref)]
            if matched:
                sub = matched[0]
                record["submission_status"] = str(sub.status)
                score = getattr(sub, "public_score", None)
                if score is not None and str(score).strip() != "":
                    record["public_score"] = float(score)
                    log(f"🎉🎉🎉 OFFICIAL PUBLIC LB SCORE: {score} 🎉🎉🎉")
                    with open(RECORD_FILE, "w", encoding="utf-8") as f:
                        json.dump(record, f, indent=2)
                    break
                else:
                    log(f"Submission {ref} is currently {sub.status}...")
        except Exception as e:
            log(f"Scoring poll error: {e}")
        time.sleep(60)

    log("Deployment process finished. Final Record:")
    log(json.dumps(record, indent=2))

if __name__ == "__main__":
    main()
