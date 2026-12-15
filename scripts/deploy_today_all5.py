"""Autonomous 5-Submission Deployment Orchestrator for CASMI 2026.

Orchestrates all 5 submissions for today (v100, v101, v102, v103, v104) under
Kaggle's strict 2-concurrent-GPU-batch-session limit:
  - Manages a FIFO queue of 5 variations.
  - Keeps at most 2 active GPU kernels running simultaneously.
  - Automatically submits submission.csv to competition enveda-CASMI26-molecule-id-mass-spectra
    the moment each kernel finishes (KernelWorkerStatus.COMPLETE).
  - Immediately pushes the next queued kernel to occupy the freed GPU slot.
  - Monitors all 5 submissions until scored on the public leaderboard.
"""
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

VARIATIONS = [
    {
        "id": "v100",
        "name": "Apex SOTA v100 Grand ExtLib Conservative",
        "slug": "abhishek6545/casmi26-apex-sota-v100-grand-extlib-conservative",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v100_kernel"),
        "message": (
            "Apex SOTA v100: Grand ExtLib Conservative (863k spectra, TAU=0.85, K=4, LIB_TAU=0.90, "
            "RDKit 2026.03.3 Tautomer Dedup)"
        ),
        "json_path": str(ROOT / "artifacts" / "validation" / "v100_submission.json"),
    },
    {
        "id": "v101",
        "name": "Apex SOTA v101 Frontier ExtLib SOTA",
        "slug": "abhishek6545/casmi26-apex-sota-v101-frontier-extlib-sota",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v101_kernel"),
        "message": (
            "Apex SOTA v101: Frontier ExtLib SOTA (863k spectra, TAU=0.80, K=4, LIB_TAU=0.90, "
            "Reproduction of 0.487 Breakthrough)"
        ),
        "json_path": str(ROOT / "artifacts" / "validation" / "v101_submission.json"),
    },
    {
        "id": "v102",
        "name": "Apex SOTA v102 Deep Peak ExtLib",
        "slug": "abhishek6545/casmi26-apex-sota-v102-deep-peak-extlib",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v102_kernel"),
        "message": (
            "Apex SOTA v102: Deep Peak ExtLib (863k spectra, TAU=0.78, K=6, LIB_TAU=0.85, "
            "High-Information Noise Shield)"
        ),
        "json_path": str(ROOT / "artifacts" / "validation" / "v102_submission.json"),
    },
    {
        "id": "v103",
        "name": "Apex SOTA v103 ExtLib Reranker v22",
        "slug": "abhishek6545/casmi26-apex-sota-v103-extlib-reranker-v22",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v103_kernel"),
        "message": (
            "Apex SOTA v103: Grand ExtLib + Pure-PyTorch Reranker v2.2 (Ranks 2-25 lam=0.25, "
            "Rank 1 100% Frozen Immutable)"
        ),
        "json_path": str(ROOT / "artifacts" / "validation" / "v103_submission.json"),
    },
    {
        "id": "v104",
        "name": "Apex SOTA v104 ExtLib timsTOF Centered",
        "slug": "abhishek6545/casmi26-apex-sota-v104-extlib-timstof-centered",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v104_kernel"),
        "message": (
            "Apex SOTA v104: Grand ExtLib Balanced (TAU=0.825, K=4, -1.4 ppm timsTOF Precursor Centering, "
            "Tautomer Dedup)"
        ),
        "json_path": str(ROOT / "artifacts" / "validation" / "v104_submission.json"),
    },
]


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def push_kernel(api: KaggleApi, kernel_dir: str, kernel_slug: str):
    log(f"Pushing kernel from {kernel_dir} -> {kernel_slug}...")
    abs_dir = os.path.abspath(kernel_dir)
    res = api.kernels_push(abs_dir)
    log(f"Push response: {res}")
    return res


def submit_kernel_to_competition(api: KaggleApi, kernel_slug: str, message: str, version: int = 1):
    log(f"Dispatching competition submission: {kernel_slug} (version {version}) -> {COMPETITION}")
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
            break
        except Exception as e:
            log(f"competition_submit_code attempt {attempt+1} notice: {e}")
            time.sleep(10)

    time.sleep(8)
    subs = api.competition_submissions(COMPETITION)
    matched = [s for s in subs if s.description == message]
    if matched:
        sub = matched[0]
        ref = sub.ref
        status = str(sub.status)
        date = str(sub.date)
        log(f">>> Official Submission Registered: Ref {ref} | Status {status} | Date {date} <<<")
        return ref, status, date
    return None, "FAILED_MATCH", None


def main():
    api = KaggleApi()
    api.authenticate()
    os.makedirs(ROOT / "artifacts" / "validation", exist_ok=True)

    limits = api.competition_get_submission_limits(COMPETITION)
    allowed_now = getattr(limits, "num_allowed_now", getattr(limits, "_num_allowed_now", None))
    num_today = getattr(limits, "num_today", getattr(limits, "_num_today", None))
    log(f"Kaggle Quota: num_today={num_today}, num_allowed_now={allowed_now}")
    if allowed_now is not None and allowed_now < 5:
        log(f"WARNING: num_allowed_now is {allowed_now} (expected 5). Proceeding with maximum available.")

    queue = list(VARIATIONS)
    running: dict[str, dict] = {}
    submitted: dict[str, dict] = {}
    records: dict[str, dict] = {
        var["id"]: {
            "id": var["id"],
            "name": var["name"],
            "slug": var["slug"],
            "dir": var["dir"],
            "message": var["message"],
            "pushed": False,
            "push_time": None,
            "kernel_status": "QUEUED",
            "kernel_completed": False,
            "submission_ref": None,
            "submission_status": None,
            "submission_date": None,
            "public_score": None,
        }
        for var in VARIATIONS
    }

    start_time = time.time()
    max_wait_seconds = 7200  # 2 hours total budget for all 5

    while (queue or running) and (time.time() - start_time < max_wait_seconds):
        # 1. Fill open GPU slots up to concurrency limit of 2
        while len(running) < 2 and len(queue) > 0:
            var = queue.pop(0)
            v_id = var["id"]
            slug = var["slug"]
            k_dir = var["dir"]
            try:
                push_kernel(api, k_dir, slug)
                records[v_id]["pushed"] = True
                records[v_id]["push_time"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                records[v_id]["kernel_status"] = "RUNNING"
                running[v_id] = var
                log(f"Slot filled: {v_id} ({slug}) is now RUNNING. Active GPU slots: {len(running)}/2")
                time.sleep(5)  # brief pause between pushes
            except Exception as e:
                log(f"Failed to push {v_id}: {e}")
                records[v_id]["kernel_status"] = f"PUSH_ERROR: {e}"

        # 2. Poll running kernels
        completed_ids = []
        for v_id, var in running.items():
            slug = var["slug"]
            try:
                st = api.kernels_status(slug)
                raw_st = getattr(st, "_status", None) or getattr(st, "status", None)
                st_str = str(raw_st).upper()
                msg = getattr(st, "_failure_message", None) or getattr(st, "failure_message", None)

                if "COMPLETE" in st_str:
                    log(f"Kernel {v_id} ({slug}) execution SUCCEEDED! Status: {st_str}")
                    records[v_id]["kernel_status"] = "COMPLETE"
                    records[v_id]["kernel_completed"] = True

                    # Dispatch competition submission immediately
                    ref, sub_status, sub_date = submit_kernel_to_competition(
                        api=api,
                        kernel_slug=slug,
                        message=var["message"],
                        version=1,
                    )
                    records[v_id]["submission_ref"] = ref
                    records[v_id]["submission_status"] = sub_status
                    records[v_id]["submission_date"] = sub_date

                    # Save intermediate individual validation report
                    with open(var["json_path"], "w", encoding="utf-8") as f:
                        json.dump(records[v_id], f, indent=2)

                    submitted[v_id] = records[v_id]
                    completed_ids.append(v_id)

                elif "ERROR" in st_str or "FAILED" in st_str:
                    log(f"Kernel {v_id} ({slug}) FAILED with message: {msg}")
                    records[v_id]["kernel_status"] = f"FAILED: {msg}"
                    completed_ids.append(v_id)

                else:
                    log(f"Kernel {v_id} ({slug}) is {st_str} (Elapsed: {round((time.time() - start_time) / 60, 1)} min)")

            except Exception as exc:
                log(f"Error checking status of {v_id}: {exc}")

        # 3. Free up slots for completed kernels
        for v_id in completed_ids:
            running.pop(v_id, None)
            log(f"Slot released by {v_id}. Remaining in queue: {len(queue)}, Running: {len(running)}")

        # Save cumulative state
        with open(ROOT / "artifacts" / "validation" / "daily_5_submissions_results.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if queue or running:
            time.sleep(45)

    log("=" * 70)
    log("All 5 kernel batches dispatched/completed. Now monitoring public LB scoring...")
    log("=" * 70)

    # 4. Monitor public leaderboard scoring until all scored
    score_start = time.time()
    while time.time() - score_start < 5400:  # 90 minutes max for scoring
        all_scored = True
        try:
            subs = api.competition_submissions(COMPETITION)
            for v_id, rec in records.items():
                ref = rec.get("submission_ref")
                if not ref:
                    continue
                matched = [s for s in subs if str(s.ref) == str(ref)]
                if matched:
                    sub = matched[0]
                    rec["submission_status"] = str(sub.status)
                    rec["public_score"] = getattr(sub, "public_score", None)
                    if rec["public_score"] is not None:
                        log(f"*** SCORED: {v_id} ({rec['slug']}) Ref {ref} -> SCORE = {rec['public_score']} ***")
                    else:
                        all_scored = False
        except Exception as e:
            log(f"Error checking competition submissions: {e}")
            all_scored = False

        with open(ROOT / "artifacts" / "validation" / "daily_5_submissions_results.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if all_scored and len([r for r in records.values() if r.get("submission_ref")]) == 5:
            log("ALL 5 SUBMISSIONS SCORED ON LEADERBOARD!")
            break

        time.sleep(60)

    log("=" * 70)
    log("DEPLOYMENT AND SCORING RUN COMPLETE. FINAL SUMMARY:")
    for v_id, rec in records.items():
        log(f"  [{v_id}] {rec['slug']} | Ref: {rec.get('submission_ref')} | Score: {rec.get('public_score')} | Status: {rec.get('submission_status')}")
    log("=" * 70)


if __name__ == "__main__":
    main()
