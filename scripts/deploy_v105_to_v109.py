"""Autonomous Deployment Orchestrator for CASMI 2026 Apex SOTA: v105 to v109.

Orchestrates today's full 5-submission quota (v105 through v109) leveraging the
verified 0.492 SOTA In-Test Molecular Network Reranker + Dual ExtLib breakthrough:
  - Manages GPU batch concurrency (at most 2 active).
  - Automatically submits submission.csv to enveda-CASMI26-molecule-id-mass-spectra
    the moment each kernel finishes.
  - Monitors and logs all 5 submissions until scored.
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
        "id": "v105",
        "name": "Apex SOTA v105 Frontier Network 0.492 Base",
        "slug": "abhishek6545/casmi26-apex-sota-v105-frontier-network-0492",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v105_kernel"),
        "message": "Apex SOTA v105: Frontier Network Base 0.492 (N-1c LAM=0.35, TAU=0.60, Dual ExtLib TAU=0.80, K=4)",
    },
    {
        "id": "v106",
        "name": "Apex SOTA v106 Network Sovereign Match Shield",
        "slug": "abhishek6545/casmi26-apex-sota-v106-network-sovereign-shield",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v106_kernel"),
        "message": "Apex SOTA v106: Network Sovereign Match Shield (LAM=0.35, R1 Frozen on lib_max>=0.85, R2-25 Reranked)",
    },
    {
        "id": "v107",
        "name": "Apex SOTA v107 Network + Rehearsal Learned Re-Ranker",
        "slug": "abhishek6545/casmi26-apex-sota-v107-network-learned-reranker",
        "dir": str(ROOT / "kernels/06_low_and_experimental_below_0.290/kaggle_v107_kernel"),
        "message": "Apex SOTA v107: Network + Rehearsal Logistic Reranker (24 cross-engine features for lib_max<0.90)",
    },
    {
        "id": "v108",
        "name": "Apex SOTA v108 Network Calibrated LAM 0.32",
        "slug": "abhishek6545/casmi26-apex-sota-v108-network-lam032-calibrated",
        "dir": str(ROOT / "kernels/04_strong_private_0.355_to_0.359/kaggle_v108_kernel"),
        "message": "Apex SOTA v108: Network Calibrated (LAM=0.32, TAU=0.60, RDKit 2026.03.3 Tautomer Dedup on R2-25)",
    },
    {
        "id": "v109",
        "name": "Apex SOTA v109 Network + Pure-PyTorch Cross-Modal Reranker v2.2",
        "slug": "abhishek6545/casmi26-apex-sota-v109-network-reranker-v22",
        "dir": str(ROOT / "kernels/07_pending_and_unsubmitted/kaggle_v109_kernel"),
        "message": "Apex SOTA v109: Network + Pure-PyTorch Reranker v2.2 (Ranks 2-25 lam=0.20, R1 100% Frozen Immutable)",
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

    queue = list(VARIATIONS)
    running: dict[str, dict] = {}
    submitted: dict[str, dict] = {}
    records: dict[str, dict] = {
        var["id"]: {
            "id": var["id"],
            "name": var["name"],
            "slug": var["slug"],
            "message": var["message"],
            "kernel_status": "QUEUED",
            "submission_ref": None,
            "submission_status": None,
            "public_score": None,
        }
        for var in VARIATIONS
    }

    # v105 was already pushed!
    running["v105"] = queue.pop(0)
    records["v105"]["kernel_status"] = "RUNNING"

    start_time = time.time()
    max_wait_seconds = 7200  # 2 hours total budget

    while (queue or running) and (time.time() - start_time < max_wait_seconds):
        # 1. Fill open GPU slots up to 2
        while len(running) < 2 and len(queue) > 0:
            var = queue.pop(0)
            v_id = var["id"]
            slug = var["slug"]
            k_dir = var["dir"]
            try:
                push_kernel(api, k_dir, slug)
                records[v_id]["kernel_status"] = "RUNNING"
                running[v_id] = var
                log(f"Slot filled: {v_id} ({slug}) is RUNNING. Active GPU slots: {len(running)}/2")
                time.sleep(5)
            except Exception as e:
                log(f"Failed to push {v_id}: {e}")
                records[v_id]["kernel_status"] = f"PUSH_ERROR: {e}"

        # 2. Poll running kernels
        completed_ids = []
        for v_id, var in list(running.items()):
            slug = var["slug"]
            try:
                st = api.kernels_status(slug)
                raw_st = str(getattr(st, "_status", None) or getattr(st, "status", None)).upper()
                msg = getattr(st, "_failure_message", None) or getattr(st, "failure_message", None)

                if "COMPLETE" in raw_st:
                    log(f"Kernel {v_id} ({slug}) SUCCEEDED! Status: {raw_st}")
                    records[v_id]["kernel_status"] = "COMPLETE"

                    # Submit immediately
                    ref, sub_status, sub_date = submit_kernel_to_competition(
                        api=api,
                        kernel_slug=slug,
                        message=var["message"],
                        version=1,
                    )
                    records[v_id]["submission_ref"] = ref
                    records[v_id]["submission_status"] = sub_status
                    records[v_id]["submission_date"] = sub_date

                    submitted[v_id] = records[v_id]
                    completed_ids.append(v_id)

                elif "ERROR" in raw_st or "FAILED" in raw_st:
                    log(f"Kernel {v_id} ({slug}) FAILED: {msg}")
                    records[v_id]["kernel_status"] = f"FAILED: {msg}"
                    completed_ids.append(v_id)
                else:
                    log(f"Kernel {v_id} is {raw_st}")

            except Exception as exc:
                log(f"Error checking {v_id}: {exc}")

        for v_id in completed_ids:
            running.pop(v_id, None)
            log(f"Slot released by {v_id}. Remaining in queue: {len(queue)}, Running: {len(running)}")

        # Save state
        with open(ROOT / "artifacts" / "validation" / "v105_to_v109_results.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if queue or running:
            time.sleep(30)

    log("=" * 70)
    log("All 5 kernels dispatched. Now monitoring public LB scoring...")
    log("=" * 70)

    score_start = time.time()
    while time.time() - score_start < 5400:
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
                    score = getattr(sub, "public_score", None)
                    if score is not None and str(score).strip() != "":
                        rec["public_score"] = score
                        log(f"*** SCORED: {v_id} ({rec['slug']}) Ref {ref} -> SCORE = {score} ***")
                    else:
                        all_scored = False
        except Exception as e:
            log(f"Score check error: {e}")
            all_scored = False

        with open(ROOT / "artifacts" / "validation" / "v105_to_v109_results.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        if all_scored and len([r for r in records.values() if r.get("submission_ref")]) == 5:
            log("ALL 5 SUBMISSIONS HAVE SCORED ON LEADERBOARD!")
            break

        time.sleep(60)

    log("=" * 70)
    log("DEPLOYMENT COMPLETE. SUMMARY:")
    for v_id, rec in records.items():
        log(f"  [{v_id}] {rec['slug']} | Ref: {rec.get('submission_ref')} | Score: {rec.get('public_score')}")
    log("=" * 70)


if __name__ == "__main__":
    main()
