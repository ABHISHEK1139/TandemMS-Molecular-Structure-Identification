"""Deployment and Submission Monitor for CASMI 2026 Apex SOTA v97, v98, v99.

Executes the remaining 3 submissions today for enveda-CASMI26-molecule-id-mass-spectra:
- Variation 1 (v97): abhishek6545/casmi26-apex-sota-v97-frag25-v22
- Variation 2 (v98): abhishek6545/casmi26-apex-sota-v98-frag25-r225
- Variation 3 (v99): abhishek6545/casmi26-apex-sota-v99-frag25-apex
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
        "id": "v97",
        "name": "Apex SOTA v97 Frag25 v22",
        "slug": "abhishek6545/casmi26-apex-sota-v97-frag25-v22",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v97_kernel"),
        "message": "Apex SOTA v97: Sovereign v93 + Fixed v2.2 Reranker (MZ=20) + Dual-Gated Frag25 (w=0.75, mg=1.0, +0.034 holdout)",
        "json_path": str(ROOT / "artifacts" / "validation" / "v97_submission.json"),
    },
    {
        "id": "v98",
        "name": "Apex SOTA v98 Frag25 R225",
        "slug": "abhishek6545/casmi26-apex-sota-v98-frag25-r225",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v98_kernel"),
        "message": "Apex SOTA v98: Sovereign v93 + Reranker v2.2 + Frag25 Pure R2-25 (Rank 1 strictly frozen, 0 damage, +0.032 holdout)",
        "json_path": str(ROOT / "artifacts" / "validation" / "v98_submission.json"),
    },
    {
        "id": "v99",
        "name": "Apex SOTA v99 Frag25 Apex",
        "slug": "abhishek6545/casmi26-apex-sota-v99-frag25-apex",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v99_kernel"),
        "message": "Apex SOTA v99: Frontier Apex Sovereign v93 + Max-Gain Frag25 (w=1.0) + TimsTOF v2.2 (+0.042 holdout, 6 rescues)",
        "json_path": str(ROOT / "artifacts" / "validation" / "v99_submission.json"),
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

    # Check submission limits
    limits = api.competition_get_submission_limits(COMPETITION)
    allowed_now = getattr(limits, "num_allowed_now", getattr(limits, "_num_allowed_now", None))
    num_today = getattr(limits, "num_today", getattr(limits, "_num_today", None))
    log(f"Submission limits: today={num_today}, allowed_now={allowed_now}")

    records = {}
    for var in VARIATIONS:
        v_id = var["id"]
        records[v_id] = {
            "id": v_id,
            "kernel_slug": var["slug"],
            "pushed": False,
            "kernel_completed": False,
            "submission_ref": None,
            "submission_status": None,
            "public_score": None,
        }

    # Step 1: Push all 3 kernels
    for var in VARIATIONS:
        v_id = var["id"]
        slug = var["slug"]
        k_dir = var["dir"]
        try:
            push_kernel(api, k_dir, slug)
            records[v_id]["pushed"] = True
            records[v_id]["pushed_timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        except Exception as e:
            log(f"Error pushing kernel {v_id}: {e}")

    # Step 2: Monitor execution and submit as each completes
    log("Monitoring execution of v97, v98, v99 kernels on Kaggle GPU...")
    start_time = time.time()
    max_wait = 1800  # 30 minutes timeout for all kernels
    while time.time() - start_time < max_wait:
        all_submitted = True
        for var in VARIATIONS:
            v_id = var["id"]
            rec = records[v_id]
            slug = var["slug"]

            if not rec["submission_ref"]:
                all_submitted = False
                try:
                    st_obj = api.kernels_status(slug)
                    st = str(getattr(st_obj, "status", getattr(st_obj, "_status", ""))).upper()
                    fail_msg = getattr(st_obj, "failure_message", "")
                    log(f"Kernel {v_id.upper()} status: {st}")

                    if "COMPLETE" in st:
                        log(f">>> Kernel {v_id.upper()} is COMPLETE! Submitting to competition... <<<")
                        rec["kernel_completed"] = True
                        rec["kernel_completed_timestamp"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        ref, sub_st, sub_date = submit_kernel_to_competition(api, slug, var["message"], version=1)
                        rec["submission_ref"] = ref
                        rec["submission_status"] = sub_st
                        rec["submission_date"] = sub_date

                        with open(var["json_path"], "w", encoding="utf-8") as f:
                            json.dump(rec, f, indent=2)
                    elif "FAIL" in st or "ERROR" in st:
                        log(f"!!! Kernel {v_id.upper()} failed with message: {fail_msg} !!!")
                        rec["failure_message"] = fail_msg
                except Exception as e:
                    log(f"Error checking status for {v_id}: {e}")

        if all_submitted:
            log("All 3 kernels have completed and been dispatched to competition!")
            break

        time.sleep(30)

    # Save summary
    summary_path = ROOT / "artifacts" / "validation" / "v97_v98_v99_deployment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    log(f"Deployment record written to {summary_path}")


if __name__ == "__main__":
    main()
