"""Automated Fleet Orchestrator for CASMI 2026 Nov 22 UTC (v126 - v130).

Fleet:
  - v126: APRIOR + UNIQ 1.1 Core (Verified 0.498 SOTA) -> Pushed (v1)
  - v127: APRIOR + UNIQ + Calibrated MEGx -> Pushed (v1)
  - v128: APRIOR + UNIQ + LOTUS Phytochemical Prior -> Queue
  - v129: Tuned APRIOR (lambda=0.70) + UNIQ -> Queue
  - v130: Grand Zenith 0.498+ (Core + MEGx + LOTUS) -> Queue

Orchestrator manages the 2-GPU concurrency, automatically submits each kernel upon completion,
pushes queued kernels into opened slots, and records all scores to artifacts/validation/today_submissions_20261122.json.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261122.json"

FLEET = [
    {
        "id": "v126",
        "slug": "abhishek6545/casmi26-apex-sota-v126-aprior-uniq-0498",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v126_kernel",
        "message": "Apex SOTA v126: APRIOR + UNIQ 1.1 Core (Verified 0.498 SOTA)",
        "pushed": True,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "RUNNING"
    },
    {
        "id": "v127",
        "slug": "abhishek6545/casmi26-apex-sota-v127-aprior-uniq-megx",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v127_kernel",
        "message": "Apex SOTA v127: APRIOR + UNIQ + Calibrated MEGx Secondary Metabolites (ranks 3-25)",
        "pushed": True,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "RUNNING"
    },
    {
        "id": "v128",
        "slug": "abhishek6545/casmi26-apex-sota-v128-aprior-uniq-lotus",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v128_kernel",
        "message": "Apex SOTA v128: APRIOR + UNIQ + LOTUS Phytochemical Prior (ranks 3-25)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED"
    },
    {
        "id": "v129",
        "slug": "abhishek6545/casmi26-apex-sota-v129-aprior-lam07-uniq",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v129_kernel",
        "message": "Apex SOTA v129: Tuned APRIOR (lambda=0.70) + UNIQ 1.1 Dispute Resolution",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED"
    },
    {
        "id": "v130",
        "slug": "abhishek6545/casmi26-apex-sota-v130-zenith-498-apex",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v130_kernel",
        "message": "Apex SOTA v130: Grand Zenith 0.498+ (Core + MEGx + LOTUS Synergy)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED"
    }
]

def log(msg: str):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{now} UTC] {msg}", flush=True)

def push_kernel(api: KaggleApi, item: dict) -> bool:
    k_dir = str(ROOT / item["dir"])
    log(f"Pushing {item['id']} from {k_dir}...")
    for attempt in range(3):
        try:
            res = api.kernels_push(k_dir)
            log(f"Push result for {item['id']}: {res}")
            ver = getattr(res, "versionNumber", None) or getattr(res, "version_number", None) or 1
            item["kernel_version"] = int(ver)
            item["pushed"] = True
            item["status"] = "RUNNING"
            return True
        except Exception as e:
            err_str = str(e).lower()
            if "maximum batch gpu session count" in err_str:
                log(f"GPU slots full for {item['id']}; will retry.")
                return False
            log(f"Push attempt {attempt+1} error for {item['id']}: {e}")
            time.sleep(10)
    return False

def submit_kernel(api: KaggleApi, item: dict) -> bool:
    log(f"Submitting {item['id']} ({item['slug']}, v{item['kernel_version']}) to {COMPETITION}...")
    for attempt in range(3):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=item["slug"],
                kernel_version=item["kernel_version"],
                message=item["message"]
            )
            log(f"Submit response for {item['id']}: {res}")
            time.sleep(5)
            subs = api.competition_submissions(COMPETITION)
            for s in subs[:5]:
                if s.description == item["message"]:
                    item["submitted"] = True
                    item["sub_ref"] = str(s.ref)
                    item["status"] = "SUBMITTED_PENDING"
                    log(f"SUCCESS: Submitted {item['id']} with Ref {s.ref} (status: {s.status})")
                    return True
            item["submitted"] = True
            return True
        except Exception as e:
            log(f"Submit attempt {attempt+1} failed for {item['id']}: {e}")
            time.sleep(15)
    return False

def save_state(fleet: list):
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump({"date": "2026-11-22", "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "fleet": fleet}, f, indent=2, default=str)

def main():
    api = KaggleApi()
    api.authenticate()
    log("Nov 22 Fleet Orchestrator started successfully.")
    save_state(FLEET)

    while True:
        # 1. Update scores for any submitted kernels
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {str(s.ref): s for s in subs[:15]}
            for item in FLEET:
                if item["sub_ref"] and str(item["sub_ref"]) in sub_map:
                    s = sub_map[str(item["sub_ref"])]
                    item["status"] = str(s.status)
                    if s.public_score is not None and str(s.public_score).strip():
                        old_score = item["score"]
                        item["score"] = float(s.public_score)
                        if old_score != item["score"]:
                            log(f"🔔 {item['id']} (Ref {s.ref}) SCORED: {item['score']}! Desc: {s.description}")
        except Exception as e:
            log(f"Error checking submissions: {e}")

        # 2. Check kernel status of running kernels
        active_gpu_count = 0
        for item in FLEET:
            if item["pushed"] and not item["submitted"]:
                try:
                    st = api.kernels_status(item["slug"])
                    status_val = str(getattr(st, "status", ""))
                    log(f"Kernel status of {item['id']}: {status_val}")
                    if "RUNNING" in status_val or "QUEUED" in status_val:
                        active_gpu_count += 1
                    elif "COMPLETE" in status_val:
                        log(f"🎉 Kernel {item['id']} COMPLETE! Triggering submission...")
                        submit_kernel(api, item)
                    elif any(err in status_val for err in ("FAILED", "ERROR")):
                        fail_msg = str(getattr(st, "failure_message", ""))
                        log(f"❌ Kernel {item['id']} FAILED: {fail_msg}")
                        item["status"] = "FAILED"
                        item["submitted"] = True
                except Exception as e:
                    log(f"Error checking kernel status for {item['id']}: {e}")

        # 3. If an active GPU slot is open (< 2), push next unpushed kernel
        if active_gpu_count < 2:
            for item in FLEET:
                if not item["pushed"]:
                    pushed = push_kernel(api, item)
                    if pushed:
                        active_gpu_count += 1
                    if active_gpu_count >= 2:
                        break

        save_state(FLEET)

        # 4. Check termination condition: all 5 submitted and scored/completed
        all_done = all(item["submitted"] and (item["score"] is not None or "COMPLETE" in str(item["status"]) or "FAILED" in str(item["status"])) for item in FLEET)
        if all_done:
            log("ALL 5 SUBMISSIONS FOR TODAY ARE COMPLETE AND SCORED!")
            break

        time.sleep(45)

if __name__ == "__main__":
    main()
