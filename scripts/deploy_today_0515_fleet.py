"""Automated Fleet Orchestrator for CASMI 2026 Nov 26 UTC (v136 - v140).

Fleet:
  - v136: Verified 0.509 Public SOTA Anchor (ishankarnick 47.7M Virtual NPs + E180X 1.1.0)
  - v137: 0.509 Core + Tuned APRIOR (lam=0.70) + E270 timsTOF s_max (tau=0.45) + E180X 1.1.0
  - v138: kozykappa 0.509+ NPF Biosynthetic Family Prior + VT_RULE c1=1.25 + E180X 1.1.0
  - v139: Adduct-Gated Virtual Rank-1 (AXV) + NPF Family Prior + Tuned APRIOR (lam=0.65) + E180X 1.1.0
  - v140: ozertuu Gold Sovereign 0.515+ Apex (Dual-Neural v1+v80 + Dual-Mode Mass Sync + Tier-2 ExtLib + LOTUS + NPX 0.38 + E270 s_max + E180X 1.1.0 + 47.7M VT)

Manages Kaggle's 2-GPU batch concurrency, automatically submits each kernel upon commit completion,
pushes queued kernels into freed slots, and logs live state to artifacts/validation/today_submissions_20261126.json.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261126.json"

FLEET = [
    {
        "id": "v136",
        "slug": "abhishek6545/casmi26-apex-sota-v136-vt509-e180x11",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v136_kernel",
        "message": "Apex SOTA v136: Verified 0.509 Core (47.7M Virtual NPs + NPX + E180X 1.1.0)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v137",
        "slug": "abhishek6545/casmi26-apex-sota-v137-vt509-aprior-smax",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v137_kernel",
        "message": "Apex SOTA v137: 0.509 VT + Tuned APRIOR (lam=0.70) + E270 s_max (tau=0.45) + E180X 1.1.0",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v138",
        "slug": "abhishek6545/casmi26-apex-sota-v138-vt509-npf-c125",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v138_kernel",
        "message": "Apex SOTA v138: 0.509 VT + NPF Biosynthetic Family Prior + c1=1.25 + E180X 1.1.0",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v139",
        "slug": "abhishek6545/casmi26-apex-sota-v139-vt509-axv-npf",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v139_kernel",
        "message": "Apex SOTA v139: Adduct-Gated Virtual Rank-1 (AXV) + NPF + APRIOR (0.65) + E180X 1.1.0",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v140",
        "slug": "abhishek6545/casmi26-apex-sota-v140-ozertuu-gold-apex",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v140_kernel",
        "message": "Apex SOTA v140: Sovereign Gold 0.515+ (Dual-Neural v1+v80 + MassSync + Tier2 + LOTUS + NPX 0.38 + E270 + E180X 1.1 + VT)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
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
                message=item["message"],
            )
            log(f"Submit response for {item['id']}: {res}")
            time.sleep(5)
            subs = api.competition_submissions(COMPETITION)
            for s in subs[:10]:
                if s.description == item["message"]:
                    item["submitted"] = True
                    item["sub_ref"] = str(s.ref)
                    item["status"] = "SUBMITTED_PENDING"
                    log(f"SUCCESS: Submitted {item['id']} with Ref {s.ref} (status: {s.status})")
                    return True
            item["submitted"] = True
            item["status"] = "SUBMITTED_PENDING"
            return True
        except Exception as e:
            log(f"Submit attempt {attempt+1} failed for {item['id']}: {e}")
            time.sleep(15)
    return False


def save_state(fleet: list):
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "date": "2026-11-26",
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "fleet": fleet,
            },
            f,
            indent=2,
            default=str,
        )


def main():
    api = KaggleApi()
    api.authenticate()
    log("Nov 26 Fleet Orchestrator (0.509 - 0.515+ SOTA) started.")
    save_state(FLEET)

    active_gpu_count = 0
    for item in FLEET[:2]:
        if push_kernel(api, item):
            active_gpu_count += 1
            save_state(FLEET)
        time.sleep(5)

    while True:
        try:
            subs = api.competition_submissions(COMPETITION)
            sub_map = {str(s.ref): s for s in subs[:20]}
            for item in FLEET:
                if item["sub_ref"] and str(item["sub_ref"]) in sub_map:
                    s = sub_map[str(item["sub_ref"])]
                    item["status"] = str(s.status)
                    if s.public_score is not None and str(s.public_score).strip():
                        old_score = item["score"]
                        item["score"] = float(s.public_score)
                        if old_score != item["score"]:
                            log(f"SCORED: {item['id']} (Ref {s.ref}) -> {item['score']}! ({s.description})")
        except Exception as e:
            log(f"Error checking submissions: {e}")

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
                        log(f"Kernel {item['id']} COMPLETE! Triggering submission...")
                        submit_kernel(api, item)
                    elif any(err in status_val for err in ("FAILED", "ERROR", "CANCEL")):
                        fail_msg = str(getattr(st, "failure_message", ""))
                        log(f"Kernel {item['id']} FAILED: {fail_msg}")
                        item["status"] = "FAILED"
                        item["failure_message"] = fail_msg
                        item["submitted"] = True
                except Exception as e:
                    log(f"Error checking kernel status for {item['id']}: {e}")

        if active_gpu_count < 2:
            for item in FLEET:
                if not item["pushed"]:
                    if push_kernel(api, item):
                        active_gpu_count += 1
                    if active_gpu_count >= 2:
                        break

        save_state(FLEET)

        all_done = all(
            item["submitted"]
            and (
                item["score"] is not None
                or "COMPLETE" in str(item["status"])
                or "FAILED" in str(item["status"])
            )
            for item in FLEET
        )
        if all_done:
            log("ALL 5 SUBMISSIONS FOR NOV 26 ARE COMPLETE AND SCORED!")
            break

        time.sleep(45)


if __name__ == "__main__":
    main()
