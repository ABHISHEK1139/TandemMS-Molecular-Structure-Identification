"""Automated Fleet Orchestrator for CASMI 2026 Today's Remaining Submissions (v124, v125).

Current Fleet State (2026-11-20 UTC):
  - v118b (Ref 58590016): PENDING (evaluating on hidden test set)
  - v122  (Ref 58590927): PENDING (evaluating on hidden test set)
  - v123  (Ref 58590952): PENDING (evaluating on hidden test set)
  - v124: Ready to push as soon as GPU slot opens -> Submit
  - v125: Ready to push as soon as GPU slot opens -> Submit

Orchestrator:
  1. Monitors scoring status for v118b, v122, v123.
  2. Loops pushing v124 and v125 into freed GPU slots.
  3. Once pushed, polls kernel completion and automatically submits v124 and v125.
  4. Records all progress and scores to artifacts/validation/today_submissions_20261120.json.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import subprocess
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261120.json"

FLEET = [
    {
        "id": "v118b",
        "slug": "abhishek6545/casmi26-apex-sota-v118-rr3-isomer-transformer",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v118_kernel",
        "message": "Apex SOTA v118b: RR3 Graph-Transformer Isomer Reranker (fixed bundle fallback)",
        "pushed": True,
        "submitted": True,
        "sub_ref": "58590016",
        "score": None,
        "status": "PENDING"
    },
    {
        "id": "v122",
        "slug": "abhishek6545/casmi26-apex-sota-v122-20-train-anchors",
        "dir": "kernels/03_frontier_private_0.360_to_0.364/kaggle_v122_kernel",
        "message": "Apex SOTA v122: 20 Train Anchors Spectral Network (L1-1.1.0 Arm D, K=20)",
        "pushed": True,
        "submitted": True,
        "sub_ref": "58590927",
        "score": None,
        "status": "PENDING"
    },
    {
        "id": "v123",
        "slug": "abhishek6545/casmi26-apex-sota-v123-fr-3-25-learned-fragment",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v123_kernel",
        "message": "Apex SOTA v123: FR 3-25 Learned Fragment Re-Ranker (ranks 1-2 locked, W=3.0)",
        "pushed": True,
        "submitted": True,
        "sub_ref": "58590952",
        "score": None,
        "status": "PENDING"
    },
    {
        "id": "v124",
        "slug": "abhishek6545/casmi26-apex-sota-v124-uniq-dispute-resolution",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v124_kernel",
        "message": "Apex SOTA v124: UNIQ Test-Set Dispute Resolution Overlay (MS/MS cosine lead)",
        "pushed": True,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "RUNNING"
    },
    {
        "id": "v125",
        "slug": "abhishek6545/casmi26-apex-sota-v125-grand-sota-zenith",
        "dir": "kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel",
        "message": "Apex SOTA v125: Grand SOTA Zenith (20 Anchors + FR 3-25 + UNIQ + Calibrated MEGx)",
        "pushed": True,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "RUNNING"
    }
]

def log(msg: str):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{now} UTC] {msg}", flush=True)

def push_kernel(item: dict) -> bool:
    k_dir = ROOT / item["dir"]
    log(f"Attempting push for {item['id']} ({item['slug']}) from {k_dir}...")
    try:
        res = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(k_dir)],
            capture_output=True,
            text=True,
            check=False
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        log(f"Push result for {item['id']}: {out}")
        if "successfully pushed" in out.lower():
            item["pushed"] = True
            item["status"] = "RUNNING"
            return True
        elif "maximum batch gpu session count" in out.lower():
            log(f"GPU slots full for {item['id']}; will retry.")
            return False
        return False
    except Exception as e:
        log(f"Push exception for {item['id']}: {e}")
        return False

def submit_kernel(api: KaggleApi, item: dict) -> bool:
    log(f"Submitting {item['id']} ({item['slug']}) to {COMPETITION}...")
    try:
        res = api.competition_submit_code(
            file_name="submission.csv",
            competition=COMPETITION,
            kernel=item["slug"],
            kernel_version=None,
            message=item["message"]
        )
        log(f"Submit response: {res}")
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
        log(f"Submission failed for {item['id']}: {e}")
        return False

def save_state(fleet: list):
    RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump({"date": "2026-11-20", "fleet": fleet}, f, indent=2, default=str)

def main():
    api = KaggleApi()
    api.authenticate()
    log("Fleet Orchestrator started successfully.")
    save_state(FLEET)

    while True:
        # 1. Update scores and statuses for all submitted items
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

        # 2. Check kernel status of pushed but unsubmitted items
        for item in FLEET:
            if item["pushed"] and not item["submitted"]:
                try:
                    st = api.kernels_status(item["slug"])
                    status_val = str(getattr(st, "status", ""))
                    log(f"Kernel status of {item['id']}: {status_val}")
                    if "COMPLETE" in status_val:
                        log(f"🎉 Kernel {item['id']} COMPLETE! Submitting to competition...")
                        submit_kernel(api, item)
                    elif any(err in status_val for err in ("FAILED", "ERROR")):
                        fail_msg = str(getattr(st, "failure_message", ""))
                        log(f"❌ Kernel {item['id']} FAILED: {fail_msg}")
                        item["status"] = "FAILED"
                        item["submitted"] = True
                except Exception as e:
                    log(f"Error polling kernel status for {item['id']}: {e}")

        # 3. Push waiting kernels if unpushed
        for item in FLEET:
            if not item["pushed"]:
                pushed = push_kernel(item)
                if pushed:
                    time.sleep(10)

        save_state(FLEET)

        # 4. Check if all 5 are submitted and have scored
        all_scored = all(item["submitted"] and (item["score"] is not None or "FAILED" in str(item["status"])) for item in FLEET)
        if all_scored:
            log("ALL 5 SUBMISSIONS FOR TODAY ARE COMPLETE AND SCORED!")
            break

        time.sleep(45)

if __name__ == "__main__":
    main()
