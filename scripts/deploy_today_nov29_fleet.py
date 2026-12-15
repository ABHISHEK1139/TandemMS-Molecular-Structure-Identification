"""Automated Fleet Orchestrator for CASMI 2026 Research SOTA Fleet (v141 - v145).

Crash-safe & idempotent: checks existing Kaggle kernel status & submissions on startup,
verifies `res.error` and `res.kernelId` before marking pushed, updates slugs if resolved,
rotates queued kernels into Kaggle's 2-GPU batch slots, and logs to
artifacts/validation/today_submissions_20261129.json.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
RECORD_PATH = ROOT / "artifacts" / "validation" / "today_submissions_20261129.json"

FLEET = [
    {
        "id": "v141",
        "slug": "abhishek6545/casmi26-sota-v141-dreams-d2-x1full-vt",
        "dir": "kernels/04_strong_private_0.355_to_0.359/kaggle_v141_kernel",
        "message": "Research SOTA v141: DreamsFP D2 + x1full + FPNet A/B Core (Main, PubChem, 47.7M VT)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v142",
        "slug": "abhishek6545/casmi26-sota-v142-spec2mol-np-full",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v142_kernel",
        "message": "Research SOTA v142: Scaffold-Disjoint Spec2Mol-NP (FP+Contrastive) + DreamsFP D2 + x1full",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v143",
        "slug": "abhishek6545/casmi26-sota-v143-spec2mol-tail-rescue",
        "dir": "kernels/07_pending_and_unsubmitted/kaggle_v143_kernel",
        "message": "Research SOTA v143: Spec2Mol-NP + Scale-Matched Tail Rescue (w_top=0.35, rescue=3)",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v144",
        "slug": "abhishek6545/casmi26-sota-v144-polarity-vt-aprior",
        "dir": "kernels/07_pending_and_unsubmitted/kaggle_v144_kernel",
        "message": "Research SOTA v144: Polarity-Conditioned Spec2Mol-NP + Tuned VT + APRIOR(0.70) + E270",
        "pushed": False,
        "kernel_version": 1,
        "submitted": False,
        "sub_ref": None,
        "score": None,
        "status": "QUEUED",
    },
    {
        "id": "v145",
        "slug": "abhishek6545/casmi26-sota-v145-gold-spec2mol-apex",
        "dir": "kernels/05_baseline_private_0.290_to_0.354/kaggle_v145_kernel",
        "message": "Research SOTA v145: Ozertuu Gold + Spec2Mol-NP + DreamsFP D2 + x1full + E180X 1.1.0",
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
            err = getattr(res, "error", None)
            kid = int(getattr(res, "kernelId", 0) or 0)
            if err or kid <= 0:
                err_str = str(err or "missing kernelId").lower()
                if "maximum batch gpu session count" in err_str:
                    log(f"GPU slots full for {item['id']}; keeping QUEUED.")
                    return False
                log(f"Push rejected for {item['id']}: {err}")
                time.sleep(10)
                continue
            ref = str(getattr(res, "ref", "") or "")
            if ref.startswith("/code/"):
                item["slug"] = ref[len("/code/"):]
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
                "date": "2026-11-29",
                "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "fleet": fleet,
            },
            f,
            indent=2,
            default=str,
        )


def adopt_existing_state(api: KaggleApi):
    """Sync with already-running kernels or submissions on Kaggle so restarts are idempotent."""
    try:
        subs = api.competition_submissions(COMPETITION)
        by_desc = {s.description: s for s in subs[:20]}
    except Exception:
        by_desc = {}

    for item in FLEET:
        if item["message"] in by_desc:
            s = by_desc[item["message"]]
            item["pushed"] = True
            item["submitted"] = True
            item["sub_ref"] = str(s.ref)
            item["status"] = str(s.status)
            if s.public_score is not None and str(s.public_score).strip():
                item["score"] = float(s.public_score)
            log(f"Adopted existing submission for {item['id']}: Ref {s.ref} ({s.status})")
            continue
        try:
            st = api.kernels_status(item["slug"])
            sval = str(getattr(st, "status", ""))
            if any(k in sval for k in ("RUNNING", "QUEUED", "COMPLETE")):
                item["pushed"] = True
                item["status"] = sval
                log(f"Adopted existing kernel for {item['id']}: {item['slug']} ({sval})")
        except Exception:
            pass


def main():
    api = KaggleApi()
    api.authenticate()
    log("Nov 29 Research SOTA Fleet Orchestrator (v141 - v145) started.")
    adopt_existing_state(api)
    save_state(FLEET)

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
            log("ALL 5 SUBMISSIONS FOR NOV 29 ARE COMPLETE AND SCORED!")
            break

        time.sleep(45)


if __name__ == "__main__":
    main()
