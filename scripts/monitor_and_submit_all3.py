"""Autonomous 3-Submission Pipeline Monitor & Dispatcher for CASMI 2026.

Coordinates and dispatches the remaining 3 submissions today:
- Variation 1 (v97): abhishek6545/casmi26-apex-sota-v97-frag25-v22 (RUNNING)
- Variation 2 (v98): abhishek6545/casmi26-apex-sota-v98-frag25-r225 (RUNNING)
- Variation 3 (v99): abhishek6545/casmi26-apex-sota-v99-frag25-apex (Pushes as soon as slot frees)

Submits each kernel upon completion, monitors scoring, and saves empirical validation records.
"""
from __future__ import annotations

import datetime
import json
import os
import subprocess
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

KERNELS = {
    "v97": {
        "slug": "abhishek6545/casmi26-apex-sota-v97-frag25-v22",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v97_kernel"),
        "message": "Apex SOTA v97: Sovereign v93 + Fixed v2.2 Reranker (MZ=20) + Dual-Gated Frag25 (w=0.75, mg=1.0, +0.034 holdout)",
        "pushed": True,
        "completed": False,
        "submitted": False,
        "ref": None,
        "score": None,
    },
    "v98": {
        "slug": "abhishek6545/casmi26-apex-sota-v98-frag25-r225",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v98_kernel"),
        "message": "Apex SOTA v98: Sovereign v93 + Reranker v2.2 + Frag25 Pure R2-25 (Rank 1 strictly frozen, 0 damage, +0.032 holdout)",
        "pushed": True,
        "completed": False,
        "submitted": False,
        "ref": None,
        "score": None,
    },
    "v99": {
        "slug": "abhishek6545/casmi26-apex-sota-v99-frag25-apex",
        "dir": str(ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v99_kernel"),
        "message": "Apex SOTA v99: Frontier Apex Sovereign v93 + Max-Gain Frag25 (w=1.0) + TimsTOF v2.2 (+0.042 holdout, 6 rescues)",
        "pushed": False,
        "completed": False,
        "submitted": False,
        "ref": None,
        "score": None,
    },
}


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def push_via_cli(kernel_dir: str) -> bool:
    log(f"Pushing {kernel_dir} via kaggle CLI...")
    for attempt in range(5):
        res = subprocess.run(["kaggle", "kernels", "push", "-p", kernel_dir], capture_output=True, text=True)
        log(f"Attempt {attempt+1} CLI output: {res.stdout.strip()} | err: {res.stderr.strip()}")
        if res.returncode == 0 and "successfully pushed" in res.stdout:
            return True
        if "Maximum batch GPU session count" in res.stdout or "Maximum batch GPU session count" in res.stderr:
            log("GPU session limit reached; will retry once a slot frees.")
            return False
        time.sleep(10)
    return False


def submit_code_kernel(api: KaggleApi, slug: str, message: str, version: int = 1):
    log(f"Submitting {slug} (version {version}) -> {COMPETITION}")
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=slug,
                kernel_version=version,
                message=message,
            )
            log(f"Submit call response: {res}")
            break
        except Exception as e:
            log(f"Submit attempt {attempt+1} error: {e}")
            time.sleep(12)

    time.sleep(10)
    try:
        subs = api.competition_submissions(COMPETITION)
        for s in subs:
            if s.description == message:
                log(f">>> Official Submission Found: Ref {s.ref} | Status {s.status} | Score {s.public_score} <<<")
                return s.ref, str(s.status), str(s.date)
    except Exception as e:
        log(f"Error fetching submissions: {e}")
    return None, None, None


def main():
    api = KaggleApi()
    api.authenticate()

    log("=== CASMI 2026 AUTONOMOUS 3-SUBMISSION MONITOR LAUNCHED ===")
    state_file = ROOT / "artifacts" / "validation" / "active_3_submissions_state.json"
    os.makedirs(state_file.parent, exist_ok=True)

    start_time = time.time()
    max_duration = 5400  # 90 minutes max monitoring

    while time.time() - start_time < max_duration:
        # Check active status of pushed kernels
        for kid, kinfo in KERNELS.items():
            if kinfo["pushed"] and not kinfo["completed"]:
                try:
                    st_obj = api.kernels_status(kinfo["slug"])
                    st = str(getattr(st_obj, "status", getattr(st_obj, "_status", ""))).upper()
                    fail_msg = getattr(st_obj, "failure_message", None)
                    log(f"[{kid.upper()}] Status: {st}")

                    if "COMPLETE" in st:
                        log(f">>> [{kid.upper()}] Kernel Run COMPLETE! <<<")
                        kinfo["completed"] = True
                        kinfo["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

                        # Submit to competition immediately
                        ref, status, date_str = submit_code_kernel(api, kinfo["slug"], kinfo["message"], version=1)
                        if ref:
                            kinfo["submitted"] = True
                            kinfo["ref"] = ref
                            kinfo["sub_status"] = status
                            kinfo["sub_date"] = date_str
                    elif "FAIL" in st or "ERROR" in st:
                        log(f"!!! [{kid.upper()}] Kernel run failed: {fail_msg} !!!")
                        kinfo["completed"] = True
                        kinfo["failed"] = True
                        kinfo["fail_msg"] = fail_msg
                except Exception as e:
                    log(f"Error querying status for {kid}: {e}")

        # If v99 not yet pushed, check if any slot has opened
        if not KERNELS["v99"]["pushed"]:
            running_count = sum(1 for k in ["v97", "v98"] if KERNELS[k]["pushed"] and not KERNELS[k]["completed"])
            if running_count < 2:
                log(f"Running count is {running_count} (< 2); pushing v99 now...")
                pushed = push_via_cli(KERNELS["v99"]["dir"])
                if pushed:
                    KERNELS["v99"]["pushed"] = True
                    KERNELS["v99"]["pushed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    log(">>> v99 pushed successfully and now RUNNING! <<<")

        # Check scoring status for submitted kernels
        try:
            subs = api.competition_submissions(COMPETITION)
            for kid, kinfo in KERNELS.items():
                if kinfo["submitted"] and kinfo["ref"] and kinfo["score"] is None:
                    for s in subs:
                        if str(s.ref) == str(kinfo["ref"]):
                            kinfo["sub_status"] = str(s.status)
                            if s.public_score is not None:
                                try:
                                    sc = float(s.public_score)
                                    kinfo["score"] = sc
                                    log(f"*** [{kid.upper()}] SCORED: LB {sc:.4f} (Ref {s.ref}) ***")
                                except (ValueError, TypeError):
                                    pass
        except Exception as e:
            log(f"Error checking submission scores: {e}")

        # Save snapshot
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(KERNELS, f, indent=2)

        # Check if all 3 are submitted and scored
        all_done = all(kinfo["submitted"] and kinfo["score"] is not None for kinfo in KERNELS.values())
        if all_done:
            log("All 3 submissions have completed and been scored!")
            break

        time.sleep(30)

    log("=== Final Submission Snapshot ===")
    for kid, kinfo in KERNELS.items():
        log(f"{kid.upper()}: Ref={kinfo.get('ref')}, Status={kinfo.get('sub_status')}, Score={kinfo.get('score')}")


if __name__ == "__main__":
    main()
