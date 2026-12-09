"""Script to submit v118b (version 5) once the daily Kaggle submission quota resets.

Features:
- Checks if the daily allowance is exhausted.
- If quota exhausted, calculates exact seconds until 00:00:05 UTC tomorrow.
- Can wait automatically (--wait flag) or exit with detailed status.
- Validates the submission response and records the new submission ref to artifacts/validation/v118b_submission.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import time
from kaggle.api.kaggle_api_extended import KaggleApi
import requests

ROOT = Path(__file__).resolve().parent.parent
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
KERNEL_SLUG = "abhishek6545/casmi26-apex-sota-v118-rr3-isomer-transformer"
KERNEL_VERSION = 5
MESSAGE = "Apex SOTA v118b: RR3 Graph-Transformer Isomer Reranker (fixed bundle fallback)"
RECORD_PATH = ROOT / "artifacts" / "validation" / "v118b_submission.json"


def get_seconds_until_utc_reset() -> float:
    """Return seconds until the next 00:00:05 UTC (allowing 5s margin for Kaggle server clock)."""
    now = datetime.datetime.now(datetime.timezone.utc)
    next_day = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
    return max(0.0, (next_day - now).total_seconds())


def try_submit(api: KaggleApi) -> tuple[bool, str | None, dict]:
    """Attempt submission. Returns (success, sub_ref, details)."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        res = api.competition_submit_code(
            file_name="submission.csv",
            competition=COMPETITION,
            kernel=KERNEL_SLUG,
            kernel_version=KERNEL_VERSION,
            message=MESSAGE,
        )
        print(f"[{now_utc}] Kaggle submission succeeded: {res}")
        time.sleep(5)
        subs = api.competition_submissions(COMPETITION)
        for s in subs[:5]:
            if s.description == MESSAGE:
                ref_str = str(s.ref)
                status_str = str(s.status)
                record = {
                    "ref": ref_str,
                    "date": str(s.date),
                    "status": status_str,
                    "description": s.description,
                    "kernel_slug": KERNEL_SLUG,
                    "kernel_version": KERNEL_VERSION,
                    "submitted_at": now_utc,
                }
                RECORD_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(RECORD_PATH, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
                print(f"Recorded submission ref {ref_str} ({status_str}) to {RECORD_PATH}")
                return True, ref_str, record

        return True, None, {"response": str(res), "submitted_at": now_utc}
    except requests.exceptions.HTTPError as e:
        err_text = e.response.text if hasattr(e, "response") and e.response is not None else str(e)
        return False, None, {"error": "HTTPError", "status_code": getattr(e.response, "status_code", 400), "message": err_text}
    except Exception as e:
        return False, None, {"error": type(e).__name__, "message": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Submit v118b to Kaggle when ready")
    parser.add_argument("--wait", action="store_true", help="Sleep until 00:00:05 UTC reset and retry")
    args = parser.parse_args()

    api = KaggleApi()
    api.authenticate()

    print(f"Submitting {KERNEL_SLUG} (version {KERNEL_VERSION}) to {COMPETITION}...")
    success, ref, details = try_submit(api)
    if success:
        print(f"SUCCESS: Submission ref is {ref}")
        return

    print("Initial submission attempt failed:", details)
    if "daily Submission allowance" in str(details) and args.wait:
        wait_secs = get_seconds_until_utc_reset()
        print(f"Daily quota reached. Waiting {wait_secs:.1f}s (~{wait_secs/3600:.2f}h) until 00:00:05 UTC...", flush=True)
        time.sleep(wait_secs)
        print("Waking up at UTC reset! Retrying submission...")
        for attempt in range(5):
            success, ref, details = try_submit(api)
            if success:
                print(f"SUCCESS after wait: Submission ref is {ref}")
                return
            print(f"Attempt {attempt+1} failed: {details}. Retrying in 30s...")
            time.sleep(30)


if __name__ == "__main__":
    main()
