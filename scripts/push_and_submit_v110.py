"""Persistent Submitter for Apex SOTA v110 (Triple Synergy) as today's 5th submission.

Runs persistently for up to 4 hours to wait out Kaggle's GPU queue during active scoring.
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
SLUG = "abhishek6545/casmi26-apex-sota-v110-triple-synergy"
MSG = "Apex SOTA v110: Triple Synergy (Network Consensus LAM=0.35 + Gate-0.78 Learned Reranker + Mass-Offset Filter)"


def log(msg: str) -> None:
    t_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{t_str}] {msg}", flush=True)


def main():
    api = KaggleApi()
    api.authenticate()

    log(f"Persistent monitor started for {SLUG}...")
    
    # 4 hours timeout (720 checks * 20s)
    for iteration in range(720):
        try:
            st = api.kernels_status(SLUG)
            raw = str(getattr(st, "_status", None) or getattr(st, "status", None)).upper()
            if iteration % 3 == 0 or "COMPLETE" in raw or "FAILED" in raw or "ERROR" in raw:
                log(f"[{iteration}] v110 status: {raw}")
                
            if "COMPLETE" in raw:
                log("Kernel COMPLETE! Submitting to competition...")
                for attempt in range(5):
                    try:
                        sub_res = api.competition_submit_code(
                            file_name="submission.csv",
                            competition=COMPETITION,
                            kernel=SLUG,
                            kernel_version=1,
                            message=MSG,
                        )
                        log(f"Submit response: {sub_res}")
                        time.sleep(10)
                        subs = api.competition_submissions(COMPETITION)
                        for s in subs:
                            if s.description == MSG:
                                log(f">>> OFFICIAL 5TH SUBMISSION REGISTERED: Ref {s.ref} | Status {s.status} | Date {s.date} <<<")
                                return
                        log("Submitted successfully.")
                        return
                    except Exception as sub_err:
                        log(f"Submission attempt {attempt+1} notice: {sub_err}")
                        time.sleep(10)
                return
            elif "ERROR" in raw or "FAILED" in raw:
                log(f"Kernel failed: {st}")
                return
        except Exception as e:
            log(f"Status check exception: {e}")
        time.sleep(20)


if __name__ == "__main__":
    main()
