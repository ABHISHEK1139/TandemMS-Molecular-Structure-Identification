"""Automated submitter for Apex SOTA v76 when daily allowance opens."""
from __future__ import annotations

import datetime
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
KERNEL = "abhishek6545/casmi26-apex-v76-reranker-v2-1-sota"
KERNEL_VERSION = 1
MESSAGE = "Apex SOTA v76: CrossModalRerankerV2.1 + Soft-Rank MRR + Sovereign Match Shield + Canonical Tautomer Dedup"

def main():
    print("=" * 80)
    print("  CASMI 2026: APEX SOTA V76 AUTOMATED SUBMITTER")
    print(f"  Target Kernel: {KERNEL} (v{KERNEL_VERSION})")
    print("=" * 80)

    api = KaggleApi()
    api.authenticate()

    while True:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        print(f"[{now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}] Attempting submission of v76...")

        try:
            res = api.competition_submit_code(
                file_name="submission.csv",
                competition=COMPETITION,
                kernel=KERNEL,
                kernel_version=KERNEL_VERSION,
                message=MESSAGE
            )
            print("\n" + "=" * 80)
            print(f"🎉 SUCCESS! v76 successfully submitted to {COMPETITION}!")
            print(f"Submission Response: {res}")
            print("=" * 80)
            break
        except Exception as e:
            msg = str(e)
            if hasattr(e, "response") and e.response is not None:
                msg = e.response.text
            print(f"  Kaggle Response: {msg}")

            if "daily Submission allowance" in msg or "FAILED_PRECONDITION" in msg:
                # Sleep until closer to 00:00 UTC or 15 minutes
                print("  Daily allowance exhausted. Sleeping for 15 minutes before retry...\n")
                time.sleep(900)
            else:
                print(f"  Unexpected error: {msg}. Retrying in 60s...\n")
                time.sleep(60)

if __name__ == "__main__":
    main()
