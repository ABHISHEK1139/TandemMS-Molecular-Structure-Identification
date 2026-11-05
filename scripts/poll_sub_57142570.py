"""Dedicated resilient polling daemon for Submission 57142570 (v18)."""
import time
import datetime
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    comp_slug = "enveda-CASMI26-molecule-id-mass-spectra"
    sub_ref = 57142570

    print(f"[{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')} UTC] Started dedicated scoring monitor for Ref {sub_ref}...", flush=True)
    last_ping = time.time()

    while True:
        try:
            subs = api.competition_submissions(comp_slug)
            target = next((s for s in subs if s.ref == sub_ref), None)
            if target:
                st = str(target.status).upper()
                score = target.public_score
                err = target.error_description

                if time.time() - last_ping >= 300 or "COMPLETE" in st or "ERROR" in st:
                    now_str = datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')
                    print(f"[{now_str} UTC] Ref: {sub_ref} | Status: {st} | Public Score: {score} | Error: {err}", flush=True)
                    last_ping = time.time()

                if "COMPLETE" in st:
                    print(f"\n[EVALUATION COMPLETE] Official Public Score for v18: {score} (Ref: {sub_ref})", flush=True)
                    return
                elif "ERROR" in st:
                    print(f"\n[EVALUATION ERROR] Ref {sub_ref} failed with status: {st} | Error: {err}", flush=True)
                    return
        except Exception as e:
            print(f"[POLL RETRY] {e}", flush=True)

        time.sleep(45)

if __name__ == "__main__":
    main()
