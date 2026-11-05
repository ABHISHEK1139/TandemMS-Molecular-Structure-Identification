import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    comp_slug = "enveda-CASMI26-molecule-id-mass-spectra"
    target_refs = [57117000, 57113002]

    print(f"Long-poll daemon started for submissions: {target_refs}...", flush=True)
    start_time = time.time()
    last_log_time = time.time()

    while True:
        try:
            subs = api.competition_submissions(comp_slug)
            for ref in target_refs:
                s = next((x for x in subs if x.ref == ref), None)
                if s:
                    status_str = str(s.status).upper()
                    score = s.public_score
                    if "COMPLETE" in status_str:
                        print(f"\n[FINAL SCORE] Ref: {ref} COMPLETE! Score: {score}", flush=True)
                        return
                    elif "ERROR" in status_str:
                        print(f"\n[ERROR] Ref: {ref} encountered error: {status_str}", flush=True)

            if time.time() - last_log_time >= 300: # 5 min heartbeat
                elapsed_min = (time.time() - start_time) / 60.0
                print(f"[{elapsed_min:.1f}m] Still PENDING in Kaggle evaluation queue...", flush=True)
                last_log_time = time.time()

        except Exception as e:
            print(f"[POLL ERROR] {e}", flush=True)

        time.sleep(30)

if __name__ == "__main__":
    main()
