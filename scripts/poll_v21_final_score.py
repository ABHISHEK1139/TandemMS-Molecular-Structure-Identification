"""Poll Kaggle competition submission Ref 56557660 until evaluation completes and print score."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

def main():
    api = KaggleApi()
    api.authenticate()
    comp_slug = "enveda-CASMI26-molecule-id-mass-spectra"
    target_ref = 56557660

    print(f"Monitoring Submission Ref: {target_ref}...", flush=True)
    start_time = time.time()

    while time.time() - start_time < 1800:  # 30 min max
        try:
            subs = api.competition_submissions(comp_slug)
            for sub in subs:
                if sub.ref == target_ref:
                    st = str(sub.status).upper()
                    sc = sub.public_score
                    err = sub.error_description
                    elapsed = (time.time() - start_time) / 60.0
                    print(f"[{elapsed:.1f}m] Status: {st} | Score: {sc} | Error: {err}", flush=True)

                    if "COMPLETE" in st:
                        print(f"\n=======================================================")
                        print(f"OFFICIAL PUBLIC SCORE FOR V21: {sc}")
                        print(f"=======================================================\n")
                        return
                    elif "ERROR" in st:
                        print(f"\n[ERROR] Submission failed with status: {st} ({err})")
                        return
                    break
        except Exception as e:
            print(f"[POLL ERROR] {e}", flush=True)

        time.sleep(20)

if __name__ == "__main__":
    main()
