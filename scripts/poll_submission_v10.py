"""Poll Kaggle competition submission until completion and report score."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

SUBMISSION_REF = 57071375
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

def main():
    api = KaggleApi()
    api.authenticate()
    print(f"Polling submission ref {SUBMISSION_REF}...", flush=True)
    t0 = time.time()
    while True:
        try:
            subs = api.competition_submissions(COMPETITION)
            hit = None
            for s in subs:
                ref = getattr(s, 'ref', None) or getattr(s, 'id', None)
                if ref == SUBMISSION_REF or str(ref) == str(SUBMISSION_REF):
                    hit = s
                    break
            
            elapsed = time.time() - t0
            if hit:
                status = str(getattr(hit, '_status', '') or getattr(hit, 'status', ''))
                score = getattr(hit, '_public_score', None) or getattr(hit, 'publicScore', None) or getattr(hit, 'public_score', None)
                print(f"[{elapsed:.0f}s] Status: {status}, Score: {score}", flush=True)
                if "complete" in status.lower() and score is not None:
                    print(f"\n==========================================", flush=True)
                    print(f"FINAL SUBMISSION SCORED: {score}", flush=True)
                    print(f"==========================================\n", flush=True)
                    break
                elif "error" in status.lower() or "failed" in status.lower():
                    print(f"Submission failed with status: {status}", flush=True)
                    sys.exit(1)
            else:
                print(f"[{elapsed:.0f}s] Submission {SUBMISSION_REF} not found in recent list.", flush=True)
        except Exception as e:
            print(f"Error checking status: {e}", flush=True)
            
        time.sleep(30)

if __name__ == "__main__":
    main()
