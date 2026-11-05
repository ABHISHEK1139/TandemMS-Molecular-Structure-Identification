"""Poll competition submissions until v8 and v9 are scored."""
import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "enveda-CASMI26-molecule-id-mass-spectra"
REFS = [57061924, 57061880]

def main():
    api = KaggleApi()
    api.authenticate()

    print(f"Monitoring scoring status for submissions: {REFS}...")
    t0 = time.time()
    
    while True:
        try:
            subs = api.competition_submissions(COMP)
            scores = {}
            statuses = {}
            for s in subs:
                ref = getattr(s, 'ref', None) or getattr(s, 'id', None)
                if ref in REFS:
                    scores[ref] = getattr(s, 'publicScore', None)
                    statuses[ref] = str(getattr(s, 'status', ''))
            
            elapsed = time.time() - t0
            print(f"[{elapsed:.0f}s] Statuses: {statuses} | Scores: {scores}", flush=True)

            all_done = True
            for ref in REFS:
                st = statuses.get(ref, '').lower()
                sc = scores.get(ref)
                if 'complete' not in st or sc is None:
                    all_done = False
                    
            if all_done:
                print("="*60, flush=True)
                print("ALL TARGET SUBMISSIONS SCORED!", flush=True)
                for ref in REFS:
                    print(f"Submission {ref}: Score = {scores.get(ref)} (Status: {statuses.get(ref)})", flush=True)
                print("="*60, flush=True)
                break
                
        except Exception as e:
            print("Polling exception:", e, flush=True)
            
        time.sleep(60)

if __name__ == "__main__":
    main()
