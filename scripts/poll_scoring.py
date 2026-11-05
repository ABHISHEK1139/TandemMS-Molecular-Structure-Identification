import time
import sys
from kaggle.api.kaggle_api_extended import KaggleApi

sys.stdout.reconfigure(encoding='utf-8')
api = KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
TARGET_REF = 57771343

print(f"Monitoring submission Ref: {TARGET_REF}...")
for poll in range(120):
    try:
        subs = api.competition_submissions(COMP)
        for s in subs:
            if s.ref == TARGET_REF:
                stat = str(s.status)
                sc = str(s.public_score or '').strip()
                err = str(s.error_description or '').strip()
                print(f"[Poll {poll:03d}] Ref {TARGET_REF} | Status: {stat} | Score: {sc} | Err: {err}", flush=True)
                if 'COMPLETE' in stat.upper() or sc != '':
                    print(f"\n{'='*60}\nFINAL SCORE EVALUATED: {sc}\n{'='*60}\n", flush=True)
                    sys.exit(0)
                elif 'ERROR' in stat.upper():
                    print(f"FAILED: {err}", flush=True)
                    sys.exit(1)
    except Exception as e:
        print(f"Poll error: {e}", flush=True)
    time.sleep(45)

print("Monitoring timed out.")
