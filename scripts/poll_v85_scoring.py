import sys
import time

sys.stdout.reconfigure(encoding='utf-8')
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
TARGET_REF = 58151265

print(f"Monitoring Apex SOTA v85 submission Ref: {TARGET_REF}...", flush=True)

# Up to 90 minutes polling (120 polls x 45s)
for poll in range(1, 121):
    try:
        subs = api.competition_submissions(COMP)
        found = False
        for s in subs:
            if str(s.ref) == str(TARGET_REF):
                found = True
                stat = str(s.status)
                sc = str(s.public_score or '').strip()
                err = str(s.error_description or '').strip()
                print(f"[Poll {poll:03d}] Ref {TARGET_REF} | Status: {stat} | Score: {sc} | Err: {err}", flush=True)
                
                if 'COMPLETE' in stat.upper() or sc != '':
                    print(f"\n{'='*70}\nAPEX SOTA V85 FINAL EVALUATED SCORE: {sc}\n{'='*70}\n", flush=True)
                    sys.exit(0)
                elif 'ERROR' in stat.upper():
                    print(f"\nCRITICAL: SUBMISSION FAILED: {err}", flush=True)
                    sys.exit(1)
        if not found:
            print(f"[Poll {poll:03d}] Ref {TARGET_REF} not found in recent submissions list", flush=True)
    except Exception as e:
        print(f"[Poll {poll:03d}] Exception while polling: {e}", flush=True)
    
    time.sleep(45)

print("Monitoring finished after maximum timeout.", flush=True)
