import datetime
import functools
import json
import os
import sys
import time
from kaggle.api.kaggle_api_extended import KaggleApi

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
REFS = {'57933072': 'v66', '57933083': 'v67'}
OUT_JSON = 'artifacts/validation/v66_v67_results.json'

def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    print(f'[{ts}] {msg}')

def main():
    log("Starting v66 & v67 scoring monitor...")
    api = KaggleApi()
    api.authenticate()
    
    results = {}
    for poll in range(120): # up to 60 min
        try:
            subs = api.competition_submissions(COMP)
            by_ref = {str(s.ref): s for s in subs}
            all_done = True
            
            for ref, ver in REFS.items():
                s = by_ref.get(ref)
                if s is None:
                    continue
                st = str(s.status)
                sc = getattr(s, 'publicScore', getattr(s, 'public_score', None))
                if 'COMPLETE' in st.upper() and sc is not None and str(sc).strip() != '':
                    score_val = float(str(sc).strip())
                    results[ver] = {'ref': ref, 'score': score_val, 'status': 'COMPLETE'}
                    log(f">>> {ver} (Ref {ref}) SCORED: {score_val} <<<")
                else:
                    all_done = False
                    log(f"[{poll:02d}] {ver} (Ref {ref}): {st} (score: {sc})")
                    
            if results:
                os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
                with open(OUT_JSON, 'w') as f:
                    json.dump(results, f, indent=2)
                    
            if all_done and len(results) == len(REFS):
                log("All submissions scored!")
                break
        except Exception as e:
            log(f"Polling error: {e}")
            
        time.sleep(30)

if __name__ == '__main__':
    main()
