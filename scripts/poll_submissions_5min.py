import time
import json
import sys
from datetime import datetime, timezone
from kaggle.api.kaggle_api_extended import KaggleApi

def parse_score(val):
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == 'none':
        return None
    try:
        return float(s)
    except ValueError:
        return None

def main():
    api = KaggleApi()
    api.authenticate()
    
    comp = 'enveda-CASMI26-molecule-id-mass-spectra'
    target_refs = [57071375, 57073445]
    
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}] Starting 5-minute poller for refs: {target_refs}...", flush=True)
    
    start_time = time.time()
    
    while True:
        try:
            subs = api.competition_submissions(comp)
            status_map = {}
            for s in subs:
                if s.ref in target_refs:
                    score = parse_score(s.public_score)
                    status_map[s.ref] = {
                        'ref': s.ref,
                        'status': str(s.status),
                        'score': score,
                        'description': s.description,
                        'date': str(s.date)
                    }
            
            elapsed = int(time.time() - start_time)
            now_str = datetime.now(timezone.utc).strftime('%H:%M:%S UTC')
            print(f"\n--- [{now_str} | +{elapsed}s] ---", flush=True)
            for ref in target_refs:
                info = status_map.get(ref)
                if info:
                    print(f"  Ref {ref}: Status={info['status']}, Score={info['score']}", flush=True)
                else:
                    print(f"  Ref {ref}: Not found in recent submissions", flush=True)
            
            # Save status to json
            with open('artifacts/active_submissions_status.json', 'w') as f:
                json.dump({
                    'timestamp': now_str,
                    'elapsed_sec': elapsed,
                    'submissions': status_map
                }, f, indent=2)
            
            # Check if all completed
            all_done = True
            for ref in target_refs:
                info = status_map.get(ref)
                if not info or 'PENDING' in info['status']:
                    all_done = False
                    break
                    
            if all_done:
                print(f"\n[{now_str}] ALL TARGET SUBMISSIONS RESOLVED!", flush=True)
                for ref in target_refs:
                    info = status_map.get(ref, {})
                    print(f"  Ref {ref} => Score: {info.get('score')}", flush=True)
                break
                
        except Exception as e:
            print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}] Error polling: {e}", flush=True)
            
        # 5-minute sleep interval as requested by user
        time.sleep(300)

if __name__ == '__main__':
    main()
