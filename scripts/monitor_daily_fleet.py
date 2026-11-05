import datetime
import functools
import json
import os
import socket
import sys
import time

socket.setdefaulttimeout(30)
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
LOG_FILE = 'artifacts/validation/daily_fleet_20261101.log'
OUTPUT_JSON = 'artifacts/validation/daily_fleet_20261101_results.json'

TARGETS = {
    '57860942': {'name': 'v56', 'desc': 'NP-Calibrated Rank Fusion + Skeletal InChIKey14 Dedup'},
    '57863303': {'name': 'v57', 'desc': 'NP Purity Prior + Vendor Catalog Suppression'},
    '57863487': {'name': 'v58', 'desc': 'Isobaric Distractor Suppression + Formula Pre-Gating'},
    '57864042': {'name': 'v59', 'desc': 'Strict Gated Scaffold Analog Guidance (T >= 0.70)'},
    '57863998': {'name': 'v60', 'desc': 'Characteristic Neutral Loss & Mass-Defect Alignment'}
}

def log(msg):
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    line = f'[{ts}] {msg}'
    print(line)
    try:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
    except Exception:
        pass

def save_json(data):
    try:
        os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
        with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        log(f"Error saving JSON: {e}")

def main():
    log("=" * 80)
    log("CASMI 2026: UNIFIED DAILY FLEET MONITOR (v56 - v60)")
    log("=" * 80)
    
    api = kaggle.KaggleApi()
    api.authenticate()
    
    status_records = {}
    for ref, info in TARGETS.items():
        status_records[ref] = {
            'ref': ref,
            'version': info['name'],
            'description': info['desc'],
            'status': 'PENDING',
            'public_score': None,
            'error_message': None,
            'completed_at': None
        }

    for poll in range(360): # up to 3 hours
        all_done = True
        try:
            subs = api.competition_submissions(COMP)
            by_ref = {str(s.ref): s for s in subs}
            
            for ref, rec in status_records.items():
                if rec['status'] == 'COMPLETE':
                    continue
                
                s_obj = by_ref.get(ref)
                if s_obj is not None:
                    st_str = str(s_obj.status)
                    raw_score = getattr(s_obj, 'publicScore', None)
                    if raw_score is None or str(raw_score).strip() == '':
                        raw_score = getattr(s_obj, 'public_score', None)
                    
                    score_val = None
                    if raw_score is not None and str(raw_score).strip() != '':
                        try:
                            score_val = float(str(raw_score).strip())
                        except ValueError:
                            pass
                    
                    err = getattr(s_obj, 'errorDescription', None) or getattr(s_obj, 'error_description', None)
                    
                    if 'COMPLETE' in st_str.upper() and score_val is not None:
                        rec['status'] = 'COMPLETE'
                        rec['public_score'] = score_val
                        rec['completed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        log(f">>> EVALUATION COMPLETE! [{rec['version']} | Ref {ref}] -> Public Score: {rec['public_score']} <<<")
                    elif 'ERROR' in st_str.upper() or 'FAIL' in st_str.upper():
                        rec['status'] = 'FAILED'
                        rec['error_message'] = str(err)
                        log(f">>> SUBMISSION FAILED! [{rec['version']} | Ref {ref}] -> Error: {err} <<<")
                    else:
                        all_done = False
                else:
                    all_done = False
                    
            save_json(status_records)
            
            if all_done:
                log("All 5 submissions evaluated!")
                break
                
            active_list = [f"{rec['version']}({rec['status']}:{rec['public_score']})" for rec in status_records.values()]
            log(f"[Fleet Poll {poll:03d}] Statuses: {', '.join(active_list)}")
            
        except Exception as exc:
            log(f"[Fleet Poll {poll:03d}] Polling exception: {exc}")
            
        time.sleep(30)

if __name__ == '__main__':
    main()
