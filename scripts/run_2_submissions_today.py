"""Dedicated 2-Submission Runner for CASMI 2026 (2026-11-10 UTC).
Directly executes the user's directive:
'analze mistake and push the boundaries for today only 2 submision for today'

Monitors v86 and v87, dispatches exactly 2 submissions, and tracks public leaderboard scores.
"""
import datetime
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

comp = 'enveda-CASMI26-molecule-id-mass-spectra'
progress_file = 'artifacts/validation/2_submissions_today_progress.json'
os.makedirs(os.path.dirname(progress_file), exist_ok=True)

def log(msg):
    t_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{t_str}] {msg}", flush=True)

def load_progress():
    if os.path.exists(progress_file):
        try:
            with open(progress_file, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "date": datetime.datetime.now().strftime("%Y-%m-%d"),
        "target_submissions": 2,
        "submissions_dispatched": [],
        "completed": False
    }

def save_progress(prog):
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(prog, f, indent=2)

def wait_for_kernel(kernel_slug, max_wait_sec=7200):
    t0 = time.time()
    log(f"Monitoring kernel {kernel_slug} (timeout {max_wait_sec}s)...")
    while time.time() - t0 < max_wait_sec:
        try:
            st = api.kernels_status(kernel_slug)
            status_str = str(getattr(st, 'status', ''))
            fail_msg = getattr(st, 'failure_message', None)
            elapsed = round(time.time() - t0, 1)
            log(f"[{elapsed}s] {kernel_slug.split('/')[-1]}: {status_str} (err: {fail_msg})")
            
            if 'COMPLETE' in status_str:
                log(f">>> VICTORY: {kernel_slug} COMPLETED in {elapsed}s! <<<")
                return True
            elif any(x in status_str for x in ('ERROR', 'FAILED')):
                log(f">>> ERROR: {kernel_slug} failed: {fail_msg} <<<")
                return False
        except Exception as e:
            log(f"API notice on {kernel_slug}: {e}")
        time.sleep(30)
    return False

def submit_kernel(kernel_slug, message, version=1):
    log(f"Dispatching submission for {kernel_slug} (v{version})...")
    log(f"Message: {message}")
    for attempt in range(5):
        try:
            res = api.competition_submit_code(
                file_name='submission.csv',
                competition=comp,
                kernel=kernel_slug,
                kernel_version=version,
                message=message
            )
            log(f"Submit response: {res}")
            break
        except Exception as e:
            log(f"Submit attempt {attempt+1} error: {e}")
            time.sleep(10)
            
    time.sleep(6)
    subs = api.competition_submissions(comp)
    latest = subs[0]
    log(f"Registered Ref: {latest.ref} | Status: {latest.status} | Date: {latest.date}")
    return latest.ref, str(latest.status)

def monitor_scoring(sub_ref):
    log(f"Tracking scoring evaluation for Ref {sub_ref}...")
    t0 = time.time()
    while True:
        try:
            subs = api.competition_submissions(comp)
            matched = [s for s in subs if s.ref == sub_ref]
            if matched:
                cur = matched[0]
                st = str(cur.status)
                sc = cur.public_score
                elapsed_m = round((time.time() - t0) / 60.0, 1)
                log(f"[{elapsed_m}m] Ref {sub_ref}: Status={st} | Score={sc}")
                if 'COMPLETE' in st or sc is not None:
                    log(f"*** EVALUATION COMPLETE: Score = {sc} (MRR@25) ***")
                    return sc
                elif any(x in st for x in ('ERROR', 'FAILED')):
                    log(f"Submission failed evaluation: {cur.error_description}")
                    return None
        except Exception as e:
            log(f"Notice during scoring check: {e}")
        time.sleep(45)

prog = load_progress()
log("=================================================================")
log("CASMI 2026: 2-SUBMISSION TARGET CAMPAIGN (2026-11-10 UTC)")
log("=================================================================")

# --- SUBMISSION 1: Apex SOTA v86 ---
k86 = 'abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough'
msg1 = 'Apex SOTA v86: Two-Tier ExtLib (Gold 0.80 / Silver 0.72) + Complete 11-Adduct Mass Prior'

dispatched_refs = [s['sub_number'] for s in prog['submissions_dispatched']]

if 1 not in dispatched_refs:
    log("\n>>> EXECUTING SUBMISSION 1: v86 <<<")
    success86 = wait_for_kernel(k86, max_wait_sec=5400)
    if success86:
        ref1, st1 = submit_kernel(k86, msg1, version=3)
        prog['submissions_dispatched'].append({
            "sub_number": 1,
            "kernel": k86,
            "version": 3,
            "ref": ref1,
            "message": msg1,
            "score": None,
            "time": datetime.datetime.now().isoformat()
        })
        save_progress(prog)
        log("Submission 1 successfully dispatched! Monitoring scoring...")
        sc1 = monitor_scoring(ref1)
        prog['submissions_dispatched'][0]['score'] = sc1
        save_progress(prog)
    else:
        log("v86 execution failed or timed out. Skipping to v87.")

# --- SUBMISSION 2: Apex SOTA v87 ---
k87 = 'abhishek6545/casmi26-apex-sota-v87-deep-extlib-sota'
msg2 = 'Apex SOTA v87: Deep ExtLib v5 (TAU 0.825) + Prior Resonance (POP 0.12, SPEC 0.12, NP 0.12)'

dispatched_refs = [s['sub_number'] for s in prog['submissions_dispatched']]

if 2 not in dispatched_refs:
    log("\n>>> EXECUTING SUBMISSION 2: v87 <<<")
    success87 = wait_for_kernel(k87, max_wait_sec=5400)
    if success87:
        ref2, st2 = submit_kernel(k87, msg2, version=1)
        prog['submissions_dispatched'].append({
            "sub_number": 2,
            "kernel": k87,
            "version": 1,
            "ref": ref2,
            "message": msg2,
            "score": None,
            "time": datetime.datetime.now().isoformat()
        })
        save_progress(prog)
        log("Submission 2 successfully dispatched! Monitoring scoring...")
        sc2 = monitor_scoring(ref2)
        prog['submissions_dispatched'][-1]['score'] = sc2
        prog['completed'] = True
        save_progress(prog)
    else:
        log("v87 execution failed or timed out.")

log("\n=================================================================")
log("2-SUBMISSION TARGET CAMPAIGN COMPLETE FOR TODAY!")
log("=================================================================")
for sub in prog['submissions_dispatched']:
    log(f"Sub {sub['sub_number']}: Ref={sub['ref']}, Score={sub.get('score')}, Msg={sub['message']}")
