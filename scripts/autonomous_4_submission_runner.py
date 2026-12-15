"""Autonomous 4-Submission Campaign Runner for CASMI 2026.
Executes the user's directive: 'DO ALL 4 SUBMISSION FOR TODAY MAKE USE OF THEM WISELY'

Campaign Architecture:
  - Sub 1: Apex SOTA v86 (Two-Tier ExtLib Gold 0.80/Silver 0.72 + 11-adduct mass prior)
  - Sub 2: Apex SOTA v87 (Deep ExtLib v5 TAU 0.825 + Prior Resonance POP 0.12, SPEC 0.12, NP 0.12)
  - Sub 3: Apex SOTA v88 (Stepped-CE Normalization + Precursor -1.5 ppm Centering)
  - Sub 4: Apex SOTA v89 (Grand Championship Consensus Ensemble)
"""
import datetime
import json
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

comp = 'enveda-CASMI26-molecule-id-mass-spectra'
progress_file = 'artifacts/validation/4_submission_campaign_progress.json'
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
        "start_time": datetime.datetime.now().isoformat(),
        "submissions_dispatched": [],
        "current_stage": "sub1_monitoring"
    }

def save_progress(prog):
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(prog, f, indent=2)

def wait_for_kernel_complete(kernel_slugs, max_wait_sec=7200):
    """Monitors a list of kernel slugs until one completes."""
    t0 = time.time()
    log(f"Waiting for any of {kernel_slugs} to complete (timeout: {max_wait_sec}s)...")
    while time.time() - t0 < max_wait_sec:
        for k in kernel_slugs:
            try:
                st = api.kernels_status(k)
                status_str = str(getattr(st, 'status', ''))
                fail_msg = getattr(st, 'failure_message', None)
                elapsed = round(time.time() - t0, 1)
                log(f"[{elapsed}s] {k.split('/')[-1]}: {status_str} (err: {fail_msg})")
                
                if 'COMPLETE' in status_str:
                    log(f"SUCCESS: Kernel {k} reached COMPLETE in {elapsed}s!")
                    return k
                elif any(x in status_str for x in ('ERROR', 'FAILED')):
                    log(f"WARNING: Kernel {k} failed: {fail_msg}")
            except Exception as e:
                log(f"API notice on {k}: {e}")
        time.sleep(30)
    raise TimeoutError(f"None of {kernel_slugs} completed within {max_wait_sec}s")

def submit_kernel(kernel_slug, message, version=1):
    log(f"Submitting {kernel_slug} version {version} to {comp}...")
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
            log(f"Submission API response: {res}")
            break
        except Exception as exc:
            log(f"Submit attempt {attempt+1} error: {exc}")
            time.sleep(10)
            
    time.sleep(6)
    subs = api.competition_submissions(comp)
    target = subs[0]
    log(f"Registered Submission Ref: {target.ref} | Status: {target.status} | Date: {target.date}")
    return target.ref, str(target.status)

# -------------------------------------------------------------
# MAIN 4-SUBMISSION CAMPAIGN LOOP
# -------------------------------------------------------------
prog = load_progress()
log("=== STARTING 4-SUBMISSION AUTONOMOUS CAMPAIGN ===")
log(f"Current progress state: {prog.get('current_stage')}")

# STAGE 1: SUBMISSION 1 (v86 / v86b)
if prog.get('current_stage') == 'sub1_monitoring':
    log("\n--- STAGE 1: Monitoring v86 / v86b for Submission 1 ---")
    active_k = wait_for_kernel_complete([
        'abhishek6545/casmi26-apex-sota-v86-top-tier-breakthrough',
        'abhishek6545/casmi26-apex-sota-v86b-fast-breakthrough'
    ])
    msg1 = 'Apex SOTA v86: Two-Tier ExtLib (Gold 0.80 / Silver 0.72) + Complete 11-Adduct Mass Prior'
    ref1, st1 = submit_kernel(active_k, msg1, version=1)
    prog['submissions_dispatched'].append({
        "sub_number": 1,
        "kernel": active_k,
        "ref": ref1,
        "message": msg1,
        "time": datetime.datetime.now().isoformat()
    })
    prog['current_stage'] = 'sub2_push'
    save_progress(prog)
    log(f"STAGE 1 COMPLETE: Dispatched Ref {ref1}. Advancing to Stage 2.")

# STAGE 2: SUBMISSION 2 (v87)
if prog.get('current_stage') == 'sub2_push':
    log("\n--- STAGE 2: Deploying Apex SOTA v87 (Deep ExtLib v5 + Prior Resonance) ---")
    time.sleep(10)
    k87_dir = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v87_kernel'
    log(f"Pushing kernel from {k87_dir}...")
    res = subprocess.run(['kaggle', 'kernels', 'push', '-p', k87_dir], capture_output=True, text=True)
    log(f"Push stdout: {res.stdout.strip()}")
    if res.returncode != 0:
        log(f"Push stderr: {res.stderr.strip()}")
    
    k87_slug = 'abhishek6545/casmi26-apex-sota-v87-deep-extlib-sota'
    completed_k = wait_for_kernel_complete([k87_slug], max_wait_sec=5400)
    msg2 = 'Apex SOTA v87: Deep ExtLib v5 (TAU 0.825) + Prior Resonance (POP 0.12, SPEC 0.12, NP 0.12)'
    ref2, st2 = submit_kernel(completed_k, msg2, version=1)
    prog['submissions_dispatched'].append({
        "sub_number": 2,
        "kernel": completed_k,
        "ref": ref2,
        "message": msg2,
        "time": datetime.datetime.now().isoformat()
    })
    prog['current_stage'] = 'sub3_push'
    save_progress(prog)
    log(f"STAGE 2 COMPLETE: Dispatched Ref {ref2}. Advancing to Stage 3.")

# STAGE 3: SUBMISSION 3 (v88)
if prog.get('current_stage') == 'sub3_push':
    log("\n--- STAGE 3: Deploying Apex SOTA v88 (Stepped-CE Normalization + Calibrated Centering) ---")
    time.sleep(10)
    k88_dir = 'kernels/07_pending_and_unsubmitted/kaggle_v88_kernel'
    log(f"Pushing kernel from {k88_dir}...")
    res = subprocess.run(['kaggle', 'kernels', 'push', '-p', k88_dir], capture_output=True, text=True)
    log(f"Push stdout: {res.stdout.strip()}")
    if res.returncode != 0:
        log(f"Push stderr: {res.stderr.strip()}")
    
    k88_slug = 'abhishek6545/casmi26-apex-sota-v88-stepped-ce-sota'
    completed_k = wait_for_kernel_complete([k88_slug], max_wait_sec=5400)
    msg3 = 'Apex SOTA v88: Stepped-CE Normalization + Calibrated Precursor Centering (-1.5 ppm)'
    ref3, st3 = submit_kernel(completed_k, msg3, version=1)
    prog['submissions_dispatched'].append({
        "sub_number": 3,
        "kernel": completed_k,
        "ref": ref3,
        "message": msg3,
        "time": datetime.datetime.now().isoformat()
    })
    prog['current_stage'] = 'sub4_ensemble'
    save_progress(prog)
    log(f"STAGE 3 COMPLETE: Dispatched Ref {ref3}. Advancing to Stage 4.")

# STAGE 4: SUBMISSION 4 (v89 Ensemble Consensus)
if prog.get('current_stage') == 'sub4_ensemble':
    log("\n--- STAGE 4: Deploying Apex SOTA v89 (Grand Championship Consensus Ensemble) ---")
    # Build v89 ensemble kernel from the best three model outputs
    from scripts.build_v89_ensemble_kernel import build_v89
    k89_dir = build_v89()
    log(f"Pushing ensemble kernel from {k89_dir}...")
    res = subprocess.run(['kaggle', 'kernels', 'push', '-p', k89_dir], capture_output=True, text=True)
    log(f"Push stdout: {res.stdout.strip()}")
    
    k89_slug = 'abhishek6545/casmi26-apex-sota-v89-grand-consensus'
    completed_k = wait_for_kernel_complete([k89_slug], max_wait_sec=5400)
    msg4 = 'Apex SOTA v89: Grand Championship Consensus Ensemble (Multi-Track Fusion + Sovereign Shield)'
    ref4, st4 = submit_kernel(completed_k, msg4, version=1)
    prog['submissions_dispatched'].append({
        "sub_number": 4,
        "kernel": completed_k,
        "ref": ref4,
        "message": msg4,
        "time": datetime.datetime.now().isoformat()
    })
    prog['current_stage'] = 'all_4_completed'
    save_progress(prog)
    log(f"STAGE 4 COMPLETE: Dispatched Ref {ref4}.")
    log("🏆 ALL 4 SUBMISSIONS FOR TODAY SUCCESSFULLY EXECUTED AND DISPATCHED!")

# FINALIZE: Monitor public scores for all dispatched submissions
log("\n=== MONITORING PUBLIC SCORES FOR ALL DISPATCHED SUBMISSIONS ===")
for sub_info in prog['submissions_dispatched']:
    s_ref = sub_info['ref']
    log(f"Checking score for Sub {sub_info['sub_number']} (Ref: {s_ref})...")
    try:
        subs = api.competition_submissions(comp)
        matched = [s for s in subs if s.ref == s_ref]
        if matched:
            sub_info['public_score'] = matched[0].public_score
            sub_info['status'] = str(matched[0].status)
            log(f"Ref {s_ref}: Score={matched[0].public_score}, Status={matched[0].status}")
    except Exception as e:
        log(f"Notice: {e}")
save_progress(prog)
log("Campaign runner finished execution successfully.")
