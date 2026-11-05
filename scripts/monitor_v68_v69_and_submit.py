"""Monitor v68 and v69 kernel runs, dispatch submissions, and poll leaderboard scores.
"""
import time
import sys
import json
from pathlib import Path

# Configure stdout for utf-8
sys.stdout.reconfigure(encoding='utf-8')

import kaggle
api = kaggle.KaggleApi()
api.authenticate()

COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
V68_KERNEL = 'abhishek6545/casmi26-apex-sota-v68-neural-ensemble-sovereign'
V69_KERNEL = 'abhishek6545/casmi26-apex-sota-v69-neural-ensemble-hedged'

print("=== Starting Monitor for v68 & v69 ===", flush=True)
print(f"Target Competition: {COMPETITION}", flush=True)
print(f"Kernel 1: {V68_KERNEL}", flush=True)
print(f"Kernel 2: {V69_KERNEL}", flush=True)

kernels = {
    'v68': {
        'kernel': V68_KERNEL,
        'msg': 'Apex SOTA v68: Upstream Neural Ensemble (0.5*z_pub + 0.5*z_retrained) + Sovereign Match Shield (lib_max >= 0.90) + Canonical Tautomer Dedup',
        'submitted': False,
        'sub_ref': None,
        'score': None
    },
    'v69': {
        'kernel': V69_KERNEL,
        'msg': 'Apex SOTA v69: Upstream Neural Ensemble + Hedged Leader Pinning (v[0] at rank 2) + Neural Outsider Slot Recovery + Gated Library Match Bonus',
        'submitted': False,
        'sub_ref': None,
        'score': None
    }
}

t0 = time.time()
while True:
    all_done = True
    for tag, info in kernels.items():
        if info['score'] is not None:
            continue
        all_done = False
        
        # Check kernel status if not yet submitted
        if not info['submitted']:
            try:
                k_status = api.kernels_status(info['kernel'])
            except Exception as e:
                print(f"[{time.strftime('%X')}] Warning: kernels_status network glitch for {tag}: {e}", flush=True)
                time.sleep(10)
                continue

            status_str = str(getattr(k_status, 'status', ''))
            fail_msg = getattr(k_status, 'failure_message', None) or getattr(k_status, 'failureMessage', None)
            print(f"[{time.strftime('%X')}] {tag} kernel status: {status_str}", flush=True)
            
            if 'COMPLETE' in status_str:
                print(f"--> {tag} kernel completed! Submitting to competition...", flush=True)
                try:
                    res = api.competition_submit_code(
                        file_name='submission.csv',
                        competition=COMPETITION,
                        kernel=info['kernel'],
                        kernel_version=1,
                        message=info['msg']
                    )
                    sub_ref = getattr(res, 'ref', None)
                    print(f"--> {tag} submitted successfully! Submission ref: {sub_ref}", flush=True)
                    info['submitted'] = True
                    info['sub_ref'] = sub_ref
                except Exception as e:
                    print(f"Error submitting {tag}: {e}", flush=True)
            elif 'ERROR' in status_str or 'CANCEL' in status_str or fail_msg:
                print(f"ERROR: {tag} kernel failed: {fail_msg}", flush=True)
                info['score'] = 'FAILED'
        
        # Check submission status if submitted
        elif info['sub_ref'] is not None and info['score'] is None:
            try:
                subs = api.competition_submissions(COMPETITION)
            except Exception as e:
                print(f"[{time.strftime('%X')}] Warning: competition_submissions network glitch: {e}", flush=True)
                time.sleep(10)
                continue

            for s in subs:
                if str(s.ref) == str(info['sub_ref']):
                    s_status = str(s.status)
                    print(f"[{time.strftime('%X')}] {tag} submission ref {s.ref} status: {s_status}", flush=True)
                    if 'COMPLETE' in s_status:
                        score = float(s.public_score)
                        print(f"🎉🎉🎉 {tag} SCORED: {score:.5f} (Ref: {s.ref}) 🎉🎉🎉", flush=True)
                        info['score'] = score
                    elif 'ERROR' in s_status:
                        print(f"❌ {tag} submission failed: {s.error_description}", flush=True)
                        info['score'] = 'ERROR'
                    break
    
    if all_done:
        print("=== All jobs completed and scored! ===", flush=True)
        break
        
    time.sleep(30)

# Save results
out_path = Path('artifacts/validation/v68_v69_results.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(kernels, indent=2))
print(f"Saved results to {out_path}", flush=True)
