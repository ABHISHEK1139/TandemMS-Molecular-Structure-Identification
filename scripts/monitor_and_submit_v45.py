import time
import sys
import os
import functools
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
KERNEL_SLUG = 'abhishek6545/casmi26-apex-sota-v45-grand-sovereign'

print('=' * 80)
print(f'MONITORING AND SUBMITTING {KERNEL_SLUG}')
print('=' * 80)

# Step 1: Monitor kernel commit run
for poll in range(120):
    try:
        status_obj = api.kernels_status(KERNEL_SLUG)
        status_str = str(getattr(status_obj, 'status', ''))
        err = getattr(status_obj, 'failureMessage', '') or getattr(status_obj, 'failure_message', '') or ''
        print(f'[Kernel Poll {poll:03d}] Status: {status_str} | Failure: {err}')
        
        if 'COMPLETE' in status_str.upper():
            print('\n>>> Kernel commit completed successfully! <<<\n')
            break
        elif 'ERROR' in status_str.upper() or 'FAIL' in status_str.upper():
            print(f'\n>>> KERNEL FAILED: {err} <<<\n')
            sys.exit(1)
    except Exception as exc:
        print(f'[Kernel Poll {poll:03d}] Polling error: {exc}')
        
    time.sleep(30)
else:
    print('Kernel monitoring timed out.')
    sys.exit(1)

# Step 2: Submit to competition
message = 'Apex SOTA v45: Grand Sovereign (0.477 Frontier + Sovereign Match Shield + Metric-Exact InChIKey14 Dedup & Slot Reclaim + Golden Mid 0.80 + 1-Slot Tail Challenge)'
print(f'Submitting version 1 to competition {COMP}...')
sub_result = api.competition_submit_code(
    file_name='submission.csv',
    competition=COMP,
    kernel=KERNEL_SLUG,
    kernel_version=1,
    message=message
)
print('Submission dispatched successfully!')
print(f'Submission Result: {sub_result}')

# Step 3: Monitor submission scoring
print('=' * 80)
print('MONITORING HIDDEN TEST SCORING...')
print('=' * 80)

tracked_ref = None
for poll in range(250):
    try:
        subs = api.competition_submissions(COMP)
        if tracked_ref is None and subs:
            tracked_ref = str(subs[0].ref)
            print(f'Identified latest submission Ref: {tracked_ref}')
            
        for s in subs:
            if str(s.ref) == tracked_ref:
                stat = str(s.status)
                sc = str(s.public_score or '').strip()
                err = str(s.error_description or '').strip()
                print(f'[Score Poll {poll:03d}] Ref {tracked_ref} -> Status: {stat} | Score: {sc} | Err: {err}')
                
                if 'COMPLETE' in stat.upper() or sc != '':
                    print(f'\n================================================================================')
                    print(f'FINAL EVALUATED LB SCORE: {sc}')
                    print(f'================================================================================\n')
                    sys.exit(0)
                elif 'ERROR' in stat.upper():
                    print(f'\n>>> EVALUATION ERROR: {err} <<<\n')
                    sys.exit(1)
    except Exception as exc:
        print(f'[Score Poll {poll:03d}] API check warning: {exc}')
        
    time.sleep(30)
