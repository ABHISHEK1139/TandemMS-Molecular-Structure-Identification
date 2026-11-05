import time
import sys
import functools
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
KERNELS = [
    'abhishek6545/casmi26-apex-sota-v33',
    'abhishek6545/casmi26-apex-spectraforge-sota-v33'
]

print('=' * 70)
print('DUAL MONITOR: Tracking v33 & v33b GPU Execution and Auto-Submission')
print('=' * 70)

winning_kernel = None
for poll in range(150):
    for k in KERNELS:
        try:
            k_name = k.split('/')[1]
            k_status = api.kernels_status(k)
            status_val = k_status.get('status', '') if isinstance(k_status, dict) else getattr(k_status, 'status', str(k_status))
            fail_msg = k_status.get('failureMessage', '') if isinstance(k_status, dict) else getattr(k_status, 'failure_message', '')
            print(f'[Poll {poll:02d}] {k_name} -> Status: {status_val} | Error: {fail_msg}')
            if 'COMPLETE' in str(status_val).upper():
                winning_kernel = k
                print(f'\n>>> WINNING KERNEL READY: {winning_kernel} <<<\n')
                break
        except Exception as e:
            print(f'Error checking {k}: {e}')
    if winning_kernel:
        break
    time.sleep(20)

if not winning_kernel:
    print('Timed out waiting for v33 kernels.')
    sys.exit(1)

# Step 2: Submit winning kernel to competition
print('=' * 70)
print(f'DISPATCHING {winning_kernel} TO COMPETITION (Quota 1/5 for Today)')
print('=' * 70)
sub_msg = 'Apex SpectraForge SOTA v33: Dual-Gate PubChem Margin (rel>150 OR rel>130 & pop>=2.5) + CC-BY LMSD + FragGap + Enhanced E2R2 Runner-Up + Sovereign Match Shield (lib_max>=0.90)'
res = api.competition_submit_code(
    file_name='submission.csv',
    competition=COMP,
    kernel=winning_kernel,
    kernel_version=1,
    message=sub_msg
)
print('Submission result:', res)

# Step 3: Poll submission until scored
print('=' * 70)
print('MONITORING SUBMISSION SCORING')
print('=' * 70)
v33_sub_ref = None
time.sleep(10)
subs = api.competition_submissions(COMP)
for s in subs:
    if s.description and 'v33' in s.description:
        v33_sub_ref = str(s.ref)
        print(f'Found v33 submission Ref: {v33_sub_ref}')
        break

if not v33_sub_ref and subs:
    v33_sub_ref = str(subs[0].ref)
    print(f'Tracking latest submission Ref: {v33_sub_ref}')

if v33_sub_ref:
    for poll in range(180):
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == v33_sub_ref:
                    status_str = str(s.status)
                    score_str = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    print(f'[v33 Sub Poll {poll:02d}] Status: {status_str} | Score: {score_str} | Error: {err}')
                    if 'COMPLETE' in status_str.upper() or score_str != '':
                        print(f'\n' + '=' * 70)
                        print(f'>>> v33 FINAL LEADERBOARD SCORE: {score_str} <<<')
                        print('=' * 70)
                        sys.exit(0)
        except Exception as e:
            print(f'[v33 Sub Poll {poll:02d}] Error: {e}')
        time.sleep(30)
