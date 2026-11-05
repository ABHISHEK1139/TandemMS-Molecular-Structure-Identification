import time
import sys
import functools
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
V33_REF = '57324435'
V34_KERNEL = 'abhishek6545/casmi26-apex-sota-v34'

print('=' * 75)
print('DUAL PIPELINE MONITOR: v33 Evaluation Scoring & v34 GPU Execution')
print(f'v33 Submission Ref: {V33_REF}')
print(f'v34 Kernel Slug:    {V34_KERNEL}')
print('=' * 75)

v33_done = False
v33_score = None
v34_ready = False

for poll in range(150):
    # 1. Check v33 score if not yet complete
    if not v33_done:
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == V33_REF:
                    status_str = str(s.status)
                    score_str = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    print(f'[v33 Poll {poll:02d}] Status: {status_str} | Score: {score_str} | Error: {err}')
                    if 'COMPLETE' in status_str.upper() or score_str != '':
                        v33_done = True
                        v33_score = score_str
                        print(f'\n>>> [v33 FINAL SCORE RECVD]: {v33_score} <<<\n')
                    elif 'ERROR' in status_str.upper():
                        v33_done = True
                        print(f'\n>>> [v33 ERRORED]: {err} <<<\n')
                    break
        except Exception as e:
            print(f'[v33 Poll {poll:02d}] Sub check error: {e}')

    # 2. Check v34 kernel build status
    if not v34_ready:
        try:
            k_status = api.kernels_status(V34_KERNEL)
            status_val = k_status.get('status', '') if isinstance(k_status, dict) else getattr(k_status, 'status', str(k_status))
            fail_msg = k_status.get('failureMessage', '') if isinstance(k_status, dict) else getattr(k_status, 'failure_message', '')
            print(f'[v34 Poll {poll:02d}] Kernel Status: {status_val} | Error: {fail_msg}')
            if 'COMPLETE' in str(status_val).upper():
                v34_ready = True
                print(f'\n>>> [v34 KERNEL COMPILED & READY FOR SUBMISSION] <<<\n')
        except Exception as e:
            print(f'[v34 Poll {poll:02d}] Kernel status error: {e}')

    # If v33 scored and v34 is ready, dispatch v34
    if v33_done and v34_ready:
        print('=' * 75)
        print('DISPATCHING v34 TO COMPETITION (Quota 2/5)')
        print('=' * 75)
        sub_msg = 'Apex SpectraForge SOTA v34: Dual-Gate PubChem Margin (rel>150 OR rel>130 & pop>=2.5) + Consensus Tail Backfill + Partial-GL Hybrid Co-Rerank + Enhanced E2R2 Runner-Up + Sovereign Match Shield (lib_max>=0.90)'
        res = api.competition_submit_code(
            file_name='submission.csv',
            competition=COMP,
            kernel=V34_KERNEL,
            kernel_version=1,
            message=sub_msg
        )
        print('v34 Submission Result:', res)
        print('v34 Successfully Dispatched! Now tracking v34 score...')
        time.sleep(15)
        new_subs = api.competition_submissions(COMP)
        v34_ref = str(new_subs[0].ref)
        print(f'Tracking v34 Ref: {v34_ref}')
        for sub_poll in range(180):
            try:
                s_list = api.competition_submissions(COMP)
                for s in s_list:
                    if str(s.ref) == v34_ref:
                        print(f'[v34 Sub Poll {sub_poll:02d}] Status: {s.status} | Score: {s.public_score} | Error: {s.error_description}')
                        if 'COMPLETE' in str(s.status).upper() or str(s.public_score or '').strip() != '':
                            print(f'\n' + '=' * 75)
                            print(f'>>> v34 FINAL LEADERBOARD SCORE: {s.public_score} <<<')
                            print('=' * 75)
                            sys.exit(0)
                        break
            except Exception as ex:
                print(f'[v34 Sub Poll {sub_poll:02d}] Error: {ex}')
            time.sleep(30)
        sys.exit(0)

    time.sleep(30)
