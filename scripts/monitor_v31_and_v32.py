import time
import sys
import functools
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
V31_REF = '57273707'
V32_KERNEL = 'abhishek6545/casmi26-apex-sota-v32-synthesis'

print('=' * 70)
print('UNIFIED CONCURRENT MONITOR: v31 Score Tracking & v32 GPU/Submission')
print('=' * 70)

v31_done = False
v31_score = None
v32_kernel_done = False
v32_submitted = False
v32_sub_ref = None
v32_sub_done = False
v32_score = None

for cycle in range(300):
    cur_time = time.strftime('%H:%M:%S')
    print(f'\n--- [CYCLE {cycle:03d}] {cur_time} ---')
    
    # 1. Check v31 Status
    if not v31_done:
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == V31_REF:
                    st = str(s.status)
                    sc = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    print(f' [v31] Ref: {V31_REF} | Status: {st} | Score: {sc} | Error: {err}')
                    if 'COMPLETE' in st.upper() or sc != '':
                        v31_done = True
                        v31_score = sc
                        print(f' >>> [v31 RESULT] Public Score: {sc} <<<')
                    break
        except Exception as e:
            print(f' [v31] Error polling: {e}')

    # 2. Check v32 Kernel Status
    if not v32_kernel_done:
        try:
            k_status = api.kernels_status(V32_KERNEL)
            status_val = k_status.get('status', '') if isinstance(k_status, dict) else getattr(k_status, 'status', str(k_status))
            fail_msg = k_status.get('failureMessage', '') if isinstance(k_status, dict) else getattr(k_status, 'failure_message', '')
            print(f' [v32 Kernel] Status: {status_val} | Error: {fail_msg}')
            if 'COMPLETE' in str(status_val).upper():
                v32_kernel_done = True
                print(' >>> [v32 Kernel] GPU EXECUTION COMPLETE! Ready for submission. <<<')
            elif 'FAIL' in str(status_val).upper() or 'ERROR' in str(status_val).upper():
                print(f' >>> [v32 Kernel] GPU EXECUTION FAILED: {fail_msg} <<<')
                v32_kernel_done = True
                v32_submitted = True
        except Exception as e:
            print(f' [v32 Kernel] Error polling: {e}')

    # 3. If v32 Kernel is done and not submitted, dispatch submission (Quota 4/5)
    if v32_kernel_done and not v32_submitted:
        print(' >>> Dispatching v32 to Kaggle Competition (Quota 4/5)... <<<')
        try:
            sub_msg = 'Apex SOTA v32: Pinned Docker + CC-BY ChEBI/LMSD Candidates + rel>150 Promo + E2R2 + FragGap on Simulator-Blind'
            res = api.competition_submit_code(
                file_name='submission.csv',
                competition=COMP,
                kernel=V32_KERNEL,
                kernel_version=1,
                message=sub_msg
            )
            print(f' >>> v32 Submit API response: {res} <<<')
            v32_submitted = True
            time.sleep(5)
            # Find sub ref
            subs = api.competition_submissions(COMP)
            for s in subs:
                if s.description and 'v32' in s.description:
                    v32_sub_ref = str(s.ref)
                    print(f' >>> v32 Submission Ref Identified: {v32_sub_ref} <<<')
                    break
        except Exception as e:
            print(f' >>> Error dispatching v32 submission: {e} <<<')

    # 4. Check v32 Submission Status
    if v32_submitted and v32_sub_ref and not v32_sub_done:
        try:
            subs = api.competition_submissions(COMP)
            for s in subs:
                if str(s.ref) == v32_sub_ref:
                    st = str(s.status)
                    sc = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    print(f' [v32 Sub] Ref: {v32_sub_ref} | Status: {st} | Score: {sc} | Error: {err}')
                    if 'COMPLETE' in st.upper() or sc != '':
                        v32_sub_done = True
                        v32_score = sc
                        print(f' >>> [v32 RESULT] Final LB Score: {sc} <<<')
                    break
        except Exception as e:
            print(f' [v32 Sub] Error polling: {e}')

    # 5. Check if both are fully complete
    if v31_done and (v32_sub_done or (v32_kernel_done and not v32_submitted)):
        print('\n' + '=' * 70)
        print('ALL PIPELINES COMPLETE!')
        print(f'v31 Final Score: {v31_score}')
        print(f'v32 Final Score: {v32_score}')
        print('=' * 70)
        break

    time.sleep(20)
