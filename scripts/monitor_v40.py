"""Monitor for v40 (E2R2-off arm): wait for COMPLETE, submit, track score."""
import sys
import time
from datetime import datetime, timezone

import kaggle

sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def log(*a):
    print('[%s]' % datetime.now(timezone.utc).strftime('%m-%d %H:%M:%S'), *a, flush=True)


api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
REF = 'abhishek6545/casmi26-apex-sota-v40-noe2r2'
MSG = 'Decomp v40: E2R2 top-1 rank-2 insert disabled on verified 0.451 base'

submitted = False
sub_ref = None
for poll in range(480):
    try:
        if not submitted:
            st = api.kernels_status(REF)
            status = str(st.get('status', '') if isinstance(st, dict) else getattr(st, 'status', st))
            log('poll %03d | v40=%s' % (poll, status.split('.')[-1]))
            if 'COMPLETE' in status.upper():
                res = api.competition_submit_code(file_name='submission.csv', competition=COMP,
                                                  kernel=REF, kernel_version=1, message=MSG)
                log('v40 submit result: %r' % (res,))
                submitted = True
                if isinstance(res, dict) and res.get('ref'):
                    sub_ref = str(res['ref'])
            elif 'ERROR' in status.upper():
                log('v40 kernel ERROR - aborting')
                sys.exit(1)
        else:
            subs = api.competition_submissions(COMP)
            if sub_ref is None:
                for s in subs:
                    if 'Decomp v40' in str(getattr(s, 'description', '') or ''):
                        sub_ref = str(getattr(s, 'ref', ''))
                        log('found v40 submission ref: %s' % sub_ref)
                        break
            else:
                for s in subs:
                    if str(getattr(s, 'ref', '')) == sub_ref:
                        status = str(getattr(s, 'status', ''))
                        score = str(getattr(s, 'public_score', '') or '').strip()
                        log('sub v40 (%s) status=%s score=%s' % (sub_ref, status, score))
                        if score:
                            log('>>> v40 FINAL SCORE: %s <<<' % score)
                            sys.exit(0)
                        if 'ERROR' in status.upper():
                            log('v40 scoring ERROR')
                            sys.exit(1)
    except Exception as e:
        log('poll %03d exception: %r' % (poll, e))
    time.sleep(45)

log('v40 monitor timed out')
sys.exit(1)
