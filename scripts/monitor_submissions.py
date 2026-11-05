import time
import sys
import functools
import kaggle

sys.stdout.reconfigure(encoding='utf-8')
print = functools.partial(print, flush=True)

api = kaggle.KaggleApi()
api.authenticate()

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
SUBS_TO_TRACK = {
    '57324435': {'name': 'v33 Dual-Gate Margin + Runner-Up Hedge', 'done': False, 'score': None},
    '57326250': {'name': 'v34 Consensus Tail Backfill + Hybrid GL/ICE', 'done': False, 'score': None}
}

print('=' * 80)
print('DUAL SUBMISSION EVALUATION MONITOR')
for ref, info in SUBS_TO_TRACK.items():
    print(f"Tracking Ref {ref}: {info['name']}")
print('=' * 80)

for poll in range(250):
    all_done = True
    try:
        subs = api.competition_submissions(COMP)
        sub_dict = {str(s.ref): s for s in subs}
        for ref, info in SUBS_TO_TRACK.items():
            if not info['done']:
                s = sub_dict.get(ref)
                if s:
                    status_str = str(s.status)
                    score_str = str(s.public_score or '').strip()
                    err = str(s.error_description or '').strip()
                    name = info['name']
                    print(f'[Poll {poll:03d}] {name} (Ref {ref}) -> Status: {status_str} | Score: {score_str} | Error: {err}')
                    if 'COMPLETE' in status_str.upper() or score_str != '':
                        info['done'] = True
                        info['score'] = score_str
                        print(f"\n>>> [FINAL SCORE RECEIVED] Ref {ref} ({name}): {score_str} <<<\n")
                    elif 'ERROR' in status_str.upper():
                        info['done'] = True
                        print(f"\n>>> [ERROR] Ref {ref}: {err} <<<\n")
                    else:
                        all_done = False
                else:
                    all_done = False
    except Exception as e:
        print(f'[Poll {poll:03d}] Error checking submissions: {e}')
        all_done = False

    if all_done:
        print('=' * 80)
        print('ALL TRACKED SUBMISSIONS EVALUATED!')
        for ref, info in SUBS_TO_TRACK.items():
            print(f"Ref {ref} ({info['name']}): Score = {info['score']}")
        print('=' * 80)
        sys.exit(0)

    time.sleep(30)
