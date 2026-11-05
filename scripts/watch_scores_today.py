"""Poll-only watcher for the 2026-10-18 decomposition + v41 control submissions.

Unlike monitor_decomp.py this NEVER re-submits an existing kernel on restart; it only
submits v41 once, after its batch run reaches COMPLETE, then polls all refs.
Writes artifacts/validation/today_scores.json.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import kaggle

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'artifacts', 'validation', 'today_scores.json')

api = kaggle.KaggleApi()
api.authenticate()

REFS = {
    'v37': {'ref': '57337594', 'score': None, 'status': 'PENDING'},
    'v36': {'ref': '57337675', 'score': None, 'status': 'PENDING'},
    'v38': {'ref': '57338173', 'score': None, 'status': 'PENDING'},
    'v40': {'ref': '57338200', 'score': None, 'status': 'PENDING'},
}
V41_KERNEL = 'abhishek6545/casmi26-apex-v41-control'
V41_MSG = 'v41-pure control: byte-identical v32/0.451 recipe on refreshed default pool (788,589)'


def log(*a):
    print('[%s]' % datetime.now(timezone.utc).strftime('%m-%d %H:%M:%S'), *a, flush=True)


def kernel_state(ref):
    try:
        st = api.kernels_status(ref)
        s = st.get('status', '') if isinstance(st, dict) else getattr(st, 'status', '')
        s = str(s)
        return 'COMPLETE' if 'COMPLETE' in s else s
    except Exception as e:
        return 'UNKNOWN(%r)' % e


def write_out(submitted_ref=None):
    doc = {'generated_utc': datetime.now(timezone.utc).isoformat(),
           'baseline': {'v32_ref': '57276548', 'score': 0.451, 'pool': 774943},
           'pool_note': 'all of these ride the refreshed 788,589 pool',
           'submissions': REFS}
    if submitted_ref:
        doc['v41'] = {'ref': submitted_ref, 'kernel': V41_KERNEL, 'status': 'PENDING'}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(doc, f, indent=1)


v41_submitted = False
v41_ref = None
for poll in range(2000):
    try:
        subs = api.competition_submissions(COMP)
        by_ref = {str(getattr(s, 'ref', '')): s for s in subs}
    except Exception as e:
        log('fetch failed: %r' % e)
        time.sleep(60)
        continue

    done = 0
    for name, k in REFS.items():
        if k['score'] is not None:
            done += 1
            continue
        s = by_ref.get(k['ref'])
        if s is None:
            continue
        status = str(getattr(s, 'status', ''))
        score = str(getattr(s, 'public_score', '') or '').strip()
        k['status'] = status
        if score:
            k['score'] = score
            log('>>> %s FINAL: %s <<<' % (name, score))
        elif 'ERROR' in status.upper():
            k['status'] = 'ERROR'
            log('%s ERROR' % name)

    if v41_ref and v41_ref in by_ref:
        s = by_ref[v41_ref]
        score = str(getattr(s, 'public_score', '') or '').strip()
        st = str(getattr(s, 'status', ''))
        if score:
            log('>>> v41 FINAL: %s <<<' % score)
            doc = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'v41': {'ref': v41_ref, 'score': score, 'status': st},
                   'baseline': {'v32_ref': '57276548', 'score': 0.451, 'pool': 774943}, 'submissions': REFS}
            with open(OUT, 'w', encoding='utf-8') as f:
                json.dump(doc, f, indent=1)
            break

    if not v41_submitted:
        ks = kernel_state(V41_KERNEL)
        log('v41 batch kernel: %s' % ks)
        if ks == 'COMPLETE':
            try:
                res = api.competition_submit_code(file_name='submission.csv', competition=COMP,
                                                  kernel=V41_KERNEL, kernel_version=1, message=V41_MSG)
                log('v41 submit result: %r' % res)
            except Exception as e:
                log('v41 SUBMIT FAILED: %r' % e)
            time.sleep(20)
            try:
                subs = api.competition_submissions(COMP)
                for s in subs:
                    if V41_MSG[:30] in str(getattr(s, 'description', '') or ''):
                        v41_ref = str(getattr(s, 'ref', ''))
                        break
            except Exception:
                pass
            v41_submitted = True
            log('v41 ref=%s' % v41_ref)

    write_out(v41_ref)

    if done == 4 and v41_ref:
        log('all four decompositions scored; continuing to watch v41')
    time.sleep(90)

log('watcher exiting')
