"""Decomposition auto-submit monitor: v36 (shield) / v37 (hedge) / v38 (dual-gate).

- v36 and v37 are already pushed and running their smoke (batch) GPU runs.
- When a GPU batch slot frees (either COMPLETE/ERROR), v38 is pushed.
- Each kernel that reaches COMPLETE is submitted with kernel_version=1.
- Submission refs and scores are tracked into artifacts/validation/decomp_v36_v37_v38.json.

Run (background):
  Start-Process python -ArgumentList '-X','utf8','scripts\\monitor_decomp.py' ...
"""
import json
import os
import subprocess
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
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATUS_TXT = os.path.join(ROOT, 'artifacts', 'decomp_status.txt')
RESULT_JSON = os.path.join(ROOT, 'artifacts', 'validation', 'decomp_v36_v37_v38.json')
os.makedirs(os.path.dirname(RESULT_JSON), exist_ok=True)

KERNELS = {
    'v36': {'ref': 'abhishek6545/casmi26-apex-sota-v36-shield-only',
            'pushed': True, 'submitted': False, 'done': False, 'score': None, 'error': None,
            'msg': 'Decomp v36: sovereign shield only (lib_max>=0.90) on verified 0.451 base'},
    'v37': {'ref': 'abhishek6545/casmi26-apex-sota-v37-hedge',
            'pushed': True, 'submitted': False, 'done': False, 'score': None, 'error': None,
            'msg': 'Decomp v37: enhanced E2R2 runner-up hedge only on verified 0.451 base'},
    'v38': {'ref': 'abhishek6545/casmi26-apex-sota-v38-dualgate',
            'pushed': False, 'submitted': False, 'done': False, 'score': None, 'error': None,
            'msg': 'Decomp v38: dual-gate PubChem promotion rel>130&pop>=2.5 only on verified 0.451 base'},
}
SUBMISSION_REFS = {}

TERMINAL = ('COMPLETE', 'ERROR', 'CANCELLED')


def kernel_status(ref):
    try:
        st = api.kernels_status(ref)
        if isinstance(st, dict):
            return str(st.get('status', '')), str(st.get('failureMessage', '') or '')
        return str(getattr(st, 'status', st)), str(getattr(st, 'failure_message', '') or '')
    except Exception as e:
        return 'UNKNOWN (%r)' % e, ''


def write_status(poll):
    lines = ['poll=%d utc=%s' % (poll, datetime.now(timezone.utc).isoformat())]
    for name, k in KERNELS.items():
        lines.append('%s pushed=%s submitted=%s ref=%s score=%s error=%s'
                     % (name, k['pushed'], k['submitted'], SUBMISSION_REFS.get(name, '-'),
                        k['score'], k['error']))
    try:
        with open(STATUS_TXT, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')
    except Exception:
        pass


def push_v38():
    log('pushing v38 (GPU slot freed)')
    try:
        r = subprocess.run(['kaggle', 'kernels', 'push', '-p', 'kernels/04_strong_private_0.355_to_0.359/kaggle_v38_kernel'],
                           capture_output=True, text=True, cwd=ROOT)
    except FileNotFoundError:
        r = subprocess.run([sys.executable, '-m', 'kaggle', 'kernels', 'push', '-p', 'kernels/04_strong_private_0.355_to_0.359/kaggle_v38_kernel'],
                           capture_output=True, text=True, cwd=ROOT)
    out = (r.stdout or '') + (r.stderr or '')
    log('push v38 rc=%d | %s' % (r.returncode, out.strip().replace('\n', ' | ')[:400]))
    KERNELS['v38']['pushed'] = r.returncode == 0 or 'successfully pushed' in out


def submit(name):
    k = KERNELS[name]
    log('submitting %s -> %s' % (name, k['ref']))
    try:
        res = api.competition_submit_code(file_name='submission.csv', competition=COMP,
                                          kernel=k['ref'], kernel_version=1, message=k['msg'])
        log('%s submit result: %r' % (name, res))
        return True
    except Exception as e:
        log('%s SUBMIT FAILED: %r' % (name, e))
        return False


def refresh_submission_refs():
    """Match this run's submissions by their message text."""
    try:
        subs = api.competition_submissions(COMP)
    except Exception as e:
        log('submissions fetch failed: %r' % e)
        return
    for s in subs:
        desc = str(getattr(s, 'description', '') or '')
        ref = str(getattr(s, 'ref', '') or '')
        for name, k in KERNELS.items():
            tag = 'Decomp %s' % name
            if tag in desc and name not in SUBMISSION_REFS:
                SUBMISSION_REFS[name] = ref
                log('found submission ref for %s: %s' % (name, ref))


def poll_submissions():
    try:
        subs = api.competition_submissions(COMP)
    except Exception as e:
        log('submissions fetch failed: %r' % e)
        return False
    by_ref = {str(getattr(s, 'ref', '')): s for s in subs}
    all_done = True
    for name, ref in SUBMISSION_REFS.items():
        k = KERNELS[name]
        if k['done']:
            continue
        s = by_ref.get(ref)
        if s is None:
            all_done = False
            continue
        status = str(getattr(s, 'status', ''))
        score = str(getattr(s, 'public_score', '') or '').strip()
        err = str(getattr(s, 'error_description', '') or '').strip()
        log('sub %s (%s) status=%s score=%s err=%s' % (name, ref, status, score, err[:120]))
        if score:
            k['score'] = score
            k['done'] = True
            log('>>> %s FINAL SCORE: %s <<<' % (name, score))
        elif 'ERROR' in status.upper():
            k['error'] = err or 'ERROR'
            k['done'] = True
        else:
            all_done = False
    return all_done and len(SUBMISSION_REFS) == 3


def write_results():
    out = {'generated_utc': datetime.now(timezone.utc).isoformat(),
           'mechanisms': {n: k['msg'] for n, k in KERNELS.items()},
           'baseline': {'v32_ref': '57276548', 'score': 0.451},
           'kernels': {n: {kk: k[kk] for kk in ('ref', 'pushed', 'submitted', 'score', 'error')}
                       for n, k in KERNELS.items()},
           'submission_refs': SUBMISSION_REFS}
    with open(RESULT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    log('wrote %s' % RESULT_JSON)


log('=' * 78)
log('DECOMP MONITOR START (v36 shield / v37 hedge / v38 dual-gate)')
log('=' * 78)

for poll in range(720):  # 720 * 30s = 6 h of active polling
    # 1) kernel statuses / submissions / v38 push
    try:
        st36, err36 = kernel_status(KERNELS['v36']['ref']) if not KERNELS['v36']['submitted'] else ('DONE', '')
        st37, err37 = kernel_status(KERNELS['v37']['ref']) if not KERNELS['v37']['submitted'] else ('DONE', '')
        log('poll %03d | v36=%s | v37=%s | v38=%s'
            % (poll, st36.split('.')[-1], st37.split('.')[-1],
               kernel_status(KERNELS['v38']['ref'])[0].split('.')[-1] if KERNELS['v38']['pushed'] else 'not-pushed'))

        for name, st, err in (('v36', st36, err36), ('v37', st37, err37)):
            k = KERNELS[name]
            if not k['submitted'] and 'COMPLETE' in st.upper():
                if submit(name):
                    k['submitted'] = True
            if (not k['submitted']) and any(t in st.upper() for t in TERMINAL):
                if k['submitted'] is False and 'COMPLETE' not in st.upper():
                    k['error'] = k['error'] or ('kernel %s' % st.split('.')[-1])
            if 'ERROR' in st.upper() and not k['error']:
                k['error'] = err or st
                log('%s kernel ERROR: %s' % (name, err[:200]))

        if not KERNELS['v38']['pushed']:
            busy = sum(1 for n in ('v36', 'v37')
                       if not any(t in kernel_status(KERNELS[n]['ref'])[0].upper() for t in TERMINAL))
            if busy < 2:
                push_v38()

        if KERNELS['v38']['pushed'] and not KERNELS['v38']['submitted']:
            st38, err38 = kernel_status(KERNELS['v38']['ref'])
            if 'COMPLETE' in st38.upper():
                if submit('v38'):
                    KERNELS['v38']['submitted'] = True
            elif 'ERROR' in st38.upper():
                KERNELS['v38']['error'] = err38 or st38
                log('v38 kernel ERROR: %s' % err38[:200])

        refresh_submission_refs()
        if len(SUBMISSION_REFS) >= 1 and poll_submissions():
            write_results()
            log('ALL DONE')
            sys.exit(0)

        write_status(poll)
    except Exception as e:
        log('poll %03d exception: %r' % (poll, e))

    time.sleep(30)

log('monitor timed out without all scores')
write_results()
sys.exit(1)
