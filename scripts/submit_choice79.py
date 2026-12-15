"""Check a verified CPU v2 commit. Submission requires --submit, monitoring is read-only."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_choice79_commit import (COMP, KERNEL, VERSION, PUSH_SHA, REMOTE_SHA, CPU_SHA, VAL,
                                             current_version, digest, local_proof, require, verify)

MESSAGE = 'v169 Choice79 CPU | D2-disjoint first-choice ranking on Iter17, library and C2a locks, bounded forward scoring'
CONTROL = 59848555
PREFIX = 'v169_cpu_v2_submission_'


def now():
    return datetime.now(timezone.utc)


def utc(dt):
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def write(path, record):
    data = json.dumps(record, indent=2, allow_nan=False).encode()
    with path.open('xb') as fp:
        fp.write(data)
    print(path.name, digest(data), flush=True)


def submission(s):
    return dict(ref=s.ref, date=utc(s.date).isoformat(), description=s.description, url=s.url,
                status=s.status.name, public_score=s.public_score or None, error=s.error_description or None)


def snapshot(api):
    comp, = [x for x in api.competitions_list(search='CASMI26').competitions if x.ref.endswith('/'+COMP)]
    leader = float(api.competition_leaderboard_view(COMP, page_size=3)[0].score)
    history = [submission(s) for s in api.competition_submissions(COMP, page_size=100)]
    when = now()
    control, = [s for s in history if s['ref'] == CONTROL]
    require(control['status'] == 'COMPLETE' and float(control['public_score']) == .532, 'Control result changed')
    best = max(float(s['public_score']) for s in history if s['status']=='COMPLETE' and s['public_score'])
    return dict(utc=when.isoformat(), deadline=utc(comp.deadline).isoformat(), disabled=comp.submissions_disabled,
                limit=comp.max_daily_submissions, user_rank=comp.user_rank, teams=comp.team_count, leader=leader,
                best_recent_complete=best, gap=round(leader-best, 6), control=control, recent_checked=len(history),
                today=[s['ref'] for s in history if datetime.fromisoformat(s['date']).date()==when.date()],
                matches=[s for s in history if 'choice79' in (str(s['url'])+' '+str(s['description'])).lower()])


def eligible(s, when):
    require(not s['disabled'] and when < datetime.fromisoformat(s['deadline']), 'Submissions closed')
    require(len(s['today']) < s['limit'], 'Daily limit reached')
    require(not s['matches'], 'Existing Choice79 submission')


def check_entry(records, ref):
    row, = [s for s in records if s['ref'] == ref]
    require(row['description'] == MESSAGE and re.fullmatch(
        r'(?:https://www\.kaggle\.com)?/code/'+re.escape(KERNEL)+r'\?scriptVersionId=\d+', row['url'] or ''),
        'Unexpected submission description or notebook URL')
    return row


def prepare(api, proof_file):
    require(sys.flags.optimize == 0, 'Run with assertions enabled')
    push, cpu = local_proof()
    proof = json.loads(proof_file.read_bytes())
    require(proof['verified'] and proof['version'] == VERSION and proof['kernel'] == KERNEL and
            (proof['push_sha256'],proof['pull_sha256'],proof['cpu_replay_sha256']) == (PUSH_SHA,REMOTE_SHA,CPU_SHA),
            'Evidence belongs to another build')
    require(proof['verifier_sha256'] == digest((ROOT/'scripts/verify_choice79_commit.py').read_bytes()),
            'Verifier changed after output check')
    checked = verify(ROOT/proof['folder'], cpu)
    require(all(proof[k]==v for k,v in checked.items()), 'Evidence changed since verification')
    require(proof['remote']==current_version(api,push), 'Current version differs from verified run')
    require(api.kernels_status(KERNEL).status.name == 'COMPLETE', 'Notebook did not finish')
    state = snapshot(api)
    eligible(state, now())
    return dict(competition=COMP, kernel=KERNEL, version=VERSION, message=MESSAGE, output='submission.csv',
                script_sha256=digest(Path(__file__).read_bytes()), proof=proof_file.name,
                proof_sha256=digest(proof_file.read_bytes()), push_sha256=PUSH_SHA, snapshot=state)


def submit_once(api, record, directory):
    # An interrupted request leaves a durable intent. Reconcile with Kaggle before attempting recovery.
    require(not list(directory.glob(PREFIX+'*.json')), 'Previous submission attempt on disk')
    eligible(record['snapshot'], now())
    stamp = now().strftime('%Y%m%dT%H%M%SZ')
    write(directory/(PREFIX+'intent.json'), dict(record, attempt_utc=now().isoformat()))
    response = api.competition_submit_code(file_name='submission.csv', competition=COMP, kernel=KERNEL,
                                           kernel_version=VERSION, message=MESSAGE)
    receipt = dict(utc=now().isoformat(), response=json.loads(str(response)), ref=response.ref,
                   proof_sha256=record['proof_sha256'], kernel=KERNEL, version=VERSION)
    write(directory/(PREFIX+stamp+'.json'), receipt)
    print(receipt, flush=True)
    require(response.ref and response.ref > 0, 'No submission reference returned, check Kaggle')
    history = [submission(s) for s in api.competition_submissions(COMP,page_size=100)]
    entry = check_entry(history, response.ref)
    write(directory/(PREFIX+'confirmed_'+stamp+'.json'),dict(utc=now().isoformat(), submission=entry))
    print(entry,flush=True)


def monitor(api, ref):
    stamp = now().strftime('%Y%m%dT%H%M%SZ')
    log = VAL / f'v169_scoring_{ref}_{stamp}.jsonl'
    url = None
    failures = 0
    with log.open('x',encoding='utf8') as fp:
        for _ in range(180):
            try:
                rows = [submission(s) for s in api.competition_submissions(COMP, page_size=100)]
                entry = check_entry(rows, ref)
                require(url is None or url == entry['url'], 'Submission URL changed')
                url = entry['url']
                event = dict(utc=now().isoformat(), **entry)
                failures = 0
            except (ValueError, TypeError):
                raise
            except Exception as exc:
                failures += 1
                if failures >= 5:
                    raise
                event = dict(utc=now().isoformat(), ref=ref, request_error=type(exc).__name__)
            fp.write(json.dumps(event)+'\n')
            fp.flush()
            print(event['utc'], ref, event.get('status') or event.get('request_error'), flush=True)
            if event.get('status')=='ERROR' or (event.get('status')=='COMPLETE' and event.get('public_score')):
                print(event, flush=True)
                result = dict(event=event, kernel=KERNEL, version=VERSION, history=log.name,
                              history_sha256=digest(log.read_bytes()), snapshot=snapshot(api))
                require(check_entry(result['snapshot']['matches'],ref)==entry, 'Score not consistent across both checks')
                write(VAL/f'v169_official_{ref}_{stamp}.json',result)
                return
            time.sleep(240)
    raise TimeoutError('Reconcile the scoring log with the competition API')


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--proof', type=Path)
    mode.add_argument('--monitor', type=int)
    parser.add_argument('--submit',action='store_true')
    args = parser.parse_args()
    if args.monitor is not None and args.submit:
        parser.error('Monitoring is read-only')
    api = KaggleApi()
    api.authenticate()
    if args.monitor is not None:
        monitor(api,args.monitor)
    else:
        record = prepare(api,args.proof)
        print(record,flush=True)
        if args.submit:
            submit_once(api,record,VAL)


if __name__=='__main__':
    main()
