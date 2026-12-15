"""Join the Choice79 experiments and a pinned Kaggle code submission using local receipts only."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import submit_choice79 as submit
from scripts.verify_choice79_commit import (COMP, CPU_SHA, KERNEL, PUSH, PUSH_SHA, REMOTE,
                                            REMOTE_SHA, VAL, VERSION, digest, require, verify)

PRIOR_SHA = '528c933e2556990d2e856dcee2fc79eed54551fab28c12e1aff275e39586385a'
SENSITIVITY_SHA = 'fb4be21a0ea80fa601ecbfcb6ecab243e0d89df37b0bdb872a492e10030706a7'
IDENTITY_SHA = 'f0dae7acc3fa370faa8e781a746d5f2e26c3bccaad2ff1e3dee3acd2eaf426eb'
INTENT_SHA = '191fed05630e1d94f54444794b02b61b8d294d1b6bd2a8ffaefd20d779822f8d'
ACCEPTED_SHA = '6ba95304329d82ae725d80a3afe03ddf0745bee08843d53f6a3afd7d8543017b'
CONFIRMED_SHA = '56ffda8e7a1de65c14dd52ba1382a75eacf764e1bb5d19d2edda9a91effc0255'
FIRST_CHECK_SHA = '2bd7d22930b9d2db17e2b1aad0a0101f2ce070769e0f7cfaaf61970f9351de5e'
LOG_SHA = '9d4f16382e8ecc1386c473334c7ee0f8fbff6002795180bf9e108481bd258f0b'


class Evidence:
    def __init__(self):
        self.files = {}

    def read(self, path, expected=None):
        path = (ROOT / path).resolve()
        key = path.relative_to(ROOT).as_posix()
        data = path.read_bytes()
        sha = digest(data)
        require(expected is None or expected == sha, f'Hash mismatch for {key}')
        require(self.files.setdefault(key, sha) == sha, f'File changed during check: {key}')
        return data

    def load(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def suite(self, path, expected=None):
        attrs = ElementTree.fromstring(self.read(path, expected)).find('testsuite').attrib
        return {k: int(attrs[k]) for k in ('tests', 'errors', 'failures', 'skipped')}


def local_record(files):
    old = files.load(VAL/'v169_combined_20261214.json', PRIOR_SHA)
    for name, sha in old['evidence_sha256'].items():
        files.read(name, sha)
    push = files.load(PUSH, PUSH_SHA)
    pull = files.load(REMOTE, REMOTE_SHA)
    m = push['manifest']
    require(push['competition'] == COMP and old['remote_cpu'] == push['prior_remote'] and
            push['kernel'] == pull['kernel'] == KERNEL and pull['version'] == push['response']['versionNumber'] == VERSION
            and pull['push_sha256'] == PUSH_SHA and pull['notebook_sha256'] == m['notebook_sha256']
            and pull['same_bytes'] and all(pull['same_sources'].values()), 'Different Kaggle build')
    directory = ROOT / pull['folder']
    files.read(directory/'kernel-metadata.json', pull['metadata_sha256'])
    files.read(directory/(KERNEL.split('/')[-1]+'.ipynb'), m['notebook_sha256'])
    fail = files.load(VAL/'v169_cpu_v1_error_20261214.json', push['prior_error_sha256'])
    for item in fail['evidence']:
        files.read(ROOT/'artifacts/v169_cpu_v1_failed_20261214'/item['file'], item['sha256'])
    gpu = files.load(VAL/'v169_gpu_recovery_20261214T175935Z.json',
                     'd84be24f03c984fdfcf01cfb65ac18d4e911deeb2388f99b7557cdfb14f9a620')
    plan = files.load(VAL/'v169_cpu_planner_20261214.json', push['workload_sha256'])
    paired = files.load(VAL/'v169_forward_sensitivity_20261214.json', SENSITIVITY_SHA)
    identity = files.load(VAL/'v169_forward_identity_check_20261214.json', IDENTITY_SHA)
    require(plan['planner_sha256'] == paired['planner_sha256'] == m['planner_sha256'] and
            paired['push_sha256'] == PUSH_SHA and paired['cpu_sha256'] == CPU_SHA and
            not paired['inference']['mismatched_orders'] and identity['summary_sha256'] == SENSITIVITY_SHA
            and identity['mismatches'] == 0, 'Replay or identity check does not match deployment')
    work = ROOT/'artifacts/v169_forward_check_20261214'
    for group, folder in [('initial', work), ('supplementary', work/'supplementary')]:
        for model in ('ice', 'gl'):
            for name, sha in paired['forward'][group][model]['hashes'].items():
                files.read(folder/model/name, sha)
    files.read(work/'supplementary_cpu.json', paired['forward']['extra_cpu_sha256'])
    for name, sha in zip(('submission_pre_neon17.csv', 'submission.csv'), identity['csv_sha256'], strict=True):
        files.read(work/'paired'/name, sha)
    files.read('scripts/evaluate_choice79_forward.py', paired['source_sha256'])
    files.read('scripts/score_choice79_forward.py', paired['scoring_script_sha256'])
    files.read('scripts/check_choice79_identities.py', identity['script_sha256'])
    tests = {s['file']: files.suite(VAL/s['file'], s['sha256']) for s in fail['suites']}
    for label, sha in [('bounded_focus', push['tests_sha256']), ('verify_focus', None), ('verify_recheck', None),
                       ('verify_fixed', None), ('submit_focus', 'ac8b4f6b44bbf89a1edab63f20de864467858d028798643c3c51336ed6e09550'),
                       ('outcome_focus', '557c4cc1037d3b312f7459a314050527fa4412af7505b0ad3dd37db27290d34a')]:
        name = f'v169_cpu_{label}_20261214.xml'
        tests[name] = files.suite(VAL/name, sha)
    return dict(competition=COMP, kernel=KERNEL, kernel_version=VERSION, control=old['control'],
                baseline=old['baseline'], change=old['change']+' CPU v2 limits both auxiliary forward passes.',
                previous_record_sha256=PRIOR_SHA, fit=old['split']['d2_reserved'], constraints=old['constraints'],
                local_comparisons=old['matched_comparison'], late_sensitivity=paired['tiers'],
                identity_check={k:identity[k] for k in ('rdkit','n_structures','mismatches','tiers')},
                first_cpu_attempt=fail['reason'], gpu_recovery=gpu['response']['error'],
                forward_limits=m['forward_limits'], remote_at_download=pull, tests=tests,
                tests_scope='Only the two earlier disjoint partitions can be added. Intermediate failures precede the fixed build.',
                limitations=old['limitations']+paired['limits']+[
                    'The visible run exercises 12 lists. It cannot verify which time guards or fallback paths run on hidden data.',
                    'Any score difference includes device, retrieval limits, model and live inputs. It cannot identify a single cause.'])


def decision(entry, control):
    status = entry['status']
    if status in ('ERROR', 'PENDING'):
        return None, None, ('REJECT failed execution' if status == 'ERROR' else 'PENDING official score')
    require(status == 'COMPLETE' and entry['public_score'] not in ('', None) and not entry['error'],
            'Incomplete scoring evidence')
    score = float(entry['public_score'])
    require(0 <= score <= 1, 'Invalid MRR')
    delta = round(score - control['public_score'], 6)
    if delta == 0:
        return score, delta, 'KEEP control as incumbent. Public scores tied.'
    return score, delta, ('KEEP new public best' if delta > 0 else 'REJECT as a public improvement. KEEP control.')


def reconcile(first, official, ref):
    require(first['ref'] == ref, 'Submission reference differs')
    if official is None:
        return first
    event = official['event']
    entry = submit.check_entry(official['snapshot']['matches'], ref)
    require(official['kernel'] == KERNEL and official['version'] == VERSION and entry['status'] in ('COMPLETE','ERROR')
            and all(event[k] == v for k, v in entry.items()) and
            all(entry[k] == first[k] for k in ('ref','date','description','url')), 'Inconsistent scoring record')
    require(first['status'] == 'PENDING' or first == entry, 'Conflicting terminal records')
    return entry


def visible_timing(files, folder, limits):
    """Stress each model separately, keeping the observed non-prediction time fixed."""
    log = files.load(folder/(KERNEL.split('/')[-1]+'.log'), LOG_SHA)
    control = files.load(ROOT/'artifacts/v162_commit_20261214/casmi26-v162-iter17-control.log',
                         '3853ecce7f84a6e9f73844a793ffb5457290b6afe5fbb68770ba1f00cebab637')
    first = files.load(folder/'v43_execution_receipt.json')['stages']
    late = {key:files.load(folder/f'{key}_work/{key}_out.json.meta.json') for key in ('ice','gl')}
    rows = []
    for stage, models, ceilings in [('first', first, [5400,4000]), ('e160', late, [1500,1500])]:
        for index, model in enumerate(('ice', 'gl')):
            meta = models[model]
            limit = limits[stage][index]
            cost = meta['seconds'] - meta['t_pred'] + limit * meta['t_pred']/meta['n_pred']
            rows.append(dict(stage=stage, model=model, planned_limit=limit, max_budget=ceilings[index],
                             seconds_at_limit=round(cost,2), **{k:meta[k] for k in ('seconds','t_load','t_pred','n_pred')}))
    return dict(last_log_seconds=round(log[-1]['time'],2), control_last_log_seconds=round(control[-1]['time'],2),
                forward=rows, scope='Visible CPU timings. Linear scaling assumes the same prediction cost and overhead. '
                'Actual late budgets may decrease. Neither the full run nor an accuracy forecast is simulated.')


def outcome(files, report, ref, official_path):
    intent = files.load(VAL/(submit.PREFIX+'intent.json'), INTENT_SHA)
    require((intent['competition'], intent['kernel'], intent['version'], intent['push_sha256'], intent['message'])
            == (COMP, KERNEL, VERSION, PUSH_SHA, submit.MESSAGE), 'Different submission request')
    submit.eligible(intent['snapshot'], datetime.fromisoformat(intent['attempt_utc']))
    files.read('scripts/submit_choice79.py', intent['script_sha256'])
    proof = files.load(VAL/intent['proof'], intent['proof_sha256'])
    files.read('scripts/verify_choice79_commit.py', proof['verifier_sha256'])
    require(proof['verified'] and proof['kernel'] == KERNEL and proof['version'] == VERSION and
            proof['push_sha256'] == PUSH_SHA and proof['pull_sha256'] == REMOTE_SHA and proof['cpu_replay_sha256'] == CPU_SHA and
            proof['remote']['notebook_sha256'] == report['remote_at_download']['notebook_sha256'], 'Wrong commit proof')
    cpu = files.load(VAL/'v169_cpu_offline_lock_20261214.json', CPU_SHA)
    other = files.load(VAL/'v169_cpu_verified_20261214T200448Z.json', FIRST_CHECK_SHA)
    require({k for k in proof.keys() | other.keys() if proof.get(k) != other.get(k)} == {'utc','folder'},
            'Independent downloads disagree')
    for evidence in (other, proof):
        folder = ROOT/evidence['folder']
        require(all(evidence[k] == v for k, v in verify(folder, cpu).items()), 'Smoke evidence changed')
        files.read(folder/'download-receipt.json')
        files.read(folder/(KERNEL.split('/')[-1]+'.log'), LOG_SHA)
        for name, sha in evidence['files'].items():
            files.read(folder/name, sha)
    report['timing'] = visible_timing(files, ROOT/proof['folder'], report['forward_limits'])
    receipt_path, = VAL.glob(submit.PREFIX+'[0-9]*.json')
    response = files.load(receipt_path, ACCEPTED_SHA)
    require(response['ref'] == ref == response['response']['ref'] and response['proof_sha256'] == intent['proof_sha256']
            and response['kernel'] == KERNEL and response['version'] == VERSION, 'Unexpected submission receipt')
    confirmed = files.load(VAL/receipt_path.name.replace(submit.PREFIX, submit.PREFIX+'confirmed_', 1), CONFIRMED_SHA)
    first = submit.check_entry([confirmed['submission']], ref)
    official = files.load(official_path) if official_path else None
    if official:
        history = files.read(VAL/official['history'], official['history_sha256'])
        events = [json.loads(line) for line in history.splitlines()]
        require(events[-1] == official['event'] and all(e['ref'] == ref for e in events), 'Score history differs')
        require(all(e.get('request_error') or all(e[k] == first[k] for k in ('date','description','url'))
                    for e in events), 'Notebook or date changed in scoring history')
        control = official['snapshot']['control']
        require(control['ref'] == report['control']['ref'] and control['status'] == 'COMPLETE' and
                float(control['public_score']) == report['control']['public_score'], 'Control score changed')
    entry = reconcile(first, official, ref)
    score, delta, action = decision(entry, report['control'])
    report.update(as_of_utc=official['snapshot']['utc'] if official else confirmed['utc'],
                  commit_status='COMPLETE', smoke=proof, submission_ref=ref, submission=entry,
                  preflight=intent['snapshot'], scoring_snapshot=official['snapshot'] if official else None,
                  kaggle_score=score, public_delta_vs_control=delta, decision=action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=int, help='Omit for a local evidence check only')
    parser.add_argument('--official', type=Path, help='Terminal score receipt from the submission monitor')
    args = parser.parse_args()
    if args.official and not args.ref:
        parser.error('--official requires --ref')
    files = Evidence()
    files.read(__file__)
    report = local_record(files)
    if args.ref:
        outcome(files, report, args.ref, args.official)
        stamp = submit.now().strftime('%Y%m%dT%H%M%SZ')
        path = VAL/f'v169_outcome_{args.ref}_{stamp}.json'
        submit.write(path, dict(report, evidence_sha256=files.files))
        print(report['decision'], report['kaggle_score'])
    print('Verified evidence files', len(files.files))


if __name__ == '__main__':
    main()
