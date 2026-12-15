"""Download and validate the private Choice79 CPU v2 smoke run. No submission side effects."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_choice79_cpu import BOUNDED_OUTPUT, GPU_REPLAY, GPU_REPLAY_SHA, KERNEL, build
from scripts.build_choice79_kernel import DATASET, check_bundle
from scripts.score_iter17_np import checked, digest

VAL = ROOT / 'artifacts/validation'
PUSH = VAL / 'v169_cpu_v2_push_20261214T180646Z.json'
PUSH_SHA = '347f7e890da1d252a275f2117bf720092f0445026b3da7780a2ad535b6125a19'
REMOTE = VAL / 'v169_cpu_v2_remote_20261214T180727Z.json'
REMOTE_SHA = '211e13ad6b3d8aae551813069d135efac218d2ba0f4bf7c21fd8680dfdced7de'
CPU = VAL / 'v169_cpu_offline_lock_20261214.json'
CPU_SHA = '63263536a0910a1489a5f9e3af47084869e7276a27ad53af2757ef5b6bd2fadf'
CONTROL = ROOT / 'artifacts/v162_commit_20261214/submission.csv'
CONTROL_SHA = '02d821754b4abfb69f2820c898d1e36b9f87fea8c13a4c6310beb74295ad050e'
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
VERSION = 2
OUTPUTS = ('submission.csv', '000-v66ag-proof.json', 'v169_commit.json', 'v169_integrity.json',
           'execution_receipt.json', 'v43_execution_receipt.json', 'c2a_real_audit.json',
           'e160_0524_strat_k1_6p_h1n1_audit.json', 'ice_work/ice_out.json.meta.json',
           'gl_work/gl_out.json.meta.json', 'cpu_forward_plan.json', 'e004_verification.json',
           'n1_work/n1_out.json.meta.json')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def local_proof():
    push = checked(PUSH, PUSH_SHA)
    cpu = checked(CPU, CPU_SHA)
    gpu = checked(GPU_REPLAY, GPU_REPLAY_SHA)
    manifest = build(bounded=True)
    remote = checked(REMOTE, REMOTE_SHA)
    workload = checked(VAL/'v169_cpu_planner_20261214.json', push['workload_sha256'])
    require(push['kernel'] == KERNEL and push['response']['versionNumber'] == VERSION
            and not push['response']['error'], 'Push receipt differs')
    require(manifest == push['manifest'] and push['cpu_replay_sha256'] == CPU_SHA and
            push['assets'] == check_bundle() and push['competition'] == COMP, 'Build, assets or push differ')
    require(remote['version'] == VERSION and remote['push_sha256'] == PUSH_SHA and
            remote['notebook_sha256'] == manifest['notebook_sha256'] and remote['same_bytes'] and
            all(remote['same_sources'].values()), 'Remote pull differs')
    require(workload['planner_sha256'] == manifest['planner_sha256'] and workload['cpu_replay'] == CPU_SHA,
            'Workload test does not match the deployed planner')
    require(build() == cpu['manifest'], 'Replayed source changed')
    original, revised = cpu['manifest']['cell_sha256'], manifest['cell_sha256']
    require([i for i,(a,b) in enumerate(zip(original,revised,strict=True)) if a != b] == [5,35],
            'Changes beyond the two forward-model stages')
    require(cpu['instrumented_runtime'] == gpu['instrumented_runtime'], 'Ranking implementation differs')
    for run in (cpu, gpu):
        require(run['decision'] == 'KEEP for Kaggle' and not run['mismatched_orders'], 'Local replay failed')
        require(run['rows_including_empty'] == 375 and run['audit']['all_eight_self_ok']
                and run['audit']['n_jn4_full4'] == run['audit']['n_active'] == 256, 'Local scorer coverage')
    return push, cpu


def current_version(api, push):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = KERNEL.split('/')
    with api.build_kaggle_client() as client:
        info = client.kernels.kernels_api_client.get_kernel(request)
    m = info.metadata
    local = json.loads((BOUNDED_OUTPUT/'kernel-metadata.json').read_bytes())
    require(m.ref == KERNEL and m.current_version_number == VERSION and m.id == push['response']['kernelId'],
            'Remote kernel/version changed')
    require(m.is_private and not m.enable_gpu and not m.enable_tpu and not m.enable_internet,
            'Remote execution settings changed')
    require(digest(info.blob.source.encode()) == push['manifest']['notebook_sha256'], 'Remote source differs')
    for key in ('dataset', 'competition', 'model', 'kernel'):
        require(sorted(getattr(m, key + '_data_sources') or []) == sorted(local[key + '_sources']),
                f'{key} mounts changed')
    private = [(x.is_private, x.current_version_number) for x in api.dataset_list(mine=True, search='choice79')
               if x.ref == DATASET]
    require(private == [(True, 1)] and str(api.dataset_status(DATASET)) == 'ready', 'Model dataset changed')
    return dict(kernel=KERNEL, version=VERSION, id=m.id, private=m.is_private, notebook_sha256=digest(info.blob.source.encode()),
                mount_count=len(m.dataset_data_sources), internet=m.enable_internet, image=m.docker_image)


def read_rows(path):
    with path.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ['molecule_id', 'smiles'], 'Unexpected submission header')
        rows = {}
        for row in reader:
            key = row['molecule_id']
            require(None not in row and key and key not in rows and row['smiles'], 'Missing or duplicate row')
            guesses = row['smiles'].split(';')
            require(1 <= len(guesses) <= 25 and len(set(guesses)) == len(guesses) and all(s.strip() for s in guesses),
                    'Malformed candidate list')
            rows[key] = guesses
    return rows


def check_models(st, cpu, assets):
    require(st['status'] == 'written' and st['device'] == 'cpu' and st['all_eight_self_ok'] is True
            and st['models_used'] == cpu['audit']['models_used'], 'Missing or changed upstream neural model')
    require(st['n_jn4_full4'] == st['n_jn4_used'] == 4 and not st['fp_stats']['rdkit_fail']
            and not st['graph_fail'], 'Missing evidence in four-molecule self-test')
    choice = st['isomer_choice']
    require(choice['status'] == 'ready' and choice['active'] == 4 and choice['dream_spectra'] > 0
            and choice['merged'] > 0, 'Choice79 did not run on all four test cases')
    require(choice['source_sha256'] == assets['choice79.py'] and choice['model_sha256'] == assets['choice79.npz'],
            'Different Choice79 bundle')


def check_forward(meta):
    require(meta['status'] == 'ok' and meta['device'] == 'cpu' and meta['rdkit'] == '2025.03.6',
            'Forward model failed, reached budget or used the wrong environment')
    require(meta['errors'] == [] and meta['n_pred_fail'] == 0 and not meta.get('n_feat_fail')
            and meta['n_bad_smiles'] == 0,
            'Forward model errors')
    require(meta['n_mols_scored'] == meta['n_mols_covered'] > 0 and meta['n_scored'] > 0,
            'Partial forward scores')


def check_plan(plan, meta, limit):
    require(plan['limit'] == limit and plan['reduced_lists'] == 0 and
            0 < meta['n_pred'] <= plan['planned'] == plan['requested'] <= limit,
            'Unexpected smoke workload or trimmed prediction lists')


def check_proxy(meta):
    require(meta['status'] == 'ok' and meta['device'] == 'cpu' and meta['rdkit'] == '2025.03.6'
            and meta['fake'] is False and meta['errors'] == [] and meta['n_pred_fail'] == 0
            and meta['n_feat_fail'] == 0 and meta['n_bad_smiles'] == 0
            and meta['n_mols_done'] == meta['n_mols'] > 0 and meta['n_pred'] > 0,
            'Incomplete proxy inference')


def verify(folder, cpu):
    manifest = checked(PUSH, PUSH_SHA)['manifest']
    downloaded = json.loads((folder/'download-receipt.json').read_bytes())
    require(downloaded['kernel'] == KERNEL and downloaded['requested_version_reference'] == VERSION, 'Wrong download')
    hashes = {f: digest((folder/f).read_bytes()) for f in OUTPUTS}
    require({r['file']:r['sha256'] for r in downloaded['downloaded']} == hashes, 'Downloaded files changed')
    require(digest(CONTROL.read_bytes()) == CONTROL_SHA, 'Visible v162 control changed')
    control, rows = read_rows(CONTROL), read_rows(folder/'submission.csv')
    require(list(control) == list(rows) and len(rows) == 400, 'Visible sample IDs or order differ')
    full = {mid for mid, guesses in rows.items() if len(guesses) == 25}
    require(full == set(sorted(control)[:12]) and Counter(map(len, rows.values())) == {1:388,25:12}
            and all(rows[mid] == ['CCO'] for mid in rows.keys()-full), 'Smoke coverage differs')
    reports = {name: json.loads((folder/name).read_bytes()) for name in OUTPUTS if name.endswith('.json')}
    integrity = reports['v169_integrity.json']
    proof = reports['000-v66ag-proof.json']
    require(integrity['source_digest'] == manifest['code_sha256'] and not integrity['rerun'], 'Wrong source or mode')
    require(integrity['sha256'] == proof['sha256'] == hashes['submission.csv'] and
            integrity['rows'] == proof['rows'] == len(rows) and integrity['analog_rows'] == proof['analog_rows'] > 0,
            'CSV or analog proof invalid')
    run = reports['execution_receipt.json']
    require(run['source_sha256'] == manifest['nested_sha256'] and not run['is_full_run'] and run['processed_molecules'] == 12
            and run['candidate_promotion_fix'] and run['mode'] == 'submission' and run['source_adaptations'] == [],
            'Nested pipeline mismatch')
    summary = reports['v43_execution_receipt.json']
    require(not summary['scoring_rerun'] and summary['main_errors'] == 0 and summary['rdkit'] == '2026.03.3' and
            summary['engine2_nonempty'] == summary['pubchem_nonempty'] == 12 and set(summary['processed_ids']) == full,
            'Incomplete retrieval or unexpected metric version')
    audit = reports['e004_verification.json']
    require(audit['stages'] == summary['stages'] and audit['base_errors'] == 0 and
            audit['base_nonempty'] == 12 and set(audit['processed_ids']) == full, 'Inconsistent first-pass evidence')
    e = reports['e160_0524_strat_k1_6p_h1n1_audit.json']
    require(e['status'] == 'applied' and e['errors'] == 0 and not e['is_rerun']
            and all(e['n_'+key+'_scored'] == 12 for key in ('v10','v9','cp','v11'))
            and e['n_pos_fused'] == 11 and e['n_neg_fused'] == 1 and e['n_5p_r1_moved'] == 0
            and e['n_ice_scored'] == e['n_gl_scored'] == 11 and all(e[k] == v for k,v in integrity['e160'].items()),
            'e160 scoring incomplete')
    forward = {}
    for i,stage in enumerate(('ice','gl')):
        # e160 reuses the output directories. Read the first-pass reports from the nested receipt.
        first = summary['stages'][stage]
        second = reports[f'{stage}_work/{stage}_out.json.meta.json']
        check_forward(first)
        check_forward(second)
        require(first['n_mols_scored'] == second['n_mols_scored'] == 11, 'Unexpected forward coverage')
        check_plan(reports['cpu_forward_plan.json'][stage], first, manifest['forward_limits']['first'][i])
        check_plan(e['cpu_'+stage], second, manifest['forward_limits']['e160'][i])
        forward[stage] = {k: [first[k], second[k]] for k in ('n_mols_scored','n_scored','n_pred','seconds')}
    c2 = reports['c2a_real_audit.json']
    require(c2['arm'] == 'a' and not c2['rerun'] and c2['written'] == c2['changed'] == 0 and not c2['fired'] and
            all(e[k] == v for k,v in c2['e160'].items()), 'Unexpected C2a intervention in visible smoke')
    proxy = reports['n1_work/n1_out.json.meta.json']
    check_proxy(proxy)
    st = reports['v169_commit.json']['commit_selftest']
    check_models(st, cpu, check_bundle())
    return dict(files=hashes, integrity=integrity, selftest=st, forward=forward, proxy_predictions=proxy['n_pred'],
                processed=len(full), placeholders=len(rows)-len(full),
                changed_firsts_vs_visible_control=sum(rows[k][0] != control[k][0] for k in rows),
                changed_lists_vs_visible_control=sum(rows[k] != control[k] for k in rows),
                pipeline_seconds=summary['elapsed_seconds'], e160_seconds=e['elapsed_s'],
                scope='Visible commit with a separate four-list model self-test. Full runtime and scoring remain unobserved.')


def main():
    import re
    from kaggle.api.kaggle_api_extended import KaggleApi
    from scripts.fetch_kaggle_kernel_evidence import fetch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, help='Recheck an existing output download')
    args = parser.parse_args()
    push, cpu = local_proof()
    api = KaggleApi()
    api.authenticate()
    remote = current_version(api, push)
    status = api.kernels_status(KERNEL)
    print('Remote execution', status.status.name, str(status.failure_message or '')[:250], flush=True)
    if status.status.name != 'COMPLETE':
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder = args.evidence.resolve() if args.evidence else ROOT/'artifacts'/('v169_cpu_commit_'+stamp)
    if not args.evidence:
        fetch(KERNEL, VERSION, folder, r'^(?:'+'|'.join(map(re.escape, OUTPUTS))+r')$')
    result = verify(folder, cpu)
    require(current_version(api, push) == remote and api.kernels_status(KERNEL).status.name == 'COMPLETE',
            'Version changed during output validation')
    result.update(utc=datetime.now(timezone.utc).isoformat(), kernel=KERNEL, version=VERSION, remote=remote,
                  cpu_replay_sha256=CPU_SHA, push_sha256=PUSH_SHA, pull_sha256=REMOTE_SHA,
                  verified=True, folder=folder.relative_to(ROOT).as_posix(),
                  verifier_sha256=digest(Path(__file__).read_bytes()), submission_ref=None, kaggle_score=None)
    out = VAL / ('v169_cpu_verified_'+stamp+'.json')
    with out.open('x', encoding='utf8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print('Verified', out, result['selftest']['isomer_choice'], flush=True)


if __name__ == '__main__':
    main()
