"""Run packaged fusion on all reserved lists and compare with the control on identical signals."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_isomer_kernel import EVAL, EVAL_SHA, OUTPUT, build, read_model, replace_once
from scripts.evaluate_isomer_choice import VAL, compare, rank, rr, scaffold
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_iter17_tail import lower_ranks, reproduce
from scripts.score_isomer_lock import SPLIT_SHA, lock_queries
from scripts.score_isomer_spectra import DIR, DREAMS, META_SHA
from scripts.score_iter17_np import ROWS_SHA, SPEC_SHA, checked, digest, formula
from scripts.score_iter17_tail import BITS, CHECKSUM, CODE, FEATURES, MODELS, TAIL
from src.inference.isomer_choice import iso_order


def packaged_runner(folder, manifest, choice79=False):
    for name, sha in checked(TAIL/'hashes.json', CHECKSUM).items():
        if digest((MODELS/name).read_bytes()) != sha:
            raise ValueError(name)
    for path, sha in FEATURES.items():
        assert digest(path.read_bytes()) == sha
    meta = json.loads((folder/'kernel-metadata.json').read_bytes())
    nb = checked(folder/meta['code_file'], manifest['notebook_sha256'])
    src = ''.join(nb['cells'][40]['source'])
    assert digest(src.encode()) == manifest['cell_sha256'][39]
    src = src[src.index('import importlib.util'):src.index('def _run_neon17_cell39')]
    src = src.replace('weights_only=False', 'weights_only=True')
    for old in ('bs: int = 128', 'bs: int = 64', 'bs_g: int = 384', 'bs_m: int = 512'):
        src = src.replace(old, old.split('=')[0] + '= 16')
    # Capture the original order and the inputs at the choice point without changing arithmetic.
    anchor = '        assert int(order[0]) == 0, "KEEP1 violation!"'
    src = replace_once(src, anchor, anchor+'\n        observed[mid] = (order.tolist(), {n: model_scores[n][mid] for n in model_names})')
    if choice79:
        anchor = '            _iso_original = order'
        src = replace_once(src, anchor, anchor+'\n            captured[mid] = (_c8, _j4, fp_by_mol[mid][0], *_iso_by_mid[mid])')
    else:
        anchor = '                _iso_original = order'
        src = replace_once(src, anchor, anchor+'\n                captured[mid] = (_iso_names, _iso_x)')
    scope = dict(__name__='isomer_replay', observed={}, captured={})
    exec(compile(src, '<packaged isomer fusion>', 'exec'), scope)
    return scope['run_neon17_e160_12arch_fdb_fusion'], scope['observed'], scope['captured'], digest(src.encode())


def by_formula(rows):
    summary = {}
    for category in ('same', 'different', 'retained'):
        group = [r for r in rows if r['category']==category]
        pairs = [(rank(r,r['base']),rank(r,r['variant'])) for r in group]
        summary[category] = dict(n=len(group), rescues=sum(b!=1 and a==1 for b,a in pairs),
                                 damage=sum(b==1 and a!=1 for b,a in pairs),
                                 contribution=sum(rr(a)-rr(b) for b,a in pairs)/len(rows))
    return summary


def choice79_assets(work):
    from scripts.build_choice79_kernel import BUNDLE, check_bundle
    from scripts.score_isomer_spectra import MODULE_SHA, WEIGHTS_SHA
    import shutil
    import types
    mount = work/'input'
    for folder, files in [(DREAMS, {'dreamsfp_d2.pt':WEIGHTS_SHA,'dreams_model.py':MODULE_SHA}),
                          (BUNDLE, check_bundle())]:
        dest = mount/folder.name
        dest.mkdir(parents=True)
        for name, sha in files.items():
            if name=='dataset-metadata.json':
                continue
            shutil.copyfile(folder/name, dest/name)
            with (dest/name).open('rb') as f:
                import hashlib
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    module = types.ModuleType('choice79_reference')
    exec(compile((BUNDLE/'choice79.py').read_bytes(), 'choice79_reference', 'exec'), module.__dict__)
    return mount, module, module.Choice79(BUNDLE/'choice79.npz')


def run(folder, work, e160, choice79=False, cpu=False):
    import torch
    if not cpu and not torch.cuda.is_available():
        raise RuntimeError('Use venv_gpu')
    if cpu and (not choice79 or torch.cuda.is_available()):
        raise RuntimeError('CPU verification requires Choice79 and the CPU project environment')
    device = 'cpu' if cpu else 'cuda'
    if choice79:
        if cpu:
            from scripts.build_choice79_cpu import GPU_REPLAY, GPU_REPLAY_SHA, build as build79
            gpu = checked(GPU_REPLAY, GPU_REPLAY_SHA)
            gpu_csv = DIR/'choice79_replay/submission.csv'
            assert digest(gpu_csv.read_bytes())==gpu['output_sha256']
            gpu_answers = pd.read_csv(gpu_csv, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
        else:
            from scripts.build_choice79_kernel import build as build79
        torch.set_num_threads(3 if cpu else 1)
        manifest = build79(output=folder)
        reference = checked(VAL/'v168_offline_lock_20261214.json', 'ec7d25e05d634cb78e94c39eb79a6a72fafda738de328843d270bf5605acf064')
        reference_csv = DIR/'lock_replay/submission.csv'
        assert digest(reference_csv.read_bytes())=='3c08f016705e959aa87b8a317f56a271b4266e6ce79c6f18a525d23a008c541c'
        earlier = pd.read_csv(reference_csv, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
        if not cpu:
            assert digest(e160.read_bytes())==reference['e160_sha256']
    else:
        manifest = build(output=folder)
        weights, margin = read_model()
    infer, observed, captured, code_sha = packaged_runner(folder, manifest, choice79)
    ev = checked(EVAL, EVAL_SHA)
    agg = ev['fits']['d2_reserved']['weights']['aggregate_only']
    four = json.loads(e160.read_bytes())
    scorer = 'score_choice79_cpu.py' if cpu else 'score_isomer_lock.py'
    assert [four[k] for k in ('rows','spectra','split','metadata','script')] == [
        ROWS_SHA, SPEC_SHA, SPLIT_SHA, META_SHA, digest((ROOT/'scripts'/scorer).read_bytes())]
    if cpu:
        assert four['cuda_reference']==gpu['e160_sha256'] and four['device']=='cpu'
        assert not four['different_finite_mask']
    rows, specs = lock_queries()
    assert set(ev['fits']['d2_reserved']['test_keys']) == {r['truth_official_key14'] for r in rows}
    c2 = {}
    for tier in TIERS:
        decisions = []
        for r in rows:
            if r['tier'] != tier or r['mid'] not in four['mapping']:
                continue
            j = four['mapping'][r['mid']]
            assert four['slates'][j] == r['ordered_smiles'][:25]
            pick = challenger(four['slates'][j], r['ordered_official_keys'][:25], four['scores'][j])
            blind = all(s.adduct not in COVERED for s in specs[r['raw_truth_key14']])
            decisions.append(dict(mid=r['mid'], pick=pick, blind=blind))
        c2.update(moves(decisions, True))
    work.mkdir(parents=True, exist_ok=False)
    candidates, measurements, protected, checks = [], [], [], []
    shield = {}
    channels = {name:{} for name in ('v10','v9','cp','v11')}
    for i, r in enumerate(rows):
        top = r['ordered_smiles'][:25]
        uid, mid = f'case{i}', r['mid']
        pre = list(range(len(top)))
        if mid in c2:
            pre.insert(0, pre.pop(c2[mid]))
            protected.append(dict(mid=uid))
        check = dict(tier=r['tier'], top=top, old=r['baseline_rank'], pre=pre, uid=uid, c2=mid in c2,
                     q=dict(scaffold=scaffold(r['truth_smiles']), stable=not r['raw_identity_changed']))
        checks.append(check)
        if not top:
            continue
        candidates.append(dict(molecule_id=uid, smiles=';'.join(top[j] for j in pre)))
        shield[uid] = float(r['d_max'])
        measurements.extend(dict(molecule_id=uid, **vars(s)) for s in specs[r['raw_truth_key14']])
        if mid in four['mapping']:
            j = four['mapping'][mid]
            raw = four['scores'][j]
            check['jn'] = [raw[k] for k in pre]
            for col, bank in enumerate(channels.values()):
                bank[uid] = {s:v[col] for s, v in zip(top, raw, strict=True) if v[col] is not None}
    (work/'c2a_real_audit.json').write_text(json.dumps(dict(fired=protected, written=len(protected),
                                                            fallback_unchanged=False)), encoding='utf8')
    sub, test = work/'submission.csv', work/'spectra.parquet'
    pd.DataFrame(candidates).to_csv(sub, index=False)
    pd.DataFrame(measurements).to_parquet(test, index=False)
    assets = DREAMS
    if choice79 and not cpu:
        assert digest(sub.read_bytes())==digest((DIR/'lock_replay/submission_pre_neon17.csv').read_bytes())
    if choice79:
        assets, module, model = choice79_assets(work)
    print('Reserved rows',len(checks),'nonempty',len(candidates),'C2a locks',len(protected),flush=True)
    audit = infer(work, sub, jn4_cache=channels, test_parquet=test, assets_root=assets, device=device,
                  models_dir_override=MODELS, lib_shield_override=shield, fp_bits_override=BITS,
                  v2_pool_override=work, casmi_code_override=CODE)
    assert audit['status']=='written' and audit['all_eight_self_ok'] and audit['isomer_choice']['status']=='ready'
    assert audit['device']==device
    assert audit['isomer_choice']['active'] == len(captured) > 0 and audit['n_active']==len(observed)
    answers = pd.read_csv(sub, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    assert len(answers)==len(candidates)
    errors = []
    for c in checks:
        uid, top, pre = c['uid'], c['top'], c['pre']
        local = [top[i] for i in pre]
        order = list(range(len(top)))
        if uid in observed:
            original, signals = observed[uid]
            sig, _ = reproduce(signals, c['jn'])
            order = lower_ranks(order, sig)
            assert original == order
        expected, simple = order, order
        if uid in captured:
            assert not c['c2'] and shield[uid] < .8
            if choice79:
                import numpy as np
                eight, four_values, fps, raw, merged, tags = captured[uid]
                np.testing.assert_array_equal(eight, np.column_stack([signals[n] for n in module.EIGHT_NAMES]))
                np.testing.assert_array_equal(four_values, np.asarray(c['jn'], dtype=np.float32))
                expected = module.choice79_list(model, local, eight, four_values, fps, raw, merged, tags)
            else:
                same = [formula(s)==formula(local[0]) for s in local]
                names, x = captured[uid]
                expected = iso_order(x, names, weights, same, order, margin)
                simple = iso_order(x, names, agg, same, order, margin)
        out = [local.index(s) for s in answers[uid].split(';')] if top else []
        if out != expected:
            errors.append(uid)
        assert sorted(out) == list(range(len(top)))
        assert not c['c2'] or out[0]==0
        assert uid in observed or out==order
        if choice79:
            simple = [local.index(s) for s in earlier[uid].split(';')] if top else []
            assert sorted(simple)==list(range(len(top)))
            if cpu:
                gpu_order = [top.index(s) for s in gpu_answers[uid].split(';')] if top else []
                assert sorted(gpu_order)==list(range(len(top)))
                c['gpu'] = gpu_order
            c['category'] = ('retained' if not out or out[0]==0 else
                             'same' if formula(local[out[0]])==formula(local[0]) else 'different')
        else:
            assert not out or formula(local[out[0]]) == formula(local[0])
        c.update(eligible=uid in captured, base=[pre[j] for j in order], variant=[pre[j] for j in out],
                 aggregate=[pre[j] for j in simple])
    assert not errors and sum(bool(c['base']) and c['base'][0]!=c['variant'][0] for c in checks)==audit['r1_moved']
    report = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='Energy-aware v162 local proxy on 125 reserved identities',
                  change='Packaged first-choice cell, frozen fit on 285 stable D2 queries', manifest=manifest,
                  limits=['Earlier project experiments used this cohort. Public checkpoint exposure remains partially unknown.',
                          'Preselected local lists and proxy C2a coverage. The local replay uses reduced batches and weight-only loads.',
                          'The same 125 queries contribute to all three tiers. No inference about hidden coverage.'],
                  audit=audit, mismatched_orders=errors, rows_including_empty=len(checks), post_c2_expected=len(protected),
                  kernel_version=None, submission_ref=None, kaggle_score=None, evaluation_sha256=EVAL_SHA,
                  e160_sha256=digest(e160.read_bytes()), verifier=digest(Path(__file__).read_bytes()),
                  instrumented_runtime=code_sha, peak_mib=None if cpu else torch.cuda.max_memory_allocated()/2**20, tiers={})
    if cpu:
        report['cpu_vs_gpu'] = dict(gpu_replay_sha256=GPU_REPLAY_SHA,
            different_lists=sum(c['variant']!=c['gpu'] for c in checks),
            different_firsts=sum(c['variant'][:1]!=c['gpu'][:1] for c in checks),
            different_top5=sum(c['variant'][:5]!=c['gpu'][:5] for c in checks),
            e160={k:four[k] for k in ('median_abs_diff','max_abs_diff','elapsed','torch_version')})
        print('CPU vs GPU',report['cpu_vs_gpu'],flush=True)
        report['limits'].append('Local CPU replay starts at the cached candidate lists. Kaggle runtime and earlier retrieval stages require a remote run.')
    if choice79:
        assert audit['isomer_choice']['cross_formula']==sum(c['category']=='different' for c in checks)
        assert audit['isomer_choice']['locked']==len(protected) and audit['n_jn4_full4']==len(observed)
        report.update(change='Packaged Choice79 with polarity-merged DreamsFP and energy groups, 285 D2 training queries',
                      export_sha256=manifest['evaluation_sha256'], comparator_csv_sha256=digest(reference_csv.read_bytes()),
                      output_sha256=digest(sub.read_bytes()))
    for tier in TIERS:
        subset = [r for r in checks if r['tier']==tier]
        assert len(subset) == 125
        full = compare(subset,'base','variant')
        stable = compare([r for r in subset if r['q']['stable']], 'base','variant')
        simpler = compare(subset, 'base','aggregate')
        if choice79:
            original = reference['tiers'][tier]['full']
            assert abs(simpler['variant']['MRR@25']-original['variant']['MRR@25'])<1e-10
            report['tiers'][tier] = dict(full=full, stable=stable, formula_changes=by_formula(subset),
                                         vs_v168=compare(subset,'aggregate','variant'))
            if cpu:
                report['tiers'][tier]['vs_gpu'] = compare(subset,'gpu','variant')
        else:
            report['tiers'][tier] = dict(full=full, stable=stable, aggregate_only=simpler)
        print(tier, 'full',full['delta_MRR@25'],'stable',stable['delta_MRR@25'], 'v168' if choice79 else 'aggregate',simpler['delta_MRR@25'],
              'rescues/damage',full['rescues_total'],full['rank1_damage'], flush=True)
    passed = all(report['tiers'][t][k]['delta_MRR@25'] >= (0 if t=='D1' else 1e-8) for t in TIERS for k in ['full','stable'])
    report['decision'] = 'KEEP for Kaggle' if passed else 'REJECT for deployment'
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--choice79', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--work', type=Path)
    p.add_argument('--kernel', type=Path)
    p.add_argument('--e160', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.cpu:
        if not args.choice79:
            p.error('--cpu requires --choice79')
        from scripts.build_choice79_cpu import OUTPUT as CPU_FOLDER
        args.kernel = args.kernel or CPU_FOLDER
        args.e160 = args.e160 or DIR/'lock_e160_cpu.json'
        args.work = args.work or DIR/'choice79_cpu_replay'
        args.output = args.output or VAL/'v169_cpu_offline_lock_20261214.json'
    elif args.choice79:
        from scripts.build_choice79_kernel import OUTPUT as DEFAULT79
        args.kernel = args.kernel or DEFAULT79
    args.e160 = args.e160 or DIR/'lock_e160.json'
    args.kernel = args.kernel or OUTPUT
    args.work = args.work or DIR/('choice79_replay' if args.choice79 else 'lock_replay')
    args.output = args.output or VAL/(('v169' if args.choice79 else 'v168')+'_offline_lock_20261214.json')
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args.kernel, args.work, args.e160, args.choice79, args.cpu)
    payload = json.dumps(result, indent=2, allow_nan=False).encode()
    with args.output.open('xb') as f:
        f.write(payload)
    print(result['decision'], digest(payload))
