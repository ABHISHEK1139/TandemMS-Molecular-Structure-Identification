"""Paired sensitivity to the late forward limits on fixed reserved top-25 lists."""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_isomer_kernel import (BITS, CODE, MODELS, TIERS, choice79_assets, compare,
                                         packaged_runner, rank, scaffold)
from scripts.verify_choice79_commit import BOUNDED_OUTPUT, CPU, CPU_SHA, PUSH, PUSH_SHA, VAL
from scripts.score_choice79_forward import (FOUR, FOUR_SHA, PACKAGES, WORK, checked, digest, formula,
                                           forward_plan, lock_queries, packages, runner_inputs, source,
                                           supplementary, validate_scores)

ARMS = ('full', 'bounded')
CHANNELS = ('v10', 'v9', 'cp', 'v11')


def masked(items, scores, limit):
    kept, plan = forward_plan(items, limit)
    selected = {it['mid']: it['cands'] for it in kept}
    assert len(selected) == len(kept) and len({it['mid'] for it in items}) == len(items)
    masked_scores = {}
    for it in items:
        uid = it['mid']
        assert scores[uid].keys() == set(it['cands'])
        masked_scores[uid] = {s: scores[uid][s] for s in selected.get(uid, ())}
    def counts(data):
        available = [sum(v is not None for v in data[it['mid']].values()) for it in items]
        return dict(scores=sum(available), lists=sum(n > 0 for n in available), single=sum(n == 1 for n in available))
    return masked_scores, dict(plan, input_lists=len(items), before=counts(scores), after=counts(masked_scores))


def load_scores(work, rows, spectra):
    packages()
    four = checked(FOUR, FOUR_SHA)
    assert four['device'] == 'cpu' and checked(CPU, CPU_SHA)['e160_sha256'] == FOUR_SHA
    extra_path = work/'supplementary_cpu.json'
    extra = json.loads(extra_path.read_bytes())
    assert extra['four'] == FOUR_SHA and extra['inference'] == four['inference'] and extra['device'] == 'cpu'
    assert all(extra[k] == v for k, v in supplementary(rows, four).items())
    meta, inputs, scores = {}, {m:{} for m in PACKAGES}, {m:{} for m in PACKAGES}
    for name, folder, batch in [('initial', work, four), ('supplementary', work/'supplementary', extra)]:
        items, h1n1 = runner_inputs(rows, spectra, batch)
        summary = meta[name] = dict(lists=len(batch['slates']), h1n1=h1n1)
        for model, group in items.items():
            directory = folder/model
            paths = [directory/(model + suffix) for suffix in ('_in.json', '_out.json', '_out.json.meta.json')]
            assert json.loads(paths[0].read_bytes()) == group
            result, audit = validate_scores(directory, model, group)
            assert audit['n_pred_fail'] == audit['n_bad_smiles'] == audit.get('n_feat_fail', 0) == 0
            assert scores[model].keys().isdisjoint(result)
            assert all((v is not None) == bool(it['spectra']) for it in group for v in result[it['mid']].values())
            scores[model].update(result)
            inputs[model].update({it['mid']:it for it in group})
            summary[model] = dict(metadata={k:v for k,v in audit.items() if k != 'log_tail'},
                                  hashes={p.name:digest(p.read_bytes()) for p in paths})
    for field in ('mapping','slates','scores'):
        assert four[field].keys().isdisjoint(extra[field])
        four[field].update(extra[field])
    four['mapping'].update(extra['reuse'])
    assert four['slates'].keys() == four['scores'].keys() and inputs['gl'].keys() == inputs['ice'].keys()
    assert set(four['mapping']) == {r['mid'] for r in rows if len(r['ordered_smiles']) >= 2}
    meta.update(extra_cpu_sha256=digest(extra_path.read_bytes()), extra_cpu_seconds=extra['elapsed'],
                extra_cpu_script=extra['script'], distinct_lists=len(four['slates']), same_formula_lists=len(inputs['ice']))
    return four, inputs, scores, meta


def frozen_logic(manifest):
    from artifacts.ref_datasets.glacier import gl_fuse
    meta = json.loads((BOUNDED_OUTPUT/'kernel-metadata.json').read_bytes())
    nb = checked(BOUNDED_OUTPUT/meta['code_file'], manifest['notebook_sha256'])
    c2 = [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'][38]
    assert digest(c2.encode()) == manifest['cell_sha256'][38]
    assert digest(inspect.getsource(forward_plan).encode()) == manifest['planner_sha256']
    scope = {'_gl_fuse':gl_fuse}
    exec(compile(c2[:c2.index('def _c2_layer20')], '<pinned C2a>', 'exec'), scope)
    assert scope['C2_ARM'] == 'a' and scope['C2_CAP'] == 15
    # The source digest is checked by source(). Run the exact KEEP1 block.
    block = textwrap.dedent('\n'.join(source()[800:825]))
    args = '_mid, _cands, _fms_by_mid, _audit, _ice_out, _gl_out, _v10_out, _v9_out, _cp_out, _v11_out'
    body = 'def late('+args+'):\n'+textwrap.indent(block, '    ')+'\n    return _reord'
    exec(compile(body, '<pinned e160 step 6>', 'exec'), scope)
    scope['formula'], scope['key'] = scope['_c2_chem']()
    return scope


def tier_inputs(group, four, inputs, scores, manifest, logic):
    assert len(group) == len({r['truth_official_key14'] for r in group}) == 125
    ordered = {f'q{i}':r for i,r in enumerate(group)}
    lookup = {mid:four['mapping'].get(r['mid']) for mid,r in ordered.items()}
    top = {mid:r['ordered_smiles'][:25] for mid,r in ordered.items()}
    library = {mid:float(r['d_max']) for mid,r in ordered.items()}
    formulas = {mid:list(map(formula, candidates)) for mid,candidates in top.items()}
    state = {'_'+name+'_out':{} for name in CHANNELS}
    for mid, uid in lookup.items():
        if uid is None:
            assert len(top[mid]) < 2
            continue
        assert four['slates'][uid] == top[mid]
        for j, bank in enumerate(state.values()):
            bank[mid] = {s:vec[j] for s,vec in zip(top[mid], four['scores'][uid], strict=True) if vec[j] is not None}
            assert len(bank[mid]) == len(top[mid])
    states = {arm:dict(state) for arm in ARMS}
    audit = {}
    for model, limit in zip(('ice','gl'), manifest['forward_limits']['e160'], strict=True):
        keys = [k for k in lookup.values() if k in inputs[model]]
        batch = [inputs[model][k] for k in keys]
        trimmed, audit[model] = masked(batch, scores[model], limit*len(group)//400)
        for arm, values in [('full',scores[model]),('bounded',trimmed)]:
            states[arm]['_'+model+'_out'] = {mid:values[uid] for mid,uid in lookup.items() if uid in inputs[model]}
    pairs = {mid:dict(row=r, top=top[mid], old=r['baseline_rank'], q=dict(scaffold=scaffold(r['truth_smiles'])),
                      eligible=lookup[mid] in inputs['ice'], tier=r['tier'], channels={n:state['_'+n+'_out'].get(mid,{})
                                                                                     for n in CHANNELS})
             for mid,r in ordered.items()}
    for arm, data in states.items():
        counts, fused = Counter(), {}
        for mid, entry in pairs.items():
            slate = top[mid]
            if entry['eligible']:
                slate = logic['late'](mid, slate, formulas, counts, **data)
            assert slate[:1] == top[mid][:1] and sorted(slate) == sorted(top[mid])
            fused[mid] = slate
            entry[arm+'_late'] = [top[mid].index(s) for s in slate]
        chosen, stats = logic['_c2_neural']('a', fused, data, library, logic['C2_LIB_GUARD'],
                                             logic['formula'], logic['key'], float('inf'))
        locks = {e['mid']:e for e in chosen[:logic['C2_CAP']]}
        for mid, slate in fused.items():
            if mid in locks:
                candidate = locks[mid]['chal']
                assert candidate in slate[1:] and locks[mid]['lead'] == slate[0]
                slate = [candidate] + [s for s in slate if s != candidate]
            pairs[mid][arm+'_locked'] = mid in locks
            pairs[mid][arm+'_pre'] = [top[mid].index(s) for s in slate]
        audit[arm] = dict(fusion=dict(counts), c2a=dict(stats), locked=len(locks))
    return list(pairs.values()), audit


def replay(pairs, spectra, manifest, path):
    import pandas as pd
    import torch
    if torch.cuda.is_available():
        raise ValueError('Use the CPU interpreter for the final ranker')
    torch.set_num_threads(3)
    infer, observed, captured, sha = packaged_runner(BOUNDED_OUTPUT, manifest, True)
    assert sha == checked(CPU, CPU_SHA)['instrumented_runtime']
    candidates, measurements, protected, shield = [], [], [], {}
    channels = {name:{} for name in CHANNELS}
    for i, entry in enumerate(pairs):
        seen = {}
        for arm in ARMS:
            pre = entry[arm+'_pre']
            key = tuple(pre), entry[arm+'_locked']
            # Identical inputs share inference so batch noise cannot create a difference.
            uid = entry[arm+'_id'] = seen.setdefault(key, f'case{i}_{arm}')
            if not pre or uid in shield:
                continue
            r = entry['row']
            candidates.append(dict(molecule_id=uid, smiles=';'.join(entry['top'][k] for k in pre)))
            shield[uid] = float(r['d_max'])
            if key[1]:
                protected.append(dict(mid=uid))
            measurements.extend(dict(molecule_id=uid, **vars(s)) for s in spectra[r['raw_truth_key14']])
            for name, bank in channels.items():
                bank[uid] = entry['channels'][name]
    path.mkdir(exist_ok=False, parents=True)
    (path/'c2a_real_audit.json').write_text(json.dumps(dict(fired=protected, written=len(protected),
                                                          fallback_unchanged=False)), encoding='utf8')
    sub, test = path/'submission.csv', path/'spectra.parquet'
    pd.DataFrame(candidates).to_csv(sub,index=False)
    pd.DataFrame(measurements).to_parquet(test,index=False)
    mount, module, model = choice79_assets(path)
    print('CPU replay', len(candidates), 'distinct paired inputs', len(protected), 'C2a locks', flush=True)
    audit = infer(path, sub, jn4_cache=channels, test_parquet=test, assets_root=mount, device='cpu',
                  models_dir_override=MODELS, lib_shield_override=shield, fp_bits_override=BITS,
                  v2_pool_override=path, casmi_code_override=CODE)
    assert audit['status'] == 'written' and audit['all_eight_self_ok'] and audit['device'] == 'cpu'
    assert audit['n_active'] == audit['n_jn4_full4'] == audit['n_jn4_used'] == len(observed) > 0 and not audit['graph_fail']
    assert audit['isomer_choice']['status'] == 'ready' and audit['isomer_choice']['active'] == len(captured) > 0
    assert audit['isomer_choice']['locked'] == len(protected) and not audit['fp_stats']['rdkit_fail']
    answers = pd.read_csv(sub, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
    assert len(answers) == len(candidates)
    for entry in pairs:
        for arm in ARMS:
            uid, pre = entry[arm+'_id'], entry[arm+'_pre']
            local = [entry['top'][i] for i in pre]
            assert (uid in observed) == (len(pre) >= 3 and shield[uid] < .8)
            assert (uid in captured) == (uid in observed and not entry[arm+'_locked'])
            control = observed[uid][0] if uid in observed else list(range(len(pre)))
            expected = module.choice79_list(model, local, *captured[uid]) if uid in captured else control
            actual = [local.index(s) for s in answers[uid].split(';')] if pre else []
            assert sorted(actual) == list(range(len(pre))) and actual == list(expected)
            assert not entry[arm+'_locked'] or actual[0] == 0
            entry[arm+'_control'] = [pre[i] for i in control]
            entry[arm] = [pre[i] for i in actual]
            entry[arm+'_active'] = uid in captured
    return dict(audit=audit, runtime_sha256=sha, before_sha256=digest((path/'submission_pre_neon17.csv').read_bytes()),
                after_sha256=digest(sub.read_bytes()), mismatched_orders=0)


def summarize(pairs):
    comparisons = {}
    for name, before, after in [('late','full_late','bounded_late'), ('after_locks','full_pre','bounded_pre'),
                                ('control','full_control','bounded_control'), ('choice79','full','bounded'),
                                ('full_gain','full_control','full'), ('bounded_gain','bounded_control','bounded')]:
        active = after+'_active' if name.endswith('_gain') else 'eligible'
        metrics = compare(pairs, before, after, eligible=active)
        metrics['top5_changes'] = sum(p[before][:5] != p[after][:5] for p in pairs)
        metrics['damage_to_ranks'] = dict(Counter(rank(p,p[after]) for p in pairs if rank(p,p[before]) == 1
                                                and rank(p,p[after]) != 1))
        comparisons[name] = metrics
    comparisons['changed_locks'] = sum(p['full_locked'] != p['bounded_locked'] for p in pairs)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=WORK)
    parser.add_argument('--work', type=Path, default=WORK/'paired')
    parser.add_argument('--output', type=Path, default=VAL/'v169_forward_sensitivity_20261214.json')
    args = parser.parse_args()
    if args.output.exists() or args.work.exists():
        raise FileExistsError('Use fresh paths for the replay and evidence')
    rows, spectra = lock_queries()
    manifest = checked(PUSH, PUSH_SHA)['manifest']
    four, inputs, scores, evidence = load_scores(args.inputs, rows, spectra)
    logic = frozen_logic(manifest)
    groups, plans = {}, {}
    for tier in TIERS:
        groups[tier], plans[tier] = tier_inputs([r for r in rows if r['tier']==tier], four, inputs, scores, manifest, logic)
        print(tier, plans[tier], flush=True)
    proof = replay([p for g in groups.values() for p in g], spectra, manifest, args.work)
    metrics = {tier:summarize(group) for tier,group in groups.items()}
    report = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='Full auxiliary scores on cached reserved lists',
                  change='Mask late e160 scores using v2 limits scaled by 125/400 per tier, then replay C2a and Choice79',
                  split_sha256=four['split'], e160_sha256=FOUR_SHA, cpu_sha256=CPU_SHA, push_sha256=PUSH_SHA,
                  source_sha256=digest(Path(__file__).read_bytes()), packages=PACKAGES, planner_sha256=manifest['planner_sha256'],
                  input_sha256={k:four[k] for k in ('rows','spectra','metadata','inference')},
                  scoring_script_sha256=digest((ROOT/'scripts/score_choice79_forward.py').read_bytes()),
                  kernel_version=2, submission_ref=None, kaggle_score=None, forward=evidence, plans=plans, inference=proof,
                  tiers=metrics, decision='Sensitivity diagnostic only. No changes to the frozen model or limits.',
                  limits=['The same 125 reserved identities occur in each tier. They were excluded from the Choice79 fit.',
                          'Upstream exposure remains possible. DC deletes truths. D1 includes query references. D2 excludes raw identity.',
                          'Cached candidate membership and starting order. No early retrieval, first-pass limits, formula consensus, AN2 or STRAT.',
                          'CUDA forward scores with reduced batches, CPU e160 and packaged reranker. Masking omits rerun batch and timing effects.',
                          'The 15-list C2a cap remains per tier. Scaled limits use integer floor. Input order follows the saved rows.',
                          'Recall beyond 25 refers to the unchanged cached pool. No extrapolation to Kaggle.'])
    payload = json.dumps(report, indent=2, allow_nan=False).encode()
    with args.output.open('xb') as f:
        f.write(payload)
    print('SHA256',digest(payload), flush=True)
    for tier, results in metrics.items():
        print(tier,[(k, v['changed'], v['first_changes'], v['delta_MRR@25']) for k,v in results.items() if isinstance(v,dict)])


if __name__ == '__main__':
    main()
