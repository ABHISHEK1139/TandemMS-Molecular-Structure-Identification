"""Audit local rank-1 decisions against the frozen Iter17 proxy. No leaderboard labels.

Fit conditional logit using one eligible D2 list per stable development identity.
Purge all locked keys, generic scaffolds, truth formulae and top-25 candidate keys
from training. DC/D1 are comparisons only. Keep the D2 checkpoint lock out of
every fit. This does not establish unseen status for other upstream checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_iter17_tail import EIGHT, lower_ranks, verify, z
from scripts.evaluate_mist_np_pair import paired
from scripts.score_isomer_spectra import DIR, META_SHA, WEIGHTS_SHA, spectrum_meta
from scripts.score_iter17_np import ASSETS, ROWS_SHA, SPEC_SHA, checked, digest, formula, inputs
from scripts.score_iter17_tail import BITS, CODE, EXTRA_SHA, FEATURES, FOUR_SHA, TAIL
from src.inference.isomer_choice import iso_features, iso_order

VAL = ROOT / 'artifacts/validation'
SPLIT = ROOT / 'artifacts/ref_datasets/training_code/fpnet_v2/np_split.parquet'
CACHE = ROOT / 'artifacts/cache/np1097_fp_cache.npz'
HASH = {SPLIT: 'a231fae064b982108799ab827b6a5e06195490b68d366ef004f7ff33dd23f490',
        CACHE: 'b40319b8a8bc8bc638d877a5fd3520b8b676293d6fbfaeef9b4aabf39a3433ac',
        TAIL/'full/result.json': 'df4475e5deb43a083c1f40e65d8d7af45a6710eb184c6627626dd6c2d393b356',
        VAL/'v163_d2_swap_gate_20261214.json': 'bf788a4b9c7009b3fd0d1836c93dafed976499b5e2681d165fd448a345d255f1',
        VAL/'mist2026_20261212_canopus_np_training_overlap.json': '47f4aff2d488bb0fcec778695cdc2738cc138b653499ccf91aaf46a554842577'}
MARGIN = .45  # require exp(.45) times the leading odds to displace the upstream winner
RIDGE = 3.


def scaffold(smi):
    core = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(smi))
    return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)) if core.GetNumAtoms() else '<acyclic>'


def spectra_predictions(path, specs):
    with np.load(path, allow_pickle=False) as a:
        assert str(a['meta']) == META_SHA and str(a['checkpoint']) == WEIGHTS_SHA
        assert str(a['code']) == digest((ROOT/'scripts/score_isomer_spectra.py').read_bytes())
        out = defaultdict(list)
        for key, j, v in zip(a['qks'], a['sis'], a['logits'], strict=True):
            assert j == len(out[key]) and np.isfinite(v).all()
            out[str(key)].append(v)
    assert {k: len(v) for k, v in out.items()} == {k: len(v) for k, v in specs.items()}
    return out


def fingerprint_map(top, cache=CACHE):
    for path in [BITS, CODE/'casmi/chem.py', CODE/'casmi/__init__.py']:
        if digest(path.read_bytes()) != FEATURES[path]:
            raise ValueError(path)
    sys.path.insert(0, str(CODE))
    from casmi import chem
    bits = np.load(BITS, allow_pickle=False)
    smiles = sorted(top)
    if cache.exists():
        if digest(cache.read_bytes()) != HASH[CACHE]:
            raise ValueError('Fingerprint cache changed')
        with np.load(cache, allow_pickle=False) as data:
            mat = data['fp_mat'].astype(np.uint8)
            assert data['fp_ok'].all() and mat.shape == (len(smiles), len(bits))
        for i in range(0, len(smiles), 97):
            assert np.array_equal(chem.raw_fingerprint(smiles[i])[bits], mat[i])
    else:
        mat = np.array([chem.raw_fingerprint(s)[bits] for s in smiles], dtype=np.uint8)
    return dict(zip(smiles, mat, strict=True))


def unanimity(raw, same, base):
    # All twelve channels must be observed and strictly prefer this distinct identity.
    out = list(base)
    if raw.shape != (len(out), 12):
        raise ValueError('Require candidate-major eight plus four channels')
    for j, i in enumerate(out[1:], 1):
        if same[i] and np.isfinite(raw[[0, i]]).all() and (raw[i] > raw[0]).all():
            out[0], out[j] = out[j], out[0]
            break
    return out


def rank(row, order):
    if sorted(order) != list(range(len(row['top']))):
        raise ValueError('Not a permutation of the original candidates')
    old = row['old']
    return order.index(old-1)+1 if 1 <= old <= 25 else old


def load_rows(energy):
    for p, sha in HASH.items():
        if p != CACHE and digest(p.read_bytes()) != sha:
            raise ValueError(p)
    info = pq.read_table(SPLIT, columns=['key', 'split']).to_pylist()
    split = {r['key']: r['split'] for r in info}
    assert Counter(split.values()) == {'dev': 125, 'lock': 125}
    absent = set(json.loads((VAL/'mist2026_20261212_canopus_np_training_overlap.json').read_bytes())[
        'canopus_all_source_no_overlap_official_keys'])
    data, rows, audit = verify(TAIL/'full/result.json')
    _, specs = inputs()
    meta = spectrum_meta(specs)
    d2 = spectra_predictions(energy, specs)
    fps = fingerprint_map({s for a in data['answers'].values() for s in a})
    four = checked(ASSETS/'scores.json', FOUR_SHA)
    extra = checked(ASSETS/'tail_extension.json', EXTRA_SHA)
    picks = {}
    for tier in TIERS:
        choices = []
        for r in rows:
            mid = r['mid']
            if r['tier'] == tier and mid in four['mapping']:
                j = four['mapping'][mid]
                pick = challenger(four['slates'][j], r['ordered_official_keys'][:25], four['scores'][j])
                blind = all(s['adduct'] not in COVERED for s in specs[r['raw_truth_key14']])
                choices.append(dict(mid=mid, pick=pick, blind=blind))
        picks.update(moves(choices, True))
    structures, out, features = {}, [], {}
    for r in rows:
        key, raw, mid = r['truth_official_key14'], r['raw_truth_key14'], r['mid']
        keys = r['ordered_official_keys']
        assert len(set(keys)) == len(keys) and (keys.index(key)+1 if key in keys else -1) == r['baseline_rank']
        if key not in structures:
            libs = {s['ingest_lib'] for s in meta[raw]}
            src = 'mixed' if len(libs) > 1 else next(iter(libs))
            structures[key] = dict(key=key, scaffold=scaffold(r['truth_smiles']), formula=formula(r['truth_smiles']),
                                   split=split.get(key, 'unverified'), source=src, stable=not r['raw_identity_changed'],
                                   canopus_absent=key in absent, candidates={key})
        q = structures[key]
        q['candidates'].update(keys[:25])
        assert (q['split'] == 'unverified') == (q['source'] == 'masaryk')
        top = r['ordered_smiles'][:25]
        same = np.array([formula(s) == formula(top[0]) for s in top], dtype=bool)
        orig = list(range(len(top)))
        base = orig.copy()
        if mid in picks:
            base.insert(0, base.pop(picks[mid]))
        x = None
        uid = data['mapping'].get(mid)
        tail, vote = orig, orig
        if uid is not None:
            rec = data['recorded'][uid]
            sig = np.asarray(rec['signal'])
            base = lower_ranks(base, sig[base])
            tail = lower_ranks(orig, sig)
            assert [top[i] for i in tail] == data['answers'][uid]
            src = four if mid in four['mapping'] else extra
            idx = src['mapping'][mid]
            assert src['slates'][idx] == top
            jn = np.asarray(src['scores'][idx], dtype=float)
            eight = np.array([rec['channels'][n] for n in EIGHT]).T
            vote = unanimity(np.column_stack((eight, jn)), same, tail)
            if mid not in picks and same.sum() >= 2:
                if uid not in features:
                    add = [z(c, 1e-9) for c in jn.T if np.isfinite(c).sum() >= 2 and np.nanstd(c) >= 1e-9]
                    mat = np.column_stack([eight, *add])
                    names, x = iso_features(sig, mat, same, np.array([fps[s] for s in top]), d2[raw])
                    features[uid] = x
                x = features[uid]
        out.append(dict(q=q, top=top, mid=mid, tier=r['tier'], same=same, old=r['baseline_rank'],
                        eligible=x is not None, x=x, base=base, orig=orig, tail=tail, vote=vote,
                        c2=mid in picks, score_id=uid, library=r['d_max']))
    assert len(structures) == 612 and len({q['key'] for q in structures.values() if q['split']=='lock'}) == 125
    control = json.loads((VAL/'v163_d2_swap_gate_20261214.json').read_bytes())['v162_control']
    for tier in TIERS:
        scores = [rr(rank(r, r['base'])) for r in out if r['tier'] == tier]
        assert abs(np.mean(scores)-control[tier]['all']['mist']['MRR@25']) < 1e-12
    audit.update(n_spectra=sum(map(len, specs.values())), n_known_energy=sum(m['ce_mean'] is not None
                 for a in meta.values() for m in a), split_sizes=dict(Counter(v['split'] for v in structures.values())),
                 sources=dict(Counter(v['source'] for v in structures.values())), c2a=len(picks))
    return out, names, audit


def rr(k):
    return 1./k if 1 <= k <= 25 else 0.


def purge(train, test):
    """A candidate key in any of the three tiers counts as an intersection."""
    forbidden = {f: {q[f] for q in test} for f in ('scaffold','formula','key')}
    keys = set().union(*(q['candidates'] for q in test))
    keep = [r for r in train if all(r['q'][f] not in v for f, v in forbidden.items())
            and r['q']['candidates'].isdisjoint(keys)]
    assert all(r['q']['split'] != 'lock' and r['q']['stable'] and r['tier']=='D2' for r in keep)
    assert len({r['q']['key'] for r in keep}) == len(keep)
    return keep


def fit(rows, names, arm):
    # Each query has weight one irrespective of its list size or number of spectra.
    # The true structure competes with hard same-formula negatives in a softmax.
    keep = [i for i, n in enumerate(names) if arm != 'no_dreams' or not n.startswith('fp_')]
    if arm == 'aggregate_only':
        keep = [i for i, n in enumerate(names) if not n.startswith('fp_') or n in ('fp_cos','fp_tan')]
    diffs = [r['x'][:, keep] - r['x'][r['old']-1, keep] for r in rows]
    lengths = np.array([len(a) for a in diffs])
    start = np.cumsum(lengths) - lengths
    mat = np.vstack(diffs)
    def objective(w):
        s = mat @ w
        offsets = np.maximum.reduceat(s, start)
        exp = np.exp(s - np.repeat(offsets, lengths))
        norm = np.add.reduceat(exp, start)
        loss = (offsets + np.log(norm)).sum() + .5*RIDGE*(w @ w)
        return loss, (exp / np.repeat(norm, lengths)) @ mat + RIDGE*w
    bounds = [(0., None) if names[i] in {'first','log_prior','inverse','signal','fp_cos'} else (None,None)
              for i in keep]
    sol = minimize(objective, np.zeros(len(keep)), jac=True, method='L-BFGS-B', bounds=bounds)
    if not sol.success:
        raise RuntimeError(sol.message)
    return {names[i]: float(w) for i,w in zip(keep, sol.x, strict=True)}


def predict(row, names, w, swap_only=False):
    if not row['eligible']:
        return row['base']
    return iso_order(row['x'], names, w, row['same'], row['base'], MARGIN, row['c2'], swap_only)


def compare(rows, before, after, eligible='eligible'):
    ev, groups = [], []
    for r in rows:
        b, a = r[before], r[after]
        ev.append(dict(baseline_rank=rank(r,b), mist_rank=rank(r,a), eligible=bool(r[eligible]), changed=b != a))
        groups.append(r['q']['scaffold'])
    report = paired(ev)
    report['variant'] = report.pop('mist')
    report['rescues_6_25_to_1'] = sum(6 <= e['baseline_rank'] <= 25 and e['mist_rank']==1 for e in ev)
    report['rescues_total'] = sum(report['rescues'].values()) + report['rescues_6_25_to_1']
    report['first_changes'] = sum(bool(r[before]) and r[before][0] != r[after][0] for r in rows)
    _, codes = np.unique(groups, return_inverse=True)
    count = np.bincount(codes)
    total = np.bincount(codes, weights=[rr(e['mist_rank'])-rr(e['baseline_rank']) for e in ev])
    idx = np.random.default_rng(20261214).integers(0, len(count), (3000, len(count)))
    report['generic_scaffolds'] = len(count)
    report['cluster_bootstrap_95pct_delta'] = np.quantile(total[idx].sum(1)/count[idx].sum(1), [.025,.975]).tolist()
    assert report['baseline']['Recall@25'] == report['variant']['Recall@25']
    return report


def run(energy):
    rows, names, audit = load_rows(energy)
    train = [r for r in rows if r['tier']=='D2' and r['q']['stable'] and r['q']['split']!='lock'
             and r['eligible'] and 1 <= r['old'] <= len(r['top'])]
    molecules = [r['q'] for r in rows if r['tier']=='D2']
    locked = [q for q in molecules if q['split']=='lock']
    # All 125 are excluded even from fits where only a subset is scored.
    train = purge(train, locked)
    folds = []
    for i, (_, val) in enumerate(GroupKFold(5).split(molecules, groups=[q['scaffold'] for q in molecules])):
        test = [molecules[j] for j in val]
        folds.append(('oof', f'scaffold_{i}', purge(train, test), test))
    folds.append(('lock', 'd2_reserved', train, locked))
    for src, target in [('masaryk','enveda-np-examples'), ('enveda-np-examples','masaryk')]:
        test = [q for q in molecules if q['source']==target]
        tr = purge([r for r in train if r['q']['source']==src], test)
        folds.append((target, f'{src}_to_{target}', tr, test))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='v162 local C2a move-to-front + verified Iter17 tail',
                  change='Conditional logit with per-spectrum differential fingerprint evidence and same-formula first-choice gate',
                  input_audit=audit, margin=MARGIN, ridge=RIDGE, kernel_version=None, submission_ref=None, kaggle_score=None,
                  hashes={str(p.relative_to(ROOT)): h for p,h in HASH.items() if p.exists()},
                  constraints=['Stable D2 only for fitting. Every training set excludes all 125 D2 lock identities and related lists.',
                               'Generic Murcko scaffold and truth formula disjoint, including one group for all acyclic molecules.',
                               'Disjoint official top-25 candidates across all tiers. Whole query is the sampling unit.',
                               'No upstream C2a intervention or high-library decision changed. Original candidate multiset preserved.'],
                  limitations=['Local order is a proxy for the stronger live baseline. C2a uses adduct availability as proxy.',
                               'Reported comparator scores use the same original legacy 12-channel export without collision energy.',
                               'DreamsFP D2 supervised on train. Its 125-key lock excludes trainer selection per the released protocol.',
                               'Masaryk can be in D2 training. Training exposure of the 12 other models is not fully known.',
                               'Earlier project experiments have used this cohort. Source exclusion applies to the new choice layer only.',
                               'Spectrum selection used known mass. D1 self matches. DC deletes truths. D2 uses raw identity exclusions.',
                               'Intervals condition on the fitted predictions and do not cover model selection or distribution shifts.'],
                  diagnostics={}, fits={}, scores={})
    report['hashes'].update(energy_npz=digest(energy.read_bytes()), energy_code=digest((ROOT/'scripts/score_isomer_spectra.py').read_bytes()),
                            metadata=META_SHA, dreams_checkpoint=WEIGHTS_SHA, rows=ROWS_SHA, spectra=SPEC_SHA,
                            scorer=digest((ROOT/'src/inference/isomer_choice.py').read_bytes()), evaluator=digest(Path(__file__).read_bytes()))
    for tier in TIERS:
        rs = [r for r in rows if r['tier']==tier]
        wrong = [r for r in rs if 2 <= r['old'] <= 25]
        for r in rs:
            r['tail_eligible'] = r['score_id'] is not None
        report['diagnostics'][tier] = dict(n=len(rs), errors_in_top25=len(wrong),
            same_formula=sum(int(r['same'][r['old']-1]) for r in wrong),
            oracle_same_formula_delta_over_control=sum(1.-rr(rank(r,r['base'])) for r in wrong
                if r['eligible'] and r['same'][r['old']-1])/len(rs),
            unanimous_swap_vs_tail=compare(rs,'tail','vote','tail_eligible'))
    bytest = defaultdict(list)
    for group, tag, tr, test in folds:
        keys = {q['key'] for q in test}
        assert keys.isdisjoint(r['q']['key'] for r in tr)
        model = {arm:fit(tr, names, arm) for arm in ('full','no_dreams','aggregate_only')}
        report['fits'][tag] = dict(n_fit=len(tr), n_test=len(keys), n_errors_fit=sum(r['old']!=1 for r in tr),
            n_groups_fit=len({r['q']['scaffold'] for r in tr}), sources=dict(Counter(r['q']['source'] for r in tr)),
            train_keys=sorted(r['q']['key'] for r in tr), test_keys=sorted(keys), weights=model)
        for r in rows:
            if r['q']['key'] not in keys:
                continue
            rec = dict(r)
            for arm, weights in model.items():
                rec[arm] = predict(r, names, weights)
            rec['swap_only'] = predict(r, names, model['full'], True)
            bytest[group].append(rec)
        print(tag, len(tr), len(keys), flush=True)
    assert len(bytest['oof']) == len({r['mid'] for r in bytest['oof']}) == 1836
    for group, test in bytest.items():
        report['scores'][group] = {}
        for tier in TIERS:
            subset = [r for r in test if r['tier']==tier]
            stable = [r for r in subset if r['q']['stable']]
            scores = {arm:compare(subset, 'base', arm) for arm in ('full','no_dreams','aggregate_only','swap_only')}
            scores['full_stable'] = compare(stable, 'base','full')
            scores['full_vs_legacy'] = compare(subset, 'orig','full')
            scores['full_vs_aggregate'] = compare(subset, 'aggregate_only','full')
            if group == 'oof':
                scores['canopus_absent_stable'] = compare([r for r in stable if r['q']['canopus_absent']], 'base','full')
            if group in ('oof','lock'):
                pure = [r for r in stable if r['q']['source']=='enveda-np-examples']
                scores['enveda_stable'] = compare(pure, 'base','full')
            report['scores'][group][tier] = scores
            print(group, tier, {k:round(s['delta_MRR@25'],5) for k,s in scores.items()},
                  'wins/loss', scores['full']['rescues_total'], scores['full']['rank1_damage'], flush=True)
    gate = all(report['scores'][g][t][arm]['delta_MRR@25'] >= (0 if t=='D1' else 1e-8)
               for g in ('oof','lock','enveda-np-examples') for t in TIERS for arm in ('full','full_stable'))
    report['decision'] = 'KEEP for offline verification' if gate else 'REJECT for deployment'
    report['pass_gate'] = gate
    report['decision_rule'] = 'Positive DC/D2 and nonnegative D1 on all and stable rows for grouped CV, lock, and transfer to Enveda.'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy', type=Path, default=DIR/'energy.npz')
    parser.add_argument('--output', type=Path, default=VAL/'isomer_choice_20261214.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args.energy)
    payload = json.dumps(result, indent=2, allow_nan=False).encode('utf-8')
    with args.output.open('xb') as f:
        f.write(payload)
    print(result['decision'], digest(payload))
