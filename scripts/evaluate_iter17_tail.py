"""Independently reconstruct the Iter17 fusion and price every lower-rank move."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_mist_np_pair import paired
from scripts.score_iter17_np import ASSETS, CODE_SHA, ROWS_SHA, SPEC_SHA, checked, digest, inputs
from scripts.score_iter17_tail import CHECKSUM, EXTRA_SHA, FOUR_SHA, TAIL, tail_eligible

EIGHT = {'em_fpformer': .19, 'specconv': .15, 'cross_attn': .10, 'isoset_crossattn': .07,
         'molgraph_2d': .07, 'atompeak_bridge': .11, 'fragdiff_emformer': .21, 'fragdiff_bridge': .10}
FOUR = (.48, .22, .16, .14)
TIERS = ('DC', 'D1', 'D2')


def z(x, eps=1e-8):
    a = np.asarray(x, dtype=float)
    finite = np.isfinite(a)
    out = np.zeros(len(a))
    if finite.sum() >= 2 and a[finite].std() >= eps:
        out[finite] = (a[finite] - a[finite].mean()) / a[finite].std()
    return out


def reproduce(channels, scores):
    """Rebuild the published linear and reciprocal-rank mixtures on valid fingerprints."""
    if set(channels) != set(EIGHT):
        raise ValueError('An ensemble channel is missing')
    matrix = np.asarray([channels[m] for m in EIGHT], dtype=float)
    if matrix.shape != (8, len(scores)) or not np.isfinite(matrix).all():
        raise ValueError('Incomplete local model output')
    first = z(np.average(matrix, weights=list(EIGHT.values()), axis=0))
    normalized, weights = [], []
    for weight, col in zip(FOUR, np.asarray(scores, dtype=float).T, strict=True):
        vals = col[np.isfinite(col)]
        if len(vals) >= 2 and vals.std() >= 1e-9:
            normalized.append(z(col, 1e-9))
            weights.append(weight)
    if weights:
        second = z(np.average(normalized, weights=weights, axis=0))
        linear = .55 * first + .45 * second
        matrix = np.vstack([matrix, normalized])
    else:
        linear = first
    ranks = (-matrix).argsort(kind='stable', axis=1).argsort(axis=1)
    rrf = z((1. / (4 + ranks)).sum(axis=0))
    return z(.75 * z(linear) + .25 * rrf), len(weights)


def lower_ranks(top, signal):
    if len(signal) != len(top) or not np.isfinite(signal).all():
        raise ValueError('Invalid lower-rank signal')
    score = .31 * np.asarray(signal) - np.log(np.arange(1, len(top)+1))
    return top[:1] + [top[i] for i in sorted(range(1, len(top)), key=lambda i: -score[i])]


def verify(path):
    data = json.loads(path.read_bytes())
    expected = dict(baseline=ROWS_SHA, spectra=SPEC_SHA, parent=CODE_SHA, four=FOUR_SHA,
                    extension=EXTRA_SHA, assets=CHECKSUM, limit=0,
                    script=digest((ROOT / 'scripts/score_iter17_tail.py').read_bytes()))
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError('Partial or incompatible inference run')
    audit = data['audit']
    assert audit['models_used'] == EIGHT and audit['keep1'] and not audit['fp_stats']['rdkit_fail']
    assert audit['status'] == 'written' and audit['r1_moved'] == 0
    original = checked(ASSETS / 'scores.json', FOUR_SHA)
    extra = checked(ASSETS / 'tail_extension.json', EXTRA_SHA)
    rows, _ = inputs()
    mapping, records = data['mapping'], data['recorded']
    assert set(mapping) == {r['mid'] for r in rows if tail_eligible(r)}
    assert set(mapping.values()) == set(records) == set(data['answers'])
    assert len(records) == audit['n_active']
    error, matched, counts = 0., {}, []
    for row in rows:
        mid = row['mid']
        if mid not in mapping:
            continue
        top = row['ordered_smiles'][:25]
        key = (mid.rsplit('_', 1)[0], tuple(top))
        uid = mapping[mid]
        assert uid == matched.setdefault(key, f'q{len(matched)}')
        source = original if mid in original['mapping'] else extra
        idx = source['mapping'][mid]
        assert source['slates'][idx] == top
        signal, num = reproduce(records[uid]['channels'], source['scores'][idx])
        error = max(error, float(np.max(np.abs(signal - records[uid]['signal']))))
        assert error < 1e-9 and lower_ranks(top, signal) == data['answers'][uid]
        assert sorted(data['answers'][uid]) == sorted(top) and top[0] == data['answers'][uid][0]
        counts.append(num)
    assert len(matched) == len(records)
    return data, rows, dict(distinct_lists=len(records), tier_lists=len(mapping), max_signal_error=error,
                            matched_orders=len(counts), channels_by_tier_record={i: counts.count(i) for i in range(5)})


def truth_rank(row, new_top):
    old = row['ordered_smiles']
    keys = row['ordered_official_keys']
    assert len(set(keys)) == len(keys) == len(old) and sorted(new_top) == sorted(old[:25])
    if old and old[0] != new_top[0]:
        raise ValueError('KEEP1 changed first place')
    identity = dict(zip(old[:25], keys[:25]))
    after = [identity[s] for s in new_top] + keys[25:]
    truth = row['truth_official_key14']
    assert (keys.index(truth) + 1 if truth in keys else -1) == row['baseline_rank']
    return after.index(truth) + 1 if truth in after else -1


def evaluate(path):
    data, rows, verification = verify(path)
    measured = []
    for row in rows:
        mid = row['mid']
        orig = row['ordered_smiles'][:25]
        uid = data['mapping'].get(mid)
        new = data['answers'][uid] if uid is not None else orig
        rank = truth_rank(row, new)
        measured.append(dict(mid=mid, tier=row['tier'], baseline_rank=row['baseline_rank'], mist_rank=rank,
                             stable=not row['raw_identity_changed'], changed=orig != new, eligible=uid is not None))
    out = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='frozen 31 features, 12 rankers and 2 FPNet',
               change='Published Iter17 ranks 2-25 only, original first choice protected, library below 0.80',
               limitations=['Local baseline differs from live notebook. No C2a or STRAT applied here.',
                            'DC removes truths. D1 includes self evidence. D2 removes reference truth by raw identity.',
                            'Published model training overlaps unknown. Spectrum selection used known mass.',
                            'Collision energy missing. All fingerprints recomputed with local RDKit. Reduced GPU batches.'],
               inputs={k: data[k] for k in ('baseline','spectra','parent','four','extension','assets','script','inference','features')},
               export_sha256=digest(path.read_bytes()), evaluation_sha256=digest(Path(__file__).read_bytes()),
               audit=data['audit'], peak_bytes=data['peak_bytes'], verification=verification, tiers={},
               kernel_version=None, submission_ref=None, kaggle_score=None)
    for tier in TIERS:
        tier_rows = [r for r in measured if r['tier'] == tier]
        stable = [r for r in tier_rows if r['stable']]
        assert (len(tier_rows), len(stable)) == (612, 580)
        result = {}
        for name, group in [('all',tier_rows), ('identity_stable',stable)]:
            stats = paired(group)
            stats['variant'] = stats.pop('mist')
            assert not stats['rank1_damage'] and not any(stats['rescues'].values())
            for metric in ['candidate_coverage', 'Recall@1', 'Recall@25', 'Recall@100', 'Recall@500']:
                assert stats['variant'][metric] == stats['baseline'][metric]
            stats['truth_improved'] = sum(r['mist_rank'] < r['baseline_rank'] for r in group)
            stats['truth_worsened'] = sum(r['mist_rank'] > r['baseline_rank'] for r in group)
            stats['oracle_delta'] = sum(.5 - 1/r['baseline_rank'] for r in group
                                        if r['eligible'] and 3 <= r['baseline_rank'] <= 25)/len(group)
            result[name] = stats
        result['truth_changes'] = [{'mid': r['mid'], 'before': r['baseline_rank'], 'after': r['mist_rank']}
                                   for r in tier_rows if r['baseline_rank'] != r['mist_rank']]
        out['tiers'][tier] = result
    out['local_gate'] = all(out['tiers']['DC'][g]['delta_MRR@25'] > 0 and out['tiers']['D1'][g]['delta_MRR@25'] >= 0
                            for g in ('all', 'identity_stable'))
    out['decision'] = 'KEEP for further validation' if out['local_gate'] else 'REJECT for local promotion'
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, default=TAIL / 'full/result.json')
    cli.add_argument('--output', type=Path, default=ROOT / 'artifacts/validation/iter17_tail_20261214.json')
    args = cli.parse_args()
    report = evaluate(args.input)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report['verification'], report['decision'])
    for tier, stats in report['tiers'].items():
        print(tier, {k: stats['all'][k] for k in ('eligible', 'changed', 'truth_improved', 'truth_worsened',
                                                   'delta_MRR@25', 'paired_bootstrap_95pct_delta_MRR@25')},
              'stable', stats['identity_stable']['delta_MRR@25'])
