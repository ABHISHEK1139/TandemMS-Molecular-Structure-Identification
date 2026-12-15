"""Measure the published four-scorer first-choice rule on frozen natural products.

A conservative proxy omits all adducts that can supply ICEBERG or GLACIER,
including H1N1 proxies. A separate experiment removes that coverage condition.
Both use the published cap and within-list tie breaks. Targets enter only after
all moves have been selected. This is a local mechanism test, not a Kaggle replay.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_mist_np_pair import paired
from scripts.score_iter17_np import ASSETS, CODE_SHA, KIT_SHA, ROWS_SHA, SPEC_SHA, checked, digest, formula, inputs

COVERED = {'[M+H]+', '[M+Na]+', '[M+NH4]+', '[M-H2O+H]+'}
TIERS = ('DC', 'D1', 'D2')
WEIGHTS = np.array([.48, .22, .16, .14])
CAP = 15


def challenger(top, keys, raw):
    """Return minimum margin, fused tiebreaker and zero-based index, or abstain."""
    if len(top) < 2 or top[0] in ('', 'C', 'CC', 'CCC'):
        return None
    a = np.asarray(raw, dtype=float)
    if a.shape != (len(top), 4):
        raise ValueError('Misaligned four-channel candidate scores')
    valid = np.isfinite(a)
    if not valid[0].all() or (valid.sum(axis=0) < 2).any():
        return None
    sd = np.array([np.std(c[np.isfinite(c)]) for c in a.T])
    differences = np.divide(a-a[0], sd, out=np.zeros_like(a), where=sd >= 1e-9)
    candidates = []
    for i, s in enumerate(top[1:], 1):
        if s in ('', 'C', 'CC', 'CCC') or keys[i] == keys[0] or formula(s) != formula(top[0]):
            continue
        if valid[i].all() and (a[i] > a[0]).all():
            margin = differences[i]
            candidates.append((float(min(margin)), float(margin @ WEIGHTS), i))
    if candidates:
        m, t, i = max(candidates, key=lambda x: (x[0], x[1], -x[2]))
        return round(m, 6), round(t, 6), i
    return None


def moves(choices, blind_only):
    eligible = [c for c in choices if c['pick'] and (not blind_only or c['blind'])]
    eligible.sort(key=lambda c: (-c['pick'][0], -c['pick'][1], c['mid']))
    return {c['mid']: c['pick'][2] for c in eligible[:CAP]}


def compare(rows, chosen):
    evaluated = []
    for r in rows:
        keys, truth = r['ordered_official_keys'], r['truth_official_key14']
        before = keys.index(truth)+1 if truth in keys else -1
        assert before == r['baseline_rank'] and len(keys) == len(set(keys))
        i = chosen.get(r['mid'])
        after = keys
        if i is not None:
            assert 0 < i < min(25, len(keys))
            after = [keys[i], *keys[:i], *keys[i+1:]]
            assert set(after[:25]) == set(keys[:25]) and after[25:] == keys[25:]
        rank = after.index(truth)+1 if truth in after else -1
        evaluated.append(dict(mid=r['mid'], baseline_rank=before, mist_rank=rank,
                              changed=i is not None, eligible=r['eligible'], stable=not r['raw_identity_changed'],
                              from_rank=i+1 if i is not None else None))
    result = {}
    for name, selected in [('all', evaluated), ('identity_stable', [r for r in evaluated if r['stable']])]:
        summary = paired(selected)
        summary['variant'] = summary.pop('mist')
        summary['rescues_from_6_25'] = sum(6 <= r['baseline_rank'] <= 25 and r['mist_rank'] == 1 for r in selected)
        summary['any_truth_rank_damage'] = sum(r['mist_rank'] > r['baseline_rank'] > 0 for r in selected)
        result[name] = summary
    result['moves'] = [dict(mid=r['mid'], from_rank=r['from_rank'], truth_before=r['baseline_rank'],
                             truth_after=r['mist_rank']) for r in evaluated if r['changed']]
    return result


def evaluate(path):
    rows, spectra = inputs()
    data = json.loads(path.read_bytes())
    if (data['parent'] != CODE_SHA or data['baseline_sha256'] != ROWS_SHA or data['spectra_sha256'] != SPEC_SHA
            or data['model_hashes'] != checked(ASSETS/'hashes.json', KIT_SHA) or data['limit'] != 0
            or data['channels'] != ['v10', 'v9', 'crossphys', 'v11']
            or data['source_sha256'] != digest((ROOT/'scripts/score_iter17_np.py').read_bytes())):
        raise ValueError('Incompatible or partial score export')
    mapping, slates, scores = data['mapping'], data['slates'], data['scores']
    assert set(mapping.values()) == set(slates) == set(scores)
    tokens = {}
    for r in rows:
        mid = r['mid']
        key = mid.rsplit('_', 1)[0]
        top = r['ordered_smiles'][:25]
        r['blind'] = not any(s['adduct'] in COVERED for s in spectra[key])
        r['eligible'] = r['d_max'] < .825 and len(top) > 1 and any(formula(s) == formula(top[0]) for s in top[1:])
        r['pick'] = None
        assert r['eligible'] == (mid in mapping)
        if r['eligible']:
            uid = mapping[mid]
            token = (key, tuple(top))
            assert slates[uid] == top and tokens.setdefault(token, str(len(tokens))) == uid
            r['pick'] = challenger(top, r['ordered_official_keys'][:25], scores[uid])
    assert len(mapping) == sum(r['eligible'] for r in rows) and len(tokens) == len(slates)
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), baseline='legacy 31 features / 12 rankers / 2 FPNet',
                  change='Four unanimous neural scores, same formula, distinct official key, library below 0.825, cap 15 per tier',
                  inputs=dict(baseline=ROWS_SHA, spectra=SPEC_SHA, scorer_code=CODE_SHA, scores=digest(path.read_bytes()),
                              evaluation=digest(Path(__file__).read_bytes()), inference=data['inference_sha256'], model_hashes=KIT_SHA),
                  limitations=['DC removes truths by construction. D1 includes query references.',
                               'Spectrum selection uses known mass. The frozen export lacks collision energy.',
                               'Adduct exclusion approximates missing ICEBERG and GLACIER. No budget failures simulated.',
                               'Published scorer training overlap unknown. Identity stability cannot exclude training exposure.',
                               'No re-estimation of published parameters. Confidence intervals condition on selected moves.'],
                  distinct_slates=len(slates), tier_slates=len(mapping),
                  scored_slates={name: sum(any(row[i] is not None for row in v) for v in scores.values())
                                 for i, name in enumerate(data['channels'])},
                  proxy_exclusions=sorted(COVERED), kernel_version=None, submission_ref=None, kaggle_score=None,
                  oracle={}, blind_proxy={}, all_weak={})
    for tier in TIERS:
        cohort = [r for r in rows if r['tier'] == tier]
        assert len({r['truth_official_key14'] for r in cohort}) == len(cohort) == 612
        assert sum(not r['raw_identity_changed'] for r in cohort) == 580
        # Freeze both prediction sets before inspecting the truth ranks.
        experiments = {name: moves(cohort, name == 'blind_proxy') for name in ('blind_proxy', 'all_weak')}
        gains = [1-1/r['baseline_rank'] for r in cohort if r['eligible'] and 2 <= r['baseline_rank'] <= 25
                 and formula(r['ordered_smiles'][r['baseline_rank']-1]) == formula(r['ordered_smiles'][0])]
        result['oracle'][tier] = dict(same_formula_rescuable=len(gains), uncapped_delta=sum(gains)/len(cohort),
                                      capped_best_delta=sum(sorted(gains, reverse=True)[:CAP])/len(cohort),
                                      duplicate_key_top25_rows=sum(len(set(r['ordered_official_keys'][:25])) != len(r['ordered_official_keys'][:25]) for r in cohort),
                                      rank_counts=dict(Counter(r['baseline_rank'] for r in cohort)))
        for name, chosen in experiments.items():
            selected = [dict(r, eligible=r['eligible'] and (name == 'all_weak' or r['blind'])) for r in cohort]
            summary = compare(selected, chosen)
            summary['before_cap'] = sum(r['eligible'] and r['pick'] is not None for r in selected)
            result[name][tier] = summary
    for name in ('blind_proxy', 'all_weak'):
        passed = all(result[name]['DC'][cohort]['delta_MRR@25'] > 0 and result[name]['D1'][cohort]['delta_MRR@25'] >= 0
                     for cohort in ('all', 'identity_stable'))
        result[name]['local_gate'] = passed
        result[name]['decision'] = 'KEEP for further validation only' if passed else 'REJECT for local promotion'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, default=ASSETS/'scores.json')
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/validation/iter17_np_20261214.json')
    args = p.parse_args()
    report = evaluate(args.scores)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for arm in ('blind_proxy', 'all_weak'):
        print(arm, report[arm]['decision'])
        for tier in TIERS:
            v = report[arm][tier]
            print(tier, v['before_cap'], {k: v['all'][k] for k in ('eligible','changed','rescues','rescues_from_6_25','rank1_damage','delta_MRR@25','paired_bootstrap_95pct_delta_MRR@25')},
                  'stable', v['identity_stable']['delta_MRR@25'])
