"""Price a direct swap with the same challengers as the frozen blind proxy."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_mist_np_pair import paired
from scripts.score_iter17_np import ASSETS, ROWS_SHA, checked, digest, inputs

PREVIOUS = ROOT / 'artifacts/validation/iter17_np_20261214.json'
PREVIOUS_SHA = 'd377409789cae52398c7c0d3861e92e473118059437c6b19406525053a1f0ec9'


def swap(items, index):
    if not 0 < index < min(25, len(items)):
        raise ValueError('Challenger must be ranked 2 through 25')
    result = list(items)
    result[0], result[index] = items[index], items[0]
    return result


def evaluate():
    previous = checked(PREVIOUS, PREVIOUS_SHA)
    export = checked(ASSETS / 'scores.json', previous['inputs']['scores'])
    rows, spectra = inputs()
    report = dict(utc=datetime.now(timezone.utc).isoformat(), baseline=previous['baseline'],
                  change='Keep the same blind-proxy picks. Exchange only rank one and the challenger.',
                  baseline_sha256=ROWS_SHA, prior_receipt_sha256=PREVIOUS_SHA,
                  script_sha256=digest(Path(__file__).read_bytes()),
                  limitations=previous['limitations'] + ['Post-hoc response to observed D1 displacement.',
                  'The prior leader falls to the full challenger depth if the swap is wrong.'],
                  kernel_version=None, submission_ref=None, kaggle_score=None, tiers={})
    for tier in TIERS:
        previous_tier = previous['blind_proxy'][tier]
        contenders = []
        for row in rows:
            mid = row['mid']
            if row['tier'] != tier or mid not in export['mapping']:
                continue
            slate = export['mapping'][mid]
            assert row['ordered_smiles'][:25] == export['slates'][slate]
            blind = not any(s['adduct'] in COVERED for s in spectra[mid.rsplit('_', 1)[0]])
            pick = challenger(export['slates'][slate], row['ordered_official_keys'][:25], export['scores'][slate])
            contenders.append(dict(mid=mid, blind=blind, pick=pick))
        chosen = moves(contenders, True)
        assert chosen == {r['mid']: r['from_rank']-1 for r in previous_tier['moves']}
        eligible = {c['mid'] for c in contenders if c['blind']}
        evaluated = []
        for row in rows:
            if row['tier'] != tier:
                continue
            mid, before, truth = row['mid'], row['ordered_official_keys'], row['truth_official_key14']
            after = swap(before, chosen[mid]) if mid in chosen else before
            rank = after.index(truth)+1 if truth in after else -1
            evaluated.append(dict(mid=mid, eligible=mid in eligible, changed=after != before,
                                  stable=not row['raw_identity_changed'], baseline_rank=row['baseline_rank'],
                                  mist_rank=rank))
        entry = {}
        for group, cohort in [('all', evaluated), ('identity_stable', [r for r in evaluated if r['stable']])]:
            out = paired(cohort)
            out['variant'] = out.pop('mist')
            assert out['baseline'] == previous_tier[group]['baseline']
            out['rescues_from_6_25'] = sum(6 <= r['baseline_rank'] <= 25 and r['mist_rank'] == 1 for r in cohort)
            out['vs_move_to_front'] = out['variant']['MRR@25'] - previous_tier[group]['variant']['MRR@25']
            entry[group] = out
        entry['moves'] = [r for r in evaluated if r['changed']]
        report['tiers'][tier] = entry
    result = report['tiers']
    report['local_gate'] = all(result['DC'][k]['delta_MRR@25'] > 0 and result['D1'][k]['delta_MRR@25'] >= 0
                               for k in ('all', 'identity_stable'))
    report['decision'] = 'REJECT for deployment pending independent validation'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PREVIOUS.with_name('iter17_swap_20261214.json'))
    args = parser.parse_args()
    result = evaluate()
    with args.output.open('x', encoding='utf8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for tier, entry in result['tiers'].items():
        print(tier, {k: entry['all'][k] for k in ('changed', 'rescues', 'rescues_from_6_25', 'rank1_damage',
                                                        'delta_MRR@25', 'vs_move_to_front')})
