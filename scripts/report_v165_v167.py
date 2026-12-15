"""Price each rerank, insertion and rank-one promotion on the same held-out records."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_mist_np_pair import metrics
from scripts.evaluate_iter17_tail import lower_ranks
from scripts.score_iter17_np import ROWS_SHA, SPEC_SHA, checked, inputs
from scripts.score_iter17_tail import TAIL
from src.inference.kaggle_mm_helpers import _insert_candidates

TIERS = ('DC', 'D1', 'D2')
SLICES = {
    'all': lambda r: True,
    'stable': lambda r: r['stable'],
    'no_spec2mol_spectra': lambda r: not r['exposed'],
    'no_spec2mol_spectra_stable': lambda r: not r['exposed'] and r['stable'],
    'no_spec2mol_other_stable': lambda r: not r['exposed'] and r['stable'] and not r['np_example'],
    'no_spec2mol_np_examples': lambda r: not r['exposed'] and r['np_example'],
    'dreams_lock': lambda r: r['dreams_lock'],
    'dreams_lock_no_spec2mol_stable': lambda r: r['dreams_lock'] and r['stable'] and not r['exposed'],
}
SPLIT = ROOT / 'artifacts/ref_datasets/training_code/fpnet_v2/np_split.parquet'
SPLIT_SHA = 'a231fae064b982108799ab827b6a5e06195490b68d366ef004f7ff33dd23f490'
CONTROL = ROOT / 'artifacts/validation/v163_d2_swap_gate_20261214.json'
CONTROL_SHA = 'bf788a4b9c7009b3fd0d1836c93dafed976499b5e2681d165fd448a345d255f1'


def credit(rank):
    return np.where((rank > 0) & (rank <= 25), 1. / np.maximum(rank, 1), 0.)


def paired(before, after, changes):
    b, a = np.array(before), np.array(after)
    delta = credit(a) - credit(b)
    rng = np.random.default_rng(20261214)
    bootstrap = rng.choice(delta, size=(2000, len(delta))).mean(1)
    return dict(baseline=metrics(b), result=metrics(a), delta=float(delta.mean()),
                paired_95pct=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                rescues={f'{i}->1': int(((a == 1) & (b == i)).sum()) for i in (2, 3, 4, 5)},
                rank6_25_to_1=int(((a == 1) & (b > 5) & (b <= 25)).sum()),
                missed_to_1=int(((a == 1) & ((b <= 0) | (b > 25))).sum()),
                rank1_rescues=int(((a == 1) & (b != 1)).sum()), rank1_damage=int(((a != 1) & (b == 1)).sum()),
                gained_top25=int(((credit(a) > 0) & (credit(b) == 0)).sum()),
                lost_top25=int(((credit(a) == 0) & (credit(b) > 0)).sum()),
                improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                gain=float(delta[delta > 0].sum() / len(delta)), loss=float(-delta[delta < 0].sum() / len(delta)),
                changed_lists=sum(changes))


def oracle(records):
    b = np.array([r['baseline'] for r in records])
    active = np.array([r['eligible'] for r in records])
    ext = np.array([r['truth'] in r['external'] for r in records])
    found = credit(b) > 0
    return dict(n=len(b), top1=int((b == 1).sum()), rank2_25=int((found & (b > 1)).sum()),
                below25=int((b > 25).sum()), missing=int((b <= 0).sum()),
                perfect_top25_order_gain=float((found - credit(b)).mean()),
                perfect_eligible_order_gain=float(((found - credit(b)) * active).mean()),
                missed_but_eligible=int((~found & active).sum()), external_truths=int(ext.sum()),
                external_truths_outside_pool=int((ext & (b <= 0)).sum()),
                additional_oracle_gain_at_rank2=float((ext & ~found).mean() / 2),
                additional_oracle_gain_at_rank1=float((ext & ~found).mean()))


def evaluate(data):
    rows, _ = inputs()
    assert hashlib.sha256(SPLIT.read_bytes()).hexdigest() == SPLIT_SHA
    split = pd.read_parquet(SPLIT, columns=['key', 'split'])
    lock = set(split.loc[split.split == 'lock', 'key'])
    assert len(lock) == 125
    control = checked(CONTROL, CONTROL_SHA)['v162_control']
    tail = checked(TAIL / 'full/result.json', 'df4475e5deb43a083c1f40e65d8d7af45a6710eb184c6627626dd6c2d393b356')
    records = data['rows']
    assert len(records) == len(rows) and data['raw'] == ROWS_SHA and data['spectra'] == SPEC_SHA
    for r, raw in zip(records, rows, strict=True):
        assert r['mid'] == raw['mid'] and r['truth'] == raw['truth_official_key14']
        original, truth = raw['ordered_official_keys'], r['truth']
        r['dreams_lock'] = truth in lock
        assert original[:25] == r['original'] and r['baseline'] == raw['baseline_rank']
        orders = r['predictions']
        orders['baseline'] = original[:25]
        for label in ('iter17', 'v165', 'v166', 'v167'):
            if not r['eligible']:
                orders[label] = orders['baseline']
            assert sorted(orders[label]) == sorted(orders['baseline'])
        # v162 first moves the C2a pick to the front. Then it reorders ranks
        # 2-25 with the published model signal. v165-v167 instead swap in place.
        orders['v162'] = orders['iter17']
        if r['locked']:
            pick = orders['v165'][0]
            assert pick == orders['v166'][0] == orders['v167'][0] and pick != original[0]
            ids = list(range(len(orders['baseline'])))
            ids.insert(0, ids.pop(original.index(pick)))
            uid = tail['mapping'][r['mid']]
            scores = np.asarray(tail['recorded'][uid]['signal'])
            orders['v162'] = [original[i] for i in lower_ranks(ids, scores[ids])]
        policies = [
            ('insertion', False, False),
            ('unanimous', True, False),
            ('strict', True, True),
        ]
        for label, unlock, strict_only in policies:
            result = orders['v167']
            if r['external']:
                result, _, _ = _insert_candidates(result, r['external'], np.asarray(r['signals']),
                                                   unlock=unlock, locked=r['locked'], strict_only=strict_only)
            assert len(set(result)) == len(result) <= 25
            if result and (not unlock or r['locked']):
                assert result[0] == orders['v167'][0]
            orders[label] = result
        r['ranks'] = {}
        for label, top in orders.items():
            # Price every eviction even if the truth drops from 25 to 26.
            # For deep recall, retain displaced base candidates ahead of the
            # frozen tail, with every official identity represented only once.
            full = list(dict.fromkeys(top + orders['v167'] + original[25:]))
            r['ranks'][label] = full.index(truth) + 1 if truth in full else -1
        assert r['ranks']['baseline'] == r['baseline']
    comps = [('baseline', m) for m in ('iter17', 'v162', 'v165', 'v166', 'v167', 'insertion', 'unanimous', 'strict')]
    comps += [('v162', m) for m in ('v165', 'v166', 'v167', 'insertion', 'unanimous', 'strict')]
    comps += [('iter17', 'v165'), ('v165', 'v166'), ('v165', 'v167'), ('v167', 'insertion'),
              ('v167', 'unanimous'), ('v167', 'strict'), ('insertion', 'unanimous'),
              ('insertion', 'strict'), ('unanimous', 'strict')]
    groups, ceilings, effects, gates = {}, {}, {}, {}
    for cohort, predicate in SLICES.items():
        groups[cohort] = {t: [r for r in records if r['tier'] == t and predicate(r)] for t in TIERS}
        ceilings[cohort] = {}
        for t, g in groups[cohort].items():
            assert len(g) == len({r['truth'] for r in g})
            ceilings[cohort][t] = oracle(g)
    for t, g in groups['all'].items():
        assert len(groups['dreams_lock'][t]) == 125
        assert abs(metrics([r['ranks']['v162'] for r in g])['MRR@25'] - control[t]['all']['mist']['MRR@25']) < 1e-12
    for b, a in comps:
        name = f'{a}_vs_{b}'
        effects[name] = {}
        for cohort, tiers in groups.items():
            effects[name][cohort] = {t: paired([r['ranks'][b] for r in g], [r['ranks'][a] for r in g],
                [r['predictions'][a] != r['predictions'][b] for r in g]) for t, g in tiers.items()}
        def passes(cohort):
            block = effects[name][cohort]
            return block['DC']['delta'] > 0 and block['D1']['delta'] >= 0
        gates[name] = {s: passes(s) for s in SLICES}
        gates[name]['decision'] = 'KEEP locally' if all(passes(s) for s in ('all', 'stable', 'no_spec2mol_spectra')) else 'REJECT'
        print(name, gates[name]['decision'], 'DC/D1/D2 MRR, delta, rescues, damage')
        for t, res in effects[name]['all'].items():
            print(' ', t, f"{res['result']['MRR@25']:.6f}  {res['delta']:+.6f}", res['rank1_rescues'], res['rank1_damage'])
    print('Oracle', ceilings['all'])
    return dict(oracle=ceilings, comparisons=effects, gates=gates,
                ranks=[{k: r[k] for k in ('mid', 'tier', 'fold', 'stable', 'exposed', 'dreams_lock', 'locked', 'ranks')} for r in records])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('evidence', type=Path)
    path = cli.parse_args().evidence.resolve()
    data = json.loads(path.read_bytes())
    result = evaluate(data)
    now = datetime.now(timezone.utc)
    receipt = dict(utc=now.isoformat(), evidence=str(path.relative_to(ROOT)),
        evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        baseline='Frozen 612-identity NP rankings per tier, Iter17 KEEP1 and the v162 C2a plus Iter17 proxy',
        control_sha256=CONTROL_SHA, dreams_split_sha256=SPLIT_SHA,
        change='Exported SetT79, multimodal FIORA and multimodal rescue. Compare broad insertion, unanimous promotion and strict one-candidate promotion.',
        leakage_controls=['GroupKFold by official identity across tiers, weighted by candidate counts. One excluded fold per ID.',
            'Rebuild features after the C2a swap. 26 previously measured C2a picks locked.',
            'Stable slices exclude 32 identities including all 30 known reference alias leaks.',
            '226 identities have Spec2Mol training spectra. Report the other 386 separately. Public training exposure unknown.',
            'DreamsFP lock is a checkpoint-specific sensitivity slice. Spec2Mol model selection used NP examples.',
            'DC is artificial deletion. D1 includes query references. The live 105.9M PubChem channel is absent here.',
            'Models and margins previously selected on this gate. Bootstrap intervals describe this cohort only.',
            'Deep recall includes displaced candidates in original order behind the emitted top 25. Unselected external candidates only count in the oracle.'],
        decision_rule='DC improves and D1 does not decline on full, stable and Spec2Mol-unexposed slices. Judge each incremental arm against its parent.',
        kernel_version=None, submission_ref=None, kaggle_score=None, **result)
    target = ROOT / 'artifacts/validation' / f'v165_v167_holdout_{now:%Y%m%dT%H%M%SZ}.json'
    with target.open('x') as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(target)


if __name__ == '__main__':
    main()
