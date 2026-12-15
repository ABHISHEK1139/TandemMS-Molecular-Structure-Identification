"""Cross-check the late-score sensitivity from the two CSVs using the competition identity rule."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_choice79_forward import ARMS, TIERS, VAL, WORK, compare, digest, lock_queries, scaffold
from scripts.verify_choice79_commit import read_rows
from src.inference.mist_channel import official_key14


def rescore(rows, identity, before, after):
    cohorts, seen = {}, set()
    ordered = [r for tier in TIERS for r in rows if r['tier'] == tier]
    for i, r in enumerate(ordered):
        truth = identity[r['truth_smiles']]
        assert truth == r['truth_official_key14']
        top = r['ordered_smiles'][:25]
        keys = [identity[s] for s in top]
        assert keys == r['ordered_official_keys'][:25] and len(keys) == len(set(keys))
        stable = not r['raw_identity_changed']
        assert not (stable and r['known_alias_reference_leak'])
        item = dict(top=top, q=dict(scaffold=scaffold(r['truth_smiles'])), stable=stable,
                    old=keys.index(truth)+1 if truth in keys else r['baseline_rank'])
        assert item['old'] == r['baseline_rank'] and (truth in keys)==(1 <= item['old'] <= 25)
        for arm in ARMS:
            uid = f'case{i}_{arm}'
            if arm=='bounded' and uid not in before:
                uid = f'case{i}_full'
            seen.add(uid)
            for group, suffix in [(before, '_pre'),(after,'')]:
                pred = [identity[s] for s in group[uid]]
                assert sorted(pred) == sorted(keys)
                item[arm+suffix] = [keys.index(x) for x in pred]
                item[arm+suffix+'_direct'] = pred.index(truth)+1 if truth in pred else -1
        item['eligible'] = item['full_pre'] != item['bounded_pre']
        cohorts.setdefault(r['tier'], []).append(item)
    assert seen == set(before) == set(after)
    return cohorts


def verify(group, expected):
    paired = compare(group, 'full', 'bounded')
    for key in ('baseline','variant','changed','first_changes','rescues','rank1_damage','cluster_bootstrap_95pct_delta'):
        assert paired[key] == expected['choice79'][key], key
    for arm, col in zip(ARMS, ('baseline','variant'),strict=True):
        for suffix in ('','_pre'):
            metrics = expected['after_locks' if suffix else 'choice79'][col]
            ranks = [r[arm+suffix+'_direct'] for r in group]
            assert abs(metrics['MRR@25']-sum(1/k for k in ranks if k>0)/len(ranks)) < 1e-12
            for k in (1,5,10,25):
                assert metrics[f'Recall@{k}'] == sum(0 < rank <= k for rank in ranks)/len(ranks)
        # The control preserves rank one in every list.
        gain = expected[arm+'_gain']
        assert gain['rescues_total'] == sum(r[arm+'_pre_direct'] != 1 and r[arm+'_direct'] == 1 for r in group)
        assert gain['rank1_damage'] == sum(r[arm+'_pre_direct'] == 1 and r[arm+'_direct'] != 1 for r in group)
    stable = [r for r in group if r['stable']]
    return dict(n=len(group), stable_n=len(stable), stable_final=compare(stable,'full','bounded'),
                stable_first_rescues_and_damage={arm:dict(
                    rescues=dict(Counter(r[arm+'_pre_direct'] for r in stable
                                         if r[arm+'_pre_direct'] != 1 and r[arm+'_direct'] == 1)),
                    damage=dict(Counter(r[arm+'_direct'] for r in stable
                                        if r[arm+'_pre_direct'] == 1 and r[arm+'_direct'] != 1))) for arm in ARMS})


def main():
    from rdkit import rdBase
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK/'paired')
    parser.add_argument('--summary', type=Path, default=VAL/'v169_forward_sensitivity_20261214.json')
    parser.add_argument('--keys', type=Path, help='Use precomputed official identities after validating every key')
    parser.add_argument('--out', type=Path, default=VAL/'v169_forward_identity_check_20261214.json')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summary = json.loads(args.summary.read_bytes())
    rows,_ = lock_queries()
    paths = [args.work/n for n in ('submission_pre_neon17.csv','submission.csv')]
    hashes = [digest(p.read_bytes()) for p in paths]
    assert hashes == [summary['inference'][k+'_sha256'] for k in ('before','after')]
    structures = {s for r in rows for s in [r['truth_smiles'],*r['ordered_smiles'][:25]]}
    if args.keys:
        cache = json.loads(args.keys.read_bytes())
        assert cache['rdkit'] == rdBase.rdkitVersion and not cache['mismatch']
        assert cache['identity'] == digest((ROOT/'src/inference/mist_channel.py').read_bytes())
        identity = cache['keys']
    else:
        identity = {s:official_key14(s) for s in sorted(structures)}
    assert set(identity) == structures and rdBase.rdkitVersion == '2026.03.3'
    groups = rescore(rows, identity, *map(read_rows,paths))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), rdkit=rdBase.rdkitVersion,
                  scope='Recompute final ranks from canonical structures and recheck the identity-stable subset. No fitting.',
                  n_structures=len(identity), csv_sha256=hashes, summary_sha256=digest(args.summary.read_bytes()),
                  identity_sha256=digest(json.dumps(identity, sort_keys=True).encode()),
                  script_sha256=digest(Path(__file__).read_bytes()), mismatches=0,
                  tiers={tier:verify(group,summary['tiers'][tier]) for tier,group in groups.items()},
                  limits='Same cached membership and measured spectra. Control preserves rank one. No new independent holdout.')
    data = json.dumps(report,allow_nan=False,indent=2).encode()
    with args.out.open('xb') as f:
        f.write(data)
    print('Verified',len(identity),'unique structures',digest(data))
    for tier,info in report['tiers'].items():
        check = info['stable_final']
        print(tier,info['stable_n'],check['delta_MRR@25'],check['first_changes'],info['stable_first_rescues_and_damage'])


if __name__=='__main__':
    main()
