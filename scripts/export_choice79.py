"""Export only the chemical-family-disjoint fit, then verify against its held-out predictions."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_isomer_holdouts import (DIR, EVAL, EVAL_SHA, INFER, TIERS, VAL, checked, compare,
                                              digest, fit79, load_features, load_rows)
import numpy as np
import torch

BUNDLE = ROOT/'artifacts/choice79_v169'
DATASET = 'abhishek6545/casmi26-choice79-v169'
REPORT = VAL/'isomer_79_matched_20261214.json'
MATCHED = 'fdf94686842c560068aed030634dd1cb7067d61c46e32eaa13f09776dd248456'


def freeze(path, rk, cl, lr, mp, scale, states):
    arrays = {name:np.frombuffer(tree.booster_.model_to_string().encode(), dtype=np.uint8)
              for name,tree in [('rk',rk), ('cl',cl)]}
    for key, pipe in [('lr',lr), ('mp',mp), ('net',scale)]:
        arrays.update({key+'med':pipe[0].statistics_,key+'mu':pipe[1].mean_,key+'sd':pipe[1].scale_})
    arrays.update(lr_w=lr[-1].coef_[0],lr_b=lr[-1].intercept_)
    assert len(mp[-1].coefs_)==3 and len(states)==5
    for i,(w,b) in enumerate(zip(mp[-1].coefs_,mp[-1].intercepts_,strict=True)):
        arrays.update({f'mp_w{i}':w,f'mp_b{i}':b})
    for i,state in enumerate(states):
        arrays.update({f'net{i}_{k}':v for k,v in state.items()})
    assert all(a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in arrays.values())
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def export(folder):
    plan = checked(EVAL,EVAL_SHA)['fits']['d2_reserved']
    comparison = checked(REPORT,MATCHED)
    tr, te = set(plan['train_keys']),set(plan['test_keys'])
    assert len(tr)==285 and len(te)==125 and tr.isdisjoint(te)
    records,_,_ = load_rows(DIR/'energy.npz')
    net = load_features(records)
    train = [r for r in records if r['tier']=='D2' and r['q']['key'] in tr]
    test = [r for r in records if r['q']['key'] in te]
    for f in ['key','formula','scaffold']:
        assert {r['q'][f] for r in train}.isdisjoint(r['q'][f] for r in test)
    assert set().union(*(r['q']['candidates'] for r in train)).isdisjoint(set().union(*(r['q']['candidates'] for r in test)))
    assert all(r['q']['stable'] and r['q']['split']!='lock' and r['eligible'] for r in train)
    assert len(test)==375 and len(train)==285
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=False,parents=True)
    weights = folder/'choice79.npz'
    fit79(train, [r for r in test if 'x79' in r], net, lambda *x:freeze(weights,*x))
    feature_src = INFER.read_text(encoding='utf-8').split('class SwarmMetaRankerV2:')[0]
    src = feature_src + (ROOT/'src/inference/choice79.py').read_text(encoding='utf-8')
    ns = {'__name__':'choice79_frozen'}
    exec(compile(src,'choice79.py','exec'),ns)
    model = ns['Choice79'](weights)
    err = 0.
    for r in test:
        r['exported'] = r['base']
        r['has79'] = 'x79' in r
        if r['has79']:
            pred = model.score(r['x79'], r['edge'])
            err = max(err, float(np.max(np.abs(pred-r['score79']))))
            pred[0] += .35
            native = r['score79'].copy()
            native[0] += .35
            r['exported'] = np.argsort(-pred,kind='stable').tolist()
            assert r['exported'] == np.argsort(-native,kind='stable').tolist()
    assert err < 1e-4, err
    metrics = {}
    for tier in TIERS:
        subset = [r for r in test if r['tier']==tier]
        metrics[tier] = compare(subset,'base','exported','has79')
        before = comparison['groups']['d2_reserved'][tier]['r79']
        assert abs(metrics[tier]['delta_MRR@25']-before['delta_MRR@25'])<1e-9
        print(tier, metrics[tier]['delta_MRR@25'], flush=True)
    (folder/'choice79.py').write_bytes(src.encode())
    meta = dict(id=DATASET,title='CASMI26 Choice79 v169',licenses=[{'name':'other'}])
    (folder/'dataset-metadata.json').write_bytes(json.dumps(meta,indent=2).encode())
    report = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='Iter17 local control', change='Frozen D2-only set ranker',
                  dataset=DATASET, n_train=len(train), n_reserved=len(te), n_orders=len(test), n_evaluated=sum(r['has79'] for r in test),
                  max_score_difference=err, ranking_mismatches=0, metrics=metrics, decision='KEEP for offline verification',
                  constraints='Disjoint official query, generic Murcko scaffold, truth formula, top-25 candidate unions across DC/D1/D2.',
                  evaluation=EVAL_SHA, comparison=MATCHED, script=digest(Path(__file__).read_bytes()),
                  trainer=digest((ROOT/'scripts/compare_isomer_holdouts.py').read_bytes()),
                  files={p.name:digest(p.read_bytes()) for p in folder.iterdir()}, kernel_version=None,submission_ref=None,kaggle_score=None)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=BUNDLE)
    parser.add_argument('--receipt',type=Path,default=VAL/'v169_export_20261214.json')
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    record = export(args.bundle)
    payload = json.dumps(record,indent=2,allow_nan=False).encode()
    with args.receipt.open('xb') as f:
        f.write(payload)
    print('parity',record['max_score_difference'],record['files'],digest(payload))
