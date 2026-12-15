"""Retrain a 79-feature comparator on exactly the disjoint D2 lists used for isomer choice.

This measures the ranker architecture with a fixed sample and fixed upstream
protections. The original all-tier models have seen the reserved structures.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'
import lightgbm as lgb
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_isomer_kernel import EVAL, EVAL_SHA
from scripts.evaluate_isomer_choice import (DIR, TIERS, VAL, checked, compare, digest, fingerprint_map,
                                            inputs, load_rows, predict, spectrum_meta, z)

INFER = ROOT/'artifacts/swarm_v165_bundle/meta_ranker_infer_v2.py'
TRAIN = ROOT/'scripts/export_swarm_v165_v167_bundles.py'
CACHE = ROOT/'artifacts/scratch/swarm_meta_ranker_cache.pkl'
LOGITS = ROOT/'artifacts/scratch/d2_per_spec_logits_np.npz'
HASHES = {INFER:'3237299b19922446c79f90cb11d1fb938dcf202832877e06fde0803862fc2fe8',
          TRAIN:'f030db1c2bc405cfc34e12df031ca04bec67093eb08ccd16a8074d47861d0379',
          CACHE:'2d4fd9757fec82410b44b0f2554692d520e834e09b1d22f766c00c514008b27d',
          LOGITS:'a9353beba322907e948343f490abcafac0ad31039ae6c5dd07cbdbb96b321f91'}


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {('numpy._core.numeric', '_frombuffer'), ('numpy', 'dtype')}:
            return super().find_class(module, name)
        raise ValueError('Unexpected object in numeric cache')


def load_features(rows):
    for path, h in HASHES.items():
        if digest(path.read_bytes()) != h:
            raise ValueError(path)
    spec = importlib.util.spec_from_file_location('isomer_compare_79', INFER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    # Extract only the original network class, avoiding unrelated training-time I/O.
    cls = next(n for n in ast.parse(TRAIN.read_bytes()).body if isinstance(n, ast.ClassDef) and n.name=='SetRankerNetTrain')
    scope = dict(nn=torch.nn, torch=torch, np=np)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(TRAIN), 'exec'), scope)
    raw = ArrayReader(io.BytesIO(CACHE.read_bytes())).load()
    ref, specs = inputs()
    meta = spectrum_meta(specs)
    logits = {}
    with np.load(LOGITS, allow_pickle=False) as data:
        for k,i,s in zip(data['qks'],data['sis'],data['logits'],strict=True):
            logits[(str(k),int(i))] = s
    fp = fingerprint_map({s for r in rows if r['score_id'] is not None for s in r['top']})
    from casmi import chem
    for r,c,b in zip(rows,raw,ref,strict=True):
        assert r['mid']==c['mid']==b['mid'] and c['keys25']==b['ordered_official_keys'][:25]
        if r['score_id'] is None or r['c2']:
            continue
        q = c['raw_key']
        tags = [(1. if s['adduct'].endswith('+') else -1., chem.adduct_index(s['adduct']),
                 s['ce_bins10'][0] if s['ce_bins10'] else None) for s in meta[q]]
        lg = np.stack([logits[q,i] for i in range(len(tags))])
        f = np.stack([fp[s] for s in r['top']])
        extra = helper.compute_d2_e1_from_logits(tags, lg, f, np.ones(len(f),dtype=bool))
        r['x79'], _, r['edge'] = helper.build_features_v2(r['top'], c['cos8'], c['jn4'], c['d2_tan'], c['d2_cos'],d2_e1=extra)
    return scope['SetRankerNetTrain']


def fit79(train, test, net_type, export=None):
    lengths = [len(r['top']) for r in train]
    x = np.vstack([r['x79'] for r in train])
    v = np.vstack([r['x79'] for r in test])
    y = np.concatenate([(np.arange(len(r['top']))==r['old']-1).astype(np.int32) for r in train])
    assert sum(y)==len(train) and x.shape[1]==79
    lgb_args = dict(n_estimators=250,learning_rate=.03,num_leaves=15,min_child_samples=40,
                    subsample=.8,colsample_bytree=.8,reg_lambda=2.,random_state=42,verbose=-1,n_jobs=2)
    rk = lgb.LGBMRanker(objective='lambdarank',**lgb_args).fit(x,y,group=lengths)
    cl = lgb.LGBMClassifier(**lgb_args).fit(x,y)
    lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.2,max_iter=1000)).fit(x,y)
    mlp = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64,32),alpha=.2,max_iter=200,random_state=42,early_stopping=True)).fit(x,y)
    tab = [rk.booster_.predict(v, num_threads=2), cl.booster_.predict(v, num_threads=2),
           lr.predict_proba(v)[:,1], mlp.predict_proba(v)[:,1]]
    scale = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(x)
    def batch(records, flat):
        size = len(records)
        X = np.zeros((size,25,79),np.float32)
        edges = np.zeros((size,25,25,3),np.float32)
        pad = np.ones((size,25),bool)
        pos = 0
        for i,r in enumerate(records):
            k = len(r['top'])
            X[i,:k] = flat[pos:pos+k]
            edges[i,:k,:k] = r['edge']
            pad[i,:k] = False
            pos += k
        assert pos==len(flat)
        return [torch.as_tensor(a,device='cuda') for a in (X,edges,pad)]
    tr = batch(train, scale.transform(x))
    va = batch(test, scale.transform(v))
    target = torch.tensor([r['old']-1 for r in train],device='cuda')
    logit = np.zeros((len(test),25))
    states = []
    for sd in range(5):
        torch.manual_seed(100+sd)
        model = net_type().cuda()
        opt = torch.optim.AdamW(model.parameters(),lr=.0015, weight_decay=.025)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,40)
        rng = np.random.default_rng(100+sd)
        for _ in range(40):
            perm = rng.permutation(len(train))
            for offset in range(0,len(train),64):
                idx = torch.as_tensor(perm[offset:offset+64],device='cuda')
                bx,be,pad = [a[idx] for a in tr]
                ty = target[idx]
                probs = model(bx,be,pad).masked_fill(pad,-1e9)
                best = probs.gather(1, ty[:,None])[:,0]
                hard = probs.scatter(1,ty[:,None],-1e9).max(dim=1).values
                loss = torch.nn.functional.cross_entropy(probs,ty)+.25*torch.nn.functional.softplus(.5-best+hard).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        if export is not None:
            states.append({k: v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()})
        with torch.inference_mode():
            for i in range(0,len(test),64):
                logit[i:i+64] += model(*(a[i:i+64] for a in va)).cpu().numpy()/5.
    pos = 0
    for i,r in enumerate(test):
        k = len(r['top'])
        t = sum(w*z(a[pos:pos+k]) for w,a in zip((.35,.35,.15,.15),tab))
        r['score79'] = .75*t+.25*z(logit[i,:k])
        assert np.isfinite(r['score79']).all()
        pos += k
    if export is not None:
        export(rk, cl, lr, mlp, scale, states)


def evaluate():
    ev = checked(EVAL,EVAL_SHA)
    rows, names, _ = load_rows(DIR/'energy.npz')
    net_type = load_features(rows)
    out = dict(utc=datetime.now(timezone.utc).isoformat(), baseline='v162 proxy with C2a protection',
               change='Retrain the v165 ranker family on the exact D2 molecules used for v168.',
               groups={}, hashes={p.name:h for p,h in HASHES.items()}, reference=EVAL_SHA,
               script=digest(Path(__file__).read_bytes()), kernel_version=None, submission_ref=None, kaggle_score=None,
               limits=['Comparator uses D2 only. Its original multi-tier fit would train on reserved identities.',
                       'Original cached 12 channels and original 79-feature D2 inputs. CE-restored singles for v168.',
                       'Identical candidate lists and protected upstream picks. No hidden observations.',
                       'Both models depend on public checkpoints with uncertain training exposure.'])
    by_group = {}
    for split, plan in ev['fits'].items():
        tr_keys, te_keys = set(plan['train_keys']),set(plan['test_keys'])
        train = [r for r in rows if r['q']['key'] in tr_keys and r['tier']=='D2']
        test = [r.copy() for r in rows if r['q']['key'] in te_keys]
        assert len(train)==plan['n_fit'] and not tr_keys & te_keys
        assert not set().union(*(r['q']['candidates'] for r in train)) & set().union(*(r['q']['candidates'] for r in test))
        assert all(r['eligible'] and r['q']['stable'] for r in train)
        print(split, len(train), len(test),flush=True)
        fit79(train,[r for r in test if 'x79' in r],net_type)
        for r in test:
            r['choice'] = predict(r, names, plan['weights']['full'])
            r['r79'] = r['same79'] = r['base']
            r['has79'] = 'score79' in r
            if r['has79']:
                score = r['score79'].copy()
                score[0] += .35
                r['r79'] = sorted(r['orig'],key=lambda j:-score[j])
                if r['eligible']:
                    first = next(j for j in r['r79'] if r['same'][j])
                    r['same79'] = [first]+[j for j in r['r79'] if j!=first]
        group = 'oof' if split.startswith('scaffold_') else split
        by_group.setdefault(group,[]).extend(test)
    for g, tests in by_group.items():
        out['groups'][g] = {}
        for tier in TIERS:
            cohort = [r for r in tests if r['tier']==tier]
            assert len({r['q']['key'] for r in cohort}) == len(cohort)
            metrics = {k:compare(cohort, 'base', k,'has79' if k=='r79' else 'eligible') for k in ('r79','same79','choice')}
            metrics['vs_choice'] = compare(cohort,'choice','r79','has79')
            metrics['stable_vs_choice'] = compare([r for r in cohort if r['q']['stable']], 'choice','r79','has79')
            out['groups'][g][tier] = metrics
            print(g,tier,{k:round(m['delta_MRR@25'],5) for k,m in metrics.items()},'wins/loss',metrics['r79']['rescues_total'],metrics['r79']['rank1_damage'],flush=True)
    out['decision'] = 'KEEP for comparison only. No deployed weights from this study.'
    return out


if __name__ == '__main__':
    path = VAL/'isomer_79_matched_20261214.json'
    if path.exists():
        raise FileExistsError(path)
    output = json.dumps(evaluate(), indent=2,allow_nan=False).encode()
    with path.open('xb') as f:
        f.write(output)
    print(digest(output))
