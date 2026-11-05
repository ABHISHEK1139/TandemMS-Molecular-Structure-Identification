"""Ordering experiments on the blinded timsTOF holdout.

Population: 400 timsTOF train molecules (same instrument as the hidden test),
ground truth known, candidate crowding median 99 = exact competition match,
reference library BLINDED so no query spectrum can match itself. That reproduces
the ~84% Class-2 regime the test set is actually in.

Tests one mechanism at a time against the frozen V30 fusion, and reports
rescues (2->1, 3->1, 4->1, 5->1) and rank-1 damage separately, because a change
that lifts MRR by shuffling is not a win.

Mechanism under test first: the published failure mode of analog scoring is that
it peaks on NEAR-DUPLICATES of the donor analog, while the true molecule is
usually a DERIVATIVE. So the similarity kernel itself may be mis-shaped: a
Tanimoto that monotonically rewards closeness over-rewards the duplicate tail.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_timstoof_ordering import (CACHE, blind_library,  # noqa: E402
                                      enable_local_fpnet, load_cached,
                                      load_kernel)


def analog_sim_variant(cfp, afp, sims, cfg):
    """Weighted max Tanimoto to any analog, with a shape parameter.

    cfg['mode'] == 'base'      -> tanimoto * sim^2   (shipped)
    cfg['mode'] == 'penalise'  -> tanimoto * sim^2 * penalty(tanimoto)
       where penalty suppresses the near-duplicate tail that analog search
       over-selects, without touching genuinely distinct candidates.
    cfg['peak'] is the Tanimoto above which duplication is penalised.
    """
    if afp is None or len(sims) == 0:
        return np.zeros(len(cfp), np.float32)
    af = np.asarray(afp, np.float32)
    cf = np.asarray(cfp, np.float32)
    inter = af @ cf.T
    union = af.sum(1)[:, None] + cf.sum(1)[None, :] - inter
    tan = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)
    w = np.clip(np.asarray(sims, np.float32), 0, None) ** 2
    if cfg['mode'] == 'base':
        return (tan * w[:, None]).max(axis=0).astype(np.float32)
    peak = cfg.get('peak', 0.85)
    strength = cfg.get('strength', 0.5)
    pen = np.where(tan > peak, 1.0 - strength * (tan - peak) / max(1e-9, 1 - peak),
                   1.0).astype(np.float32)
    return (tan * pen * w[:, None]).max(axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--holdout', default='artifacts/timstoof_holdout')
    ap.add_argument('--out', default='artifacts/validation/'
                                    'timstoof_ordering_experiments.json')
    args = ap.parse_args()

    K = load_kernel()
    import torch
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG

    q = pd.read_parquet('%s/queries.parquet' % args.holdout)
    recs = [json.loads(l) for l in open('%s/records.jsonl' % args.holdout)]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(
        L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:args.n]
    print('scoring %d molecules' % len(mols))

    variants = {
        'base (V30)': {'mode': 'base'},
        'analog-penalise p0.85 s0.5': {'mode': 'penalise', 'peak': 0.85,
                                       'strength': 0.5},
        'analog-penalise p0.85 s1.0': {'mode': 'penalise', 'peak': 0.85,
                                       'strength': 1.0},
        'analog-penalise p0.75 s0.5': {'mode': 'penalise', 'peak': 0.75,
                                       'strength': 0.5},
        'analog-penalise p0.95 s0.5': {'mode': 'penalise', 'peak': 0.95,
                                       'strength': 0.5},
    }

    results = {v: {'rank': []} for v in variants}
    cov = []
    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        if rec is None:
            continue
        nms = sub['nm'].values[np.isfinite(sub['nm'].values)]
        if not len(nms):
            continue
        target_cal = float(np.median(nms)) * (1.0 - CFG.PPM_OFFSET / 1e6)
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities)
                 for r in sub.itertuples()]
        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(
            L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in analog_hits:
            i = pool.k2i.get(kk, -1)
            if i >= 0:
                ids.append(i)
                sims_l.append(ss)
        afp = pool.fps(np.array(ids)) if ids else None
        sims = np.array(sims_l, np.float32)
        cand = pool.window(target_cal, CFG.PPM_WIN)
        if not len(cand):
            cand = pool.window(target_cal, CFG.PPM_FALLBACK)
        if not len(cand):
            continue
        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        ion_values = np.asarray(
            [1.0 if str(m).lower().startswith('positive') else -1.0
             for m in sub.ionization_mode])
        ion_mode = 1.0 if float(np.mean(ion_values)) >= 0 else -1.0
        fsc = K.compute_fragmentation_scores(
            [pool.smiles[c] for c in cand], specs, ion_mode)
        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9)
                   * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        d_max = float(lv.max()) if len(lv) else 0.0
        tk = rec['key14']
        cov.append(int(tk in set(str(x) for x in pool.keys[cand])))
        for name, cfg in variants.items():
            ap_vec = analog_sim_variant(cfp, afp, sims, cfg)
            sc = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)
            order = np.argsort(-sc, kind='mergesort')
            keys = [str(x) for x in pool.keys[cand][order]]
            results[name]['rank'].append(keys.index(tk) + 1 if tk in keys else -1)
        if (gi + 1) % 40 == 0:
            print('  %d/%d' % (gi + 1, len(mols)), flush=True)

    print('\n=== ORDERING EXPERIMENTS (blinded timsTOF, n=%d) ===' % len(cov))
    print('candidate-pool coverage: %.4f' % np.mean(cov))
    base_ranks = results['base (V30)']['rank']
    print('%-28s %7s %8s %8s %9s %9s' %
          ('variant', 'MRR@25', 'R@1', 'R@25', 'meanRank', 'delta'))
    print('-' * 78)
    summary = {}
    for name in variants:
        rk = np.array(results[name]['rank'])
        rr = np.array([1.0 / x if 1 <= x <= 25 else 0.0 for x in rk])
        pos = rk[rk > 0]
        mr = float(pos.mean()) if len(pos) else float('nan')
        r1 = float((rk == 1).mean())
        r25 = float(((rk >= 1) & (rk <= 25)).mean())
        d = float(rr.mean() - np.mean([1.0 / x if 1 <= x <= 25 else 0.0
                                       for x in base_ranks]))
        print('%-28s %7.4f %8.4f %8.4f %9.2f %+9.4f'
              % (name, rr.mean(), r1, r25, mr, d))
        resc = {('%d->1' % k): int(((rk == 1) & (np.array(base_ranks) == k)).sum())
                for k in (2, 3, 4, 5)}
        dmg = int(((rk != base_ranks) & (rk > base_ranks) & (base_ranks == 1)).sum())
        summary[name] = {'MRR25': float(rr.mean()), 'R1': r1, 'R25': r25,
                         'mean_rank_in_pool': mr, 'delta': d,
                         'rescues': resc, 'rank1_damage': dmg}
    json.dump({'n': len(cov), 'coverage': float(np.mean(cov)),
               'summary': summary,
               'ranks': {k: v['rank'] for k, v in results.items()}},
              open(args.out, 'w'), indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()