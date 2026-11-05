"""Experiment: Measure the impact of the PubChem Popularity Prior (log1p substances + log1p pubmed)
on the blinded timsTOF ordering holdout.

Tests the hypothesis:
In natural products / metabolomics, isobaric/isomeric candidate pools contain many synthetically
conceivable or unverified structures. The PubChem Popularity Prior (number of substance deposits
and PubMed citations) provides an orthogonal literature-validation signal that breaks ties
in favor of authentic, verified molecules without modifying the candidate pool.

Evaluates against the frozen V30 baseline, reporting:
- MRR@25
- R@1, R@5, R@25
- Mean rank in pool
- Rescues (2->1, 3->1, 4->1, 5->1)
- Rank 1 damage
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


def load_popularity_map(csv_path='artifacts/ref_datasets/popularity/pool_popularity.csv'):
    print(f"Loading popularity prior from {csv_path}...")
    df = pd.read_csv(csv_path, usecols=['inchikey14', 'pop'])
    df = df.dropna().drop_duplicates('inchikey14')
    pop_map = dict(zip(df['inchikey14'], df['pop'].astype(np.float32)))
    print(f"Loaded popularity map for {len(pop_map):,} unique InChIKey14s.")
    return pop_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--holdout', default='artifacts/timstoof_holdout')
    ap.add_argument('--pop_csv', default='artifacts/ref_datasets/popularity/pool_popularity.csv')
    ap.add_argument('--out', default='artifacts/validation/timstoof_popularity_experiments.json')
    args = ap.parse_args()

    pop_map = load_popularity_map(args.pop_csv)

    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG

    q = pd.read_parquet(f'{args.holdout}/queries.parquet')
    recs = [json.loads(l) for l in open(f'{args.holdout}/records.jsonl')]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(
        L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:args.n]
    print(f'Scoring {len(mols)} molecules across popularity configurations...')

    # Define test variants
    # Base V30 vs different values of POOLPOP_MU
    # Also test top-60 restricted vs all-candidate re-rank
    variants = {
        'base (V30)': {'mu': 0.0, 'scope': 'none'},
        'pop mu=0.05 (all)': {'mu': 0.05, 'scope': 'all'},
        'pop mu=0.10 (all)': {'mu': 0.10, 'scope': 'all'},
        'pop mu=0.15 (all)': {'mu': 0.15, 'scope': 'all'},
        'pop mu=0.20 (all)': {'mu': 0.20, 'scope': 'all'},
        'pop mu=0.10 (top60)': {'mu': 0.10, 'scope': 'top60'},
        'pop mu=0.15 (top60)': {'mu': 0.15, 'scope': 'top60'},
        'pop mu=0.20 (top60)': {'mu': 0.20, 'scope': 'top60'},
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

        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9)
                   * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        d_max = float(lv.max()) if len(lv) else 0.0

        tk = rec['key14']
        cand_keys = [str(x) for x in pool.keys[cand]]
        cand_pop = np.array([pop_map.get(k, 0.0) for k in cand_keys], dtype=np.float32)
        cov.append(int(tk in cand_keys))

        # Base V30 score
        base_sc = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        for name, cfg in variants.items():
            mu = cfg['mu']
            scope = cfg['scope']
            if mu == 0.0 or scope == 'none':
                sc = base_sc
                order = np.argsort(-sc, kind='mergesort')
                sorted_keys = [cand_keys[i] for i in order]
            elif scope == 'all':
                # Z-score base scores
                s_std = float(base_sc.std())
                s_mean = float(base_sc.mean())
                z_sc = (base_sc - s_mean) / (s_std + 1e-9) if s_std > 1e-9 else np.zeros_like(base_sc)
                f_sc = z_sc + mu * cand_pop
                order = np.argsort(-f_sc, kind='mergesort')
                sorted_keys = [cand_keys[i] for i in order]
            elif scope == 'top60':
                # Re-rank only top 60 base candidates
                base_order = np.argsort(-base_sc, kind='mergesort')
                top_k = min(60, len(base_order))
                top_idx = base_order[:top_k]
                tail_idx = base_order[top_k:]

                sub_sc = base_sc[top_idx]
                s_std = float(sub_sc.std())
                s_mean = float(sub_sc.mean())
                z_sc = (sub_sc - s_mean) / (s_std + 1e-9) if s_std > 1e-9 else np.zeros_like(sub_sc)
                f_sc = z_sc + mu * cand_pop[top_idx]
                reorder_sub = top_idx[np.argsort(-f_sc, kind='mergesort')]
                final_order = np.concatenate([reorder_sub, tail_idx])
                sorted_keys = [cand_keys[i] for i in final_order]

            results[name]['rank'].append(sorted_keys.index(tk) + 1 if tk in sorted_keys else -1)

        if (gi + 1) % 40 == 0:
            print(f'  {gi + 1}/{len(mols)}', flush=True)

    print(f'\n=== POPULARITY EXPERIMENTS (blinded timsTOF, n={len(cov)}) ===')
    print(f'candidate-pool coverage: {np.mean(cov):.4f}')
    base_ranks = results['base (V30)']['rank']
    print('%-25s %7s %8s %8s %9s %9s' %
          ('variant', 'MRR@25', 'R@1', 'R@25', 'meanRank', 'delta'))
    print('-' * 75)
    summary = {}
    for name in variants:
        rk = np.array(results[name]['rank'])
        rr = np.array([1.0 / x if 1 <= x <= 25 else 0.0 for x in rk])
        pos = rk[rk > 0]
        mr = float(pos.mean()) if len(pos) else float('nan')
        r1 = float((rk == 1).mean())
        r25 = float(((rk >= 1) & (rk <= 25)).mean())
        d = float(rr.mean() - np.mean([1.0 / x if 1 <= x <= 25 else 0.0 for x in base_ranks]))
        print('%-25s %7.4f %8.4f %8.4f %9.2f %+9.4f'
              % (name, rr.mean(), r1, r25, mr, d))
        resc = {f'{k}->1': int(((rk == 1) & (np.array(base_ranks) == k)).sum())
                for k in (2, 3, 4, 5)}
        dmg = int(((rk != base_ranks) & (rk > base_ranks) & (base_ranks == 1)).sum())
        summary[name] = {
            'MRR25': float(rr.mean()), 'R1': r1, 'R25': r25,
            'mean_rank_in_pool': mr, 'delta': d,
            'rescues': resc, 'rank1_damage': dmg
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({
        'n': len(cov),
        'coverage': float(np.mean(cov)),
        'summary': summary,
        'ranks': {k: v['rank'] for k, v in results.items()}
    }, open(args.out, 'w'), indent=2)
    print(f'\nsaved -> {args.out}')


if __name__ == '__main__':
    main()
