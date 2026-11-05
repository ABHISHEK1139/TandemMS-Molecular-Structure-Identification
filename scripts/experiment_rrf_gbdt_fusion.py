"""Experiment: Reciprocal Rank Fusion (RRF) between GBDT Meta-Ranker and Gated Physical Fusion.

Tests the hypothesis:
The 12-fold Bagged GBDT Meta-Ranker (trained on 31 non-linear feature interactions) and the
Continuous Gated Physical Evidence Fusion (mass + library + analog + FPNet) have distinct
inductive biases and error modes. Fusing their within-pool candidate rankings via
Reciprocal Rank Fusion (RRF):
    Score(c) = 1.0 / (KRR + Rank_GBDT(c)) + ALPHA / (KRR + Rank_Gated(c))
rescues model-specific ranking blunders and pushes the true candidate toward Rank 1.

Evaluated on the blinded timsTOF ordering holdout (n=200, 100% test instrument match,
reference library blinded to reproduce Class-2 regime).
Reports MRR@25, Recall@1, Recall@5, Recall@25, rescues, and rank-1 damage.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_timstoof_ordering import (CACHE, blind_library,  # noqa: E402
                                      enable_local_fpnet, load_cached,
                                      load_kernel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--holdout', default='artifacts/timstoof_holdout')
    ap.add_argument('--out', default='artifacts/validation/timstoof_rrf_experiments.json')
    args = ap.parse_args()

    t0 = time.time()
    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG
    N_FEAT = K.N_FEAT

    print("Fitting 12-fold bagged GBDT meta-rankers...")
    rankers = K.fit_bagged_meta_rankers()
    print("Rankers ready.")

    q = pd.read_parquet(f'{args.holdout}/queries.parquet')
    recs = [json.loads(l) for l in open(f'{args.holdout}/records.jsonl')]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(
        L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:args.n]
    print(f'Scoring {len(mols)} molecules across RRF configurations...')

    # RRF variants:
    # We compare:
    # 1. Base GBDT alone (V30 deployed ranker)
    # 2. Base Gated Physical Fusion alone
    # 3. RRF blends with KRR=3, 10, 30 and ALPHA in [0.4, 0.6, 0.8, 1.0, 1.2]
    alphas = [0.4, 0.6, 0.8, 1.0, 1.2]
    krrs = [3.0, 10.0, 30.0]

    variants = {
        'gbdt_only (V30)': ('single', 'gbdt'),
        'gated_fusion_only': ('single', 'gated'),
    }
    for krr in krrs:
        for alpha in alphas:
            variants[f'rrf_krr{int(krr)}_a{alpha:.1f}'] = ('rrf', krr, alpha)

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

        # Compute Gated Fusion Score
        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9)
                   * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        d_max = float(lv.max()) if len(lv) else 0.0
        sc_gated = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        # Compute GBDT Ranker Score
        ion_values = np.asarray(
            [1.0 if str(m).lower().startswith('positive') else -1.0
             for m in sub.ionization_mode])
        ion_mode = 1.0 if float(np.mean(ion_values)) >= 0.0 else -1.0
        fsc = K.compute_fragmentation_scores(
            [pool.smiles[c] for c in cand], specs, ion_mode)
        X_raw = K.assemble_features(cfp, lv, afp, sims, zlog, fsc)
        if X_raw.shape[1] >= N_FEAT:
            X = X_raw[:, :N_FEAT]
        else:
            X = np.pad(X_raw, ((0, 0), (0, N_FEAT - X_raw.shape[1])))
        sc_gbdt = np.mean([clf.predict_proba(X)[:, 1] for clf in rankers], axis=0)

        # Compute 1-based ranks for both models
        # rank 1 is highest score
        order_gbdt = np.argsort(-sc_gbdt, kind='mergesort')
        ranks_gbdt = np.empty(len(cand), dtype=np.int32)
        ranks_gbdt[order_gbdt] = np.arange(1, len(cand) + 1)

        order_gated = np.argsort(-sc_gated, kind='mergesort')
        ranks_gated = np.empty(len(cand), dtype=np.int32)
        ranks_gated[order_gated] = np.arange(1, len(cand) + 1)

        tk = rec['key14']
        cand_keys = [str(x) for x in pool.keys[cand]]
        cov.append(int(tk in cand_keys))

        for name, spec in variants.items():
            if spec[0] == 'single':
                if spec[1] == 'gbdt':
                    sorted_keys = [cand_keys[i] for i in order_gbdt]
                else:
                    sorted_keys = [cand_keys[i] for i in order_gated]
            else:
                _, krr, alpha = spec
                # RRF score: 1/(krr + rank_gbdt) + alpha/(krr + rank_gated)
                sc_rrf = (1.0 / (krr + ranks_gbdt)) + (alpha / (krr + ranks_gated))
                order_rrf = np.argsort(-sc_rrf, kind='mergesort')
                sorted_keys = [cand_keys[i] for i in order_rrf]

            results[name]['rank'].append(sorted_keys.index(tk) + 1 if tk in sorted_keys else -1)

        if (gi + 1) % 40 == 0:
            print(f'  {gi + 1}/{len(mols)} ({time.time()-t0:.0f}s)', flush=True)

    print(f'\n=== RRF EXPERIMENTS (blinded timsTOF, n={len(cov)}) ===')
    print(f'candidate-pool coverage: {np.mean(cov):.4f}')
    base_ranks = results['gbdt_only (V30)']['rank']
    print('%-26s %7s %8s %8s %9s %9s' %
          ('variant', 'MRR@25', 'R@1', 'R@25', 'meanRank', 'delta'))
    print('-' * 76)
    summary = {}
    for name in variants:
        rk = np.array(results[name]['rank'])
        rr = np.array([1.0 / x if 1 <= x <= 25 else 0.0 for x in rk])
        pos = rk[rk > 0]
        mr = float(pos.mean()) if len(pos) else float('nan')
        r1 = float((rk == 1).mean())
        r25 = float(((rk >= 1) & (rk <= 25)).mean())
        d = float(rr.mean() - np.mean([1.0 / x if 1 <= x <= 25 else 0.0 for x in base_ranks]))
        print('%-26s %7.4f %8.4f %8.4f %9.2f %+9.4f'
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
