"""Diagnose WHY the 12-model GBDT meta-ranker scores 0.98 MRR on the blinded
timsTOF holdout while the deployed gated fusion scores 0.61.

If the GBDT's edge is genuine channel information the gated fusion discards
(the gated fusion ignores `frag` entirely), it is deployable. If the edge comes
from a feature that leaks the truth's identity despite library blinding (e.g.
a query-derived fingerprint similarity), the 0.98 is memorization and must be
discarded.

Output: for each molecule, the rank of the true candidate under every single
feature column of the 31-feature schema, plus the GBDT and gated ranks.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_timstoof_ordering import (blind_library, enable_local_fpnet,  # noqa: E402
                                      load_cached, load_kernel)

FEAT_NAMES = [
    'lv', 'lv_rank', 'lv_max', 'lv_diff', 'lv_pos',
    'ap', 'ap_rank', 'ap_max', 'ap_diff',
    'a1', 'best_tan', 'top_tan', 'mean_tan', 'top_sim',
    'log_nc',
    'fp_z', 'fp_rank', 'fp_diff', 'fp_norm_z', 'fp_norm_rank', 'fp_top1',
    'frag', 'frag_rank', 'frag_diff', 'frag_z',
    'x_lv', 'x_ap', 'agree', 'agree_a', 'agree_lvmax', 'corr',
]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    rankers = K.fit_bagged_meta_rankers()

    q = pd.read_parquet('artifacts/timstoof_holdout/queries.parquet')
    recs = [json.loads(l) for l in open('artifacts/timstoof_holdout/records.jsonl')]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(
        L, rep, rep_key, rep_nm, [r['key14'] for r in recs])
    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:n]
    CFG = K.CFG
    N = K.N_FEAT

    feat_rank1 = np.zeros(N, np.int32)
    feat_rank = {j: [] for j in range(N)}
    gbdt_ranks, gated_ranks, frag_ranks, fpreal_ranks = [], [], [], []
    rows = []

    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.rsplit('_', 1)[0])
        if rec is None:
            continue
        nms = sub['nm'].values[np.isfinite(sub['nm'].values)]
        target_cal = float(np.median(nms)) * (1.0 - CFG.PPM_OFFSET / 1e6)
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]
        lib_hits = K.search_library_direct(L, specs, target_cal)
        analog_hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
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
        zlog = K.predict_model_logits(sub)
        cfp = pool.fps(cand)
        lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand], np.float32)
        ion_values = np.asarray([1.0 if str(m).lower().startswith('positive') else -1.0
                                 for m in sub.ionization_mode])
        ion_mode = 1.0 if float(np.mean(ion_values)) >= 0.0 else -1.0
        fsc = K.compute_fragmentation_scores(
            [pool.smiles[c] for c in cand], specs, ion_mode)
        X = K.assemble_features(cfp, lv, afp, sims, zlog, fsc)
        X = X[:, :N]

        tk = rec['key14']
        cand_keys = [str(x) for x in pool.keys[cand]]
        if tk not in cand_keys:
            print('  truth absent, skipping %s' % mid)
            continue
        ti = cand_keys.index(tk)

        # per-feature ranks
        for j in range(N):
            col = X[:, j]
            order = np.argsort(-col, kind='mergesort')
            pos = int(np.where(order == ti)[0][0]) + 1
            feat_rank[j].append(pos)
            if pos == 1:
                feat_rank1[j] += 1

        sc_gbdt = np.mean([clf.predict_proba(X)[:, 1] for clf in rankers], axis=0)
        gbdt_ranks.append(int(np.where(np.argsort(-sc_gbdt, kind='mergesort') == ti)[0][0]) + 1)

        d_max = float(lv.max()) if len(lv) else 0.0
        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9)
                   * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        sc_gated = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)
        gated_ranks.append(int(np.where(np.argsort(-sc_gated, kind='mergesort') == ti)[0][0]) + 1)

        frag_ranks.append(int(np.where(np.argsort(-X[:, 22], kind='mergesort') == ti)[0][0]) + 1)
        fpreal_ranks.append(int(np.where(np.argsort(-X[:, 15], kind='mergesort') == ti)[0][0]) + 1)
        rows.append(dict(mid=mid, n_cand=len(cand), gbdt=gbdt_ranks[-1], gated=gated_ranks[-1],
                         frag=frag_ranks[-1], fp_z=fpreal_ranks[-1],
                         lv_max=d_max, frag_truth=float(X[ti, 22]),
                         fp_z_truth=float(X[ti, 15])))
        print('  [%d] %s n=%d gbdt=%d gated=%d frag=%d fp_z=%d lvmax=%.3f'
              % (gi, mid, len(cand), gbdt_ranks[-1], gated_ranks[-1],
                 frag_ranks[-1], fpreal_ranks[-1], d_max), flush=True)

    print('\n=== per-feature: fraction of molecules where truth is rank 1 ===')
    m = len(gbdt_ranks)
    for j in range(N):
        print('  %2d %-14s rank1=%4.2f  median_rank=%5.1f'
              % (j, FEAT_NAMES[j], feat_rank1[j] / max(m, 1),
                 float(np.median(feat_rank[j])) if feat_rank[j] else -1))

    def summ(name, a):
        a = np.array(a)
        rr = np.array([1.0 / x if 1 <= x <= 25 else 0.0 for x in a])
        print('%-8s MRR=%6.4f  R1=%.3f  meanrank=%.2f' % (name, rr.mean(), (a == 1).mean(), a.mean()))
    print('\n=== arm summary (n=%d) ===' % m)
    summ('gbdt', gbdt_ranks)
    summ('gated', gated_ranks)
    summ('frag', frag_ranks)
    summ('fp_z', fpreal_ranks)
    json.dump(dict(rows=rows, elapsed=time.time() - t0),
              open('artifacts/validation/diagnose_gbdt_blind_signal.json', 'w'), indent=2)
    print('saved. total %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
