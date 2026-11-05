"""Head-to-head: continuous gated fusion vs the trained 31-feature GBDT ranker.

DISCOVERY. In the deployed kernel CFG.FUSION_MODE == "gated", so the scoring
branch is:

    if CFG.FUSION_MODE == "gated":
        p_ensemble = gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)
    else:
        p_ensemble = mean([clf.predict_proba(X) for clf in rankers])

The 31-feature bagged GBDT is TRAINED at startup (12 models, ~130 s) and then
never used. AGENTS.md describes the deployed system as a 31-feature ranker, which
is wrong about what actually ranks the candidates.

This measures both on the blinded timsTOF holdout so the choice is evidence-based
rather than inherited.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_timstoof_ordering import (blind_library, enable_local_fpnet,  # noqa: E402
                                      load_cached, load_kernel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--holdout', default='artifacts/timstoof_holdout')
    ap.add_argument('--out', default='artifacts/validation/'
                                    'fusion_vs_ranker_headtohead.json')
    args = ap.parse_args()

    K = load_kernel()
    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    CFG = K.CFG
    print('FUSION_MODE =', CFG.FUSION_MODE, '| N_FEAT =', K.N_FEAT)

    rankers = K.load_deployed_oof_rankers()
    if rankers is None:
        print('deployed OOF ranker not available locally; fitting V30 ranker')
        rankers = K.fit_bagged_meta_rankers()
    print('rankers: %d' % len(rankers))

    q = pd.read_parquet('%s/queries.parquet' % args.holdout)
    recs = [json.loads(l) for l in open('%s/records.jsonl' % args.holdout)]
    truth_by_mid = {r['key14']: r for r in recs}
    L, rep, rep_key, rep_nm = blind_library(
        L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:args.n]

    res = {'gated_fusion': [], 'gbdt31_ranker': [], 'ranker_plus_fusion': []}
    dm = []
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
        hits = K.search_analogs_shifted(L, specs, target_cal, rep, rep_key, rep_nm)
        ids, sims_l = [], []
        for kk, ss in hits:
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
        d_max = float(lv.max()) if len(lv) else 0.0
        dm.append(d_max)

        mass_ch = (-np.abs(pool.mass[cand] - target_cal) / max(target_cal, 1e-9)
                   * 1e6 / 100.0 + K.source_prior(pool.sources[cand]))
        ap_vec = K._analog_max_similarity(cfp, afp, sims)
        fpnet_vec = K._fpnet_z_scores(cfp, zlog)
        p_fuse = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)

        first_row = next(sub.itertuples())
        try:
            ce_value = float(np.mean(np.atleast_1d(first_row.collision_energy_ev)))
        except Exception:
            ce_value = 25.0
        X_raw = K.assemble_oof_features(
            cfp, lv, afp, sims, zlog, fsc, pool.mass[cand], target_cal,
            float(first_row.precursor_mz), ce_value, ion_values[0],
            pool.sources[cand])
        N = K.N_FEAT
        X = X_raw[:, :N] if X_raw.shape[1] >= N else np.pad(
            X_raw, ((0, 0), (0, N - X_raw.shape[1])))
        p_rank = np.mean([clf.predict_proba(X)[:, 1] for clf in rankers], axis=0)

        # rank-standardised blend so the two scales are comparable
        def zs(v):
            s = v.std()
            return (v - v.mean()) / s if s > 1e-9 else np.zeros_like(v)
        p_blend = 0.5 * zs(p_fuse) + 0.5 * zs(p_rank)

        tk = rec['key14']
        for name, sc in (('gated_fusion', p_fuse), ('gbdt31_ranker', p_rank),
                         ('ranker_plus_fusion', p_blend)):
            order = np.argsort(-sc, kind='mergesort')
            keys = [str(x) for x in pool.keys[cand][order]]
            res[name].append(keys.index(tk) + 1 if tk in keys else -1)
        if (gi + 1) % 40 == 0:
            print('  %d/%d' % (gi + 1, len(mols)), flush=True)

    print('\n=== FUSION vs RANKER (blinded timsTOF, n=%d) ===' % len(dm))
    print('%-22s %7s %7s %7s %9s' %
          ('scorer', 'MRR@25', 'R@1', 'R@25', 'meanRank'))
    print('-' * 58)
    summary = {}
    for name, rk in res.items():
        rk = np.array(rk)
        rr = np.array([1.0 / x if 1 <= x <= 25 else 0.0 for x in rk])
        pos = rk[rk > 0]
        print('%-22s %7.4f %7.4f %7.4f %9.2f'
              % (name, rr.mean(), (rk == 1).mean(),
                 ((rk >= 1) & (rk <= 25)).mean(),
                 pos.mean() if len(pos) else float('nan')))
        summary[name] = {'MRR25': float(rr.mean()), 'R1': float((rk == 1).mean()),
                         'R25': float(((rk >= 1) & (rk <= 25)).mean()),
                         'mean_rank': float(pos.mean()) if len(pos) else None}
    b = np.array(res['gated_fusion'])
    for name in ('gbdt31_ranker', 'ranker_plus_fusion'):
        r = np.array(res[name])
        resc = {('%d->1' % k): int(((r == 1) & (b == k)).sum())
                for k in (2, 3, 4, 5)}
        dmg = int(((b == 1) & (r > 1)).sum())
        summary[name]['rescues_vs_base'] = resc
        summary[name]['rank1_damage_vs_base'] = dmg
        print('\n%s vs base: rescues %s  rank-1 damage %d'
              % (name, resc, dmg))

    json.dump({'n': len(dm), 'd_max_mean': float(np.mean(dm)), 'summary': summary,
               'ranks': res}, open(args.out, 'w'), indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()