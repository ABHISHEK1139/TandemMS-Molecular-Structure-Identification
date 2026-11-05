"""Score the shipped V30 path on the timsTOF ordering holdout.

Answers the question the DC proxy could not: on a population that matches the
test instrument and is NOT calibrated to any score, what is the current mean rank
of the correct structure?

Expectation from the competition score: coverage 0.94 and score 0.314 imply mean
rank ~3.0. If this holdout instead reports ~1.4, the population is too easy and
is not a valid gate.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd


def load_kernel():
    """Import the packaged kernel as a REAL module.

    build_candidate_pool uses multiprocessing.Pool.map, which pickles the worker
    by module reference. Functions defined via exec() into a synthetic module
    cannot be pickled ("import of module 'kernelpkg' failed"), and spawned
    workers start with a clean sys.path, so the module must live in the working
    directory, not %TEMP% ("No module named ...cachebuild").
    """
    import importlib.util
    import shutil
    src = 'kaggle_submission_kernel/submission_script.py'
    dst = os.path.join(os.getcwd(), 'casmi_kernel_under_test.py')
    shutil.copyfile(src, dst)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    spec = importlib.util.spec_from_file_location('casmi_kernel_under_test', dst)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['casmi_kernel_under_test'] = mod
    spec.loader.exec_module(mod)
    return mod


def enable_local_fpnet(K):
    """Make the kernel's Kaggle-only model glob resolve to the local checkpoints.

    load_neural_ensemble() globs '/kaggle/input/**/fp_*.pt', which does not
    exist locally, so it silently returned None and the harness scored a
    3-channel pipeline with NO fingerprint channel. That is not the deployed
    model, and silently losing the dominant channel is exactly the class of bug
    that produced four fake zeros earlier in this project.
    """
    import glob as _glob
    local = os.path.abspath('artifacts/fp_models')
    real_glob = _glob.glob
    pattern = '/kaggle/input/**/fp_*.pt'

    def patched(pat, *a, **kw):
        if pat == pattern:
            hits = sorted(real_glob(os.path.join(local, 'fp_*.pt')))
            if not hits:
                raise FileNotFoundError(
                    'no local fp_*.pt in %s -- refusing to score without the '
                    'fingerprint channel' % local)
            print('local FPNet checkpoints: %d' % len(hits))
            return hits
        return real_glob(pat, *a, **kw)

    K.glob.glob = patched


def blind_library(L, rep, rep_key, rep_nm, holdout_keys):
    """Remove every reference spectrum belonging to a holdout molecule.

    Without this the holdout is degenerate: the query molecule's OWN spectra are
    in the reference library, so the direct channel matches them and the truth
    lands at rank 1 almost every time (measured MRR 0.983, mean rank 1.03 --
    exactly the D1 degeneracy the project already documented).

    The hidden test set is ~84% Class-2, meaning the truth has NO reference
    spectrum. Blinding the library reproduces that regime, which is the only way
    an ordering gate on this population means anything.

    The truth is still in the CANDIDATE POOL -- we are removing spectra, not
    structures -- so this measures ordering, not coverage.
    """
    import copy
    hold = set(str(k) for k in holdout_keys)
    ik = L['ik']
    keep = np.array([i for i in range(len(ik))
                     if not (str(ik[i]) in hold and ik[i])], dtype=np.int64)
    dropped = len(ik) - len(keep)
    off = L['off']
    lens = np.diff(off)
    new_off = np.concatenate([[0], np.cumsum(lens[keep])]).astype(off.dtype)
    newL = dict(L)
    newL['mz'] = L['mz'][
        np.concatenate([np.arange(off[i], off[i + 1]) for i in keep[:0]] or
                       [slice(None)])] if False else None
    # rebuild peak arrays by concatenating kept spectra
    mz_parts, it_parts = [], []
    for i in keep:
        mz_parts.append(L['mz'][off[i]:off[i + 1]])
        it_parts.append(L['it'][off[i]:off[i + 1]])
    newL['mz'] = np.concatenate(mz_parts) if mz_parts else L['mz'][:0]
    newL['it'] = np.concatenate(it_parts) if it_parts else L['it'][:0]
    newL['off'] = new_off
    newL['ik'] = ik[keep]
    newL['nm'] = L['nm'][keep]
    n_ok = int(newL['nm'].size)
    newL['n_ok'] = n_ok
    newL['snm'] = np.sort(newL['nm'][:n_ok])
    newL['order'] = np.argsort(newL['nm'][:n_ok])
    # rebuild the analog representative index on the blinded library
    npk = np.diff(newL['off'])
    best = {}
    for i in range(len(newL['ik'])):
        k = newL['ik'][i]
        if k and (k not in best or npk[i] > npk[best[k]]):
            best[k] = i
    rep2 = np.array(sorted(best.values()))
    nm2 = newL['nm'][rep2]
    ok = np.isfinite(nm2)
    rep2, nm2 = rep2[ok], nm2[ok]
    key2 = newL['ik'][rep2]
    o = np.argsort(nm2)
    rep2, key2, nm2 = rep2[o], key2[o], nm2[o]
    print('library blinded: dropped %d/%d spectra for %d holdout molecules; '
          '%d spectra remain'
          % (dropped, len(ik), len(hold), n_ok))
    return newL, rep2, key2, nm2


CACHE = 'artifacts/cache'


def load_cached(K):
    """Load the prebuilt pool / library / analog index (minutes -> seconds)."""
    import pickle
    z = np.load(os.path.join(CACHE, 'pool.npz'), allow_pickle=True)
    pool = K.CandidatePool(z['fp'], z['mass'], z['keys'], z['smiles'],
                           int(z['nbits']), sources=z['sources'])
    print('pool from cache: %d structures' % len(pool.mass))
    with open(os.path.join(CACHE, 'library.pkl'), 'rb') as f:
        d = pickle.load(f)
    print('library from cache: %d spectra' % len(d['L']['ik']))
    return pool, d['L'], d['rep'], d['rep_key'], d['rep_nm']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--holdout', default='artifacts/timstoof_holdout')
    ap.add_argument('--out', default='artifacts/validation/'
                                    'timstoof_ordering_baseline.json')
    ap.add_argument('--blind', action='store_true', default=True,
                    help='remove holdout reference spectra (Class-2 regime)')
    ap.add_argument('--no-blind', dest='blind', action='store_false')
    args = ap.parse_args()

    K = load_kernel()
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev)

    enable_local_fpnet(K)
    K.load_neural_ensemble()
    pool, L, rep, rep_key, rep_nm = load_cached(K)
    rankers = K.load_deployed_oof_rankers()
    if rankers is None:
        rankers = K.fit_bagged_meta_rankers()
    print('rankers ready')

    q = pd.read_parquet('%s/queries.parquet' % args.holdout)
    recs = [json.loads(l) for l in open('%s/records.jsonl' % args.holdout)]
    truth_by_mid = {r['key14']: r for r in recs}

    if not args.blind:
        print('WARNING: library NOT blinded -- this is the degenerate D1 regime')
    else:
        L, rep, rep_key, rep_nm = blind_library(
            L, rep, rep_key, rep_nm, [r['key14'] for r in recs])

    q['nm'] = K.neutral_mass(q['precursor_mz'].values.astype(np.float64),
                             q['adduct'].values)
    mols = list(q.groupby('molecule_id'))[:args.n]
    print('scoring %d molecules' % len(mols))

    CFG = K.CFG
    ranks, cov25, cov1 = [], [], []
    detail = []
    for gi, (mid, sub) in enumerate(mols):
        rec = truth_by_mid.get(mid.replace('_%d' % 17, ''))
        if rec is None:
            continue
        nms = sub['nm'].values[np.isfinite(sub['nm'].values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        target_cal = target * (1.0 - CFG.PPM_OFFSET / 1e6)
        # The kernel passes plain (mz, it) tuples to the library/analog searchers
        # and dicts to compute_fragmentation_scores; mirror both exactly.
        specs = [(r.ms2_mzs, r.ms2_normalized_intensities)
                 for r in sub.itertuples()]
        spec_dicts = []
        for r in sub.itertuples():
            ce = np.atleast_1d(np.asarray(r.collision_energy_ev, dtype=float)) \
                if r.collision_energy_ev is not None else np.zeros(0)
            spec_dicts.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == 'positive' else -1,
                adduct=r.adduct, prec=float(r.precursor_mz),
                ce=float(ce.mean()) if len(ce) else np.nan,
                ce_n=int(len(ce)) if len(ce) else 1))
        try:
            lib_hits = K.search_library_direct(L, specs, target_cal)
            analog_hits = K.search_analogs_shifted(
                L, specs, target_cal, rep, rep_key, rep_nm)
            # search_analogs_shifted returns [(key14, sim), ...] sorted by sim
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
            lv = np.array([lib_hits.get(pool.keys[c], 0.0) for c in cand],
                          np.float32)
            ion_values = np.asarray([1.0 if str(m).lower().startswith('positive')
                                     else -1.0 for m in sub.ionization_mode])
            ion_mode = 1.0 if float(np.mean(ion_values)) >= 0 else -1.0
            fsc = K.compute_fragmentation_scores(
                [pool.smiles[c] for c in cand], specs, ion_mode)
            X_raw = K.assemble_oof_features(
                cfp, lv, afp, np.array(sims, np.float32), zlog, fsc,
                pool.mass[cand], target_cal, float(sub.precursor_mz.iloc[0]),
                float(np.mean(np.atleast_1d(sub.collision_energy_ev.to_numpy(
                    dtype=float)))),
                ion_values[0], pool.sources[cand])
            N = K.N_FEAT
            X = (X_raw if X_raw.shape[1] >= N
                 else np.pad(X_raw, ((0, 0), (0, N - X_raw.shape[1]))))
            X = X[:, :N]
            d_max = float(lv.max()) if len(lv) else 0.0
            mass_ch = (-np.abs(pool.mass[cand] - target_cal)
                       / max(target_cal, 1e-9) * 1e6 / 100.0
                       + K.source_prior(pool.sources[cand]))
            ap_vec = K._analog_max_similarity(cfp, afp, np.array(sims, np.float32))
            fpnet_vec = K._fpnet_z_scores(cfp, zlog)
            p = K.gated_fusion_score(mass_ch, lv, ap_vec, fpnet_vec, d_max)
            order = np.argsort(-p, kind='mergesort')
            keys = pool.keys[cand][order]
            key_list = [str(x) for x in keys]
            tk = rec['key14']
            rk = key_list.index(tk) + 1 if tk in key_list else -1
            ranks.append(rk if 1 <= rk <= 25 else 0)
            cov25.append(int(1 <= rk <= 25))
            cov1.append(int(rk == 1))
            detail.append({'molecule_id': mid, 'rank': rk,
                           'n_cands': int(len(cand)),
                           'lib_max': float(lv.max())})
        except Exception as exc:
            print('  FAILED %s: %r' % (mid, exc))
            raise
        if (gi + 1) % 10 == 0:
            print('  %d/%d  meanrank-so-far %.2f'
                  % (gi + 1, len(mols),
                     np.mean([x for x in ranks if x > 0]) if any(
                         x > 0 for x in ranks) else 0), flush=True)

    rr = np.array([1.0 / x if x > 0 else 0.0 for x in ranks])
    good = np.array(ranks)
    print('\n=== V30 ordering on timsTOF holdout (n=%d) ===' % len(ranks))
    print('truth in top-25      : %.4f' % np.mean(cov25))
    print('truth at rank 1      : %.4f' % np.mean(cov1))
    print('MRR@25               : %.4f' % rr.mean())
    pos = good[good > 0]
    if len(pos):
        print('mean rank (in pool)  : %.2f' % pos.mean())
        print('median rank          : %.1f' % np.median(pos))
    print('\nREFERENCE: competition score 0.314 with coverage 0.94 implies')
    print('mean rank ~3.0. DC implied ~1.37 (too easy, invalid gate).')

    json.dump({'n': len(ranks), 'coverage_top25': float(np.mean(cov25)),
               'rank1': float(np.mean(cov1)), 'MRR25': float(rr.mean()),
               'mean_rank_in_pool': float(pos.mean()) if len(pos) else None,
               'median_rank_in_pool': float(np.median(pos)) if len(pos) else None,
               'detail': detail},
              open(args.out, 'w'), indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()