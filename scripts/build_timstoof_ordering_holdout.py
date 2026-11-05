"""Build an ORDERING validation population from timsTOF train molecules.

DC is a poor proxy for ordering: its cohort (enveda-np-examples/masaryk) is what
our libraries were built around, so its present-truth mean rank (1.37) is far
better than the real score implies (~3.0). It therefore hides ordering headroom
and made nine experiments look useless.

This population is:
  - the same instrument as the hidden test set (100% timsTOF)
  - ground truth from train.parquet (structure known)
  - truth present in our pool, so it measures ORDERING, not coverage
  - not calibrated against any competition score

Output: a holdout with the same record schema the existing benchmark machinery
expects, so the ranker/fusion path can be scored on it unchanged.
"""
import argparse
import collections
import json

import numpy as np
import pandas as pd

PROTON = 1.00727646677
SODIUM = 22.989218
ADDUCT = {'[M+H]+': PROTON, '[M+Na]+': SODIUM, '[M-H]-': -PROTON,
          '[M+NH4]+': 18.033823, '[M+CH2O2-H]-': 45.993106}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=400,
                    help='molecules (match the test set size)')
    ap.add_argument('--max-spectra', type=int, default=4)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--out', default='artifacts/timstoof_holdout')
    args = ap.parse_args()

    pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                           columns=['inchikey14', 'exact_mass'])
    key2mass = dict(zip(pool['inchikey14'].astype(str),
                        pool['exact_mass'].to_numpy(np.float64)))

    print('loading train timsTOF...')
    cols = ['instrument_type', 'adduct', 'ionization_mode', 'precursor_mz',
            'precursor_error_ppm', 'inchikey14', 'inchikey', 'normalized_smiles',
            'molecular_formula', 'ms2_mzs', 'ms2_normalized_intensities',
            'collision_energy_ev', 'ingest_lib']
    tr = pd.read_parquet('dataset/train.parquet', columns=cols)
    tr = tr[tr['instrument_type'] == 'timsTOF']
    tr = tr[tr['adduct'].astype(str).isin(ADDUCT)]
    tr = tr[np.isfinite(tr['precursor_error_ppm'])]
    tr = tr[tr['inchikey14'].astype(str).isin(key2mass)]
    print('timsTOF spectra in pool-backed molecules: %d' % len(tr))

    # group by molecule, cap spectra per molecule
    tr = tr.reset_index(drop=True)
    groups = collections.defaultdict(list)
    for i, (ik, smi, form) in enumerate(zip(
            tr['inchikey14'].astype(str), tr['normalized_smiles'].astype(str),
            tr['molecular_formula'].astype(str))):
        groups[(ik, smi, form)].append(i)
    print('unique molecules: %d' % len(groups))

    keys = list(groups.keys())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(keys)

    rows = []
    recs = []
    # difficulty matching: competition median is 99 candidates in an 8.5 ppm window
    mass_sorted = np.sort(pool['exact_mass'].to_numpy(np.float64))
    for ik, smi, form in keys:
        if len(recs) >= args.n:
            break
        idxs = groups[(ik, smi, form)][:args.max_spectra]
        if not idxs:
            continue
        sub = tr.iloc[idxs]
        measured = float(sub['precursor_mz'].iloc[0]) - ADDUCT[str(sub['adduct'].iloc[0])]
        target = measured * (1.0 - 1.4e-6)     # shipped CFG.PPM_OFFSET
        tol = target * 4.25e-6
        lo, hi = np.searchsorted(mass_sorted, [target - tol, target + tol])
        n_cands = hi - lo
        # match the competition's crowding distribution
        if not (40 <= n_cands <= 260):
            continue
        for j, r in enumerate(sub.itertuples()):
            ce = r.collision_energy_ev
            ce_val = 50.0
            if ce is not None:
                arr = np.atleast_1d(np.asarray(ce, dtype=np.float64))
                arr = arr[np.isfinite(arr)]
                if arr.size:
                    ce_val = float(arr.mean())
            rows.append({
                'molecule_id': '%s_%d' % (ik, args.seed),
                'spectrum_id': '%s_%d_s%d' % (ik, args.seed, j),
                'ms2_mzs': list(np.asarray(r.ms2_mzs, dtype=np.float64)),
                'ms2_normalized_intensities':
                    list(np.asarray(r.ms2_normalized_intensities,
                                    dtype=np.float64)),
                'base_peak_intensity': 1.0,
                'adduct': str(r.adduct),
                'ionization_mode': str(r.ionization_mode),
                'instrument_type': 'timsTOF',
                'precursor_mz': float(r.precursor_mz),
                'collision_energy_ev': ce_val,
                'collision_energy_orig_units': 'eV',
            })
        recs.append({
            'tier': 'T1',            # truth IS in pool -> ordering tier
            'key14': ik,
            'formula': form,
            'smiles': smi,
            'lib': 'TIMSTOOF_TRAIN',
            'n_spectra': len(idxs),
            'n_cands': int(n_cands),
            'truth_in_pool': True,
            'truth_rank': None,
            'precursor_error_ppm': float(sub['precursor_error_ppm'].iloc[0]),
        })

    import os
    os.makedirs(args.out, exist_ok=True)
    q = pd.DataFrame(rows)
    q.to_parquet(os.path.join(args.out, 'queries.parquet'), index=False)
    with open(os.path.join(args.out, 'records.jsonl'), 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    print('\nwrote %d molecules / %d spectra -> %s'
          % (len(recs), len(q), args.out))
    print('candidate crowding: median %d (competition median 99, shipped '
          'window median %d)'
          % (np.median([r['n_cands'] for r in recs]),
             int(np.median([r['n_cands'] for r in recs]))))
    pol = collections.Counter(str(a) for a in q['ionization_mode'])
    print('polarity mix:', dict(pol))


if __name__ == '__main__':
    main()