"""Non-circular coverage measurement on the REAL test instrument.

The DC gate was circular: its absent-rate was a hand-set parameter chosen to
match the Kaggle score. This measures coverage directly and honestly.

train.parquet contains 1,154,969 timsTOF rows -- the same instrument as the
hidden test set (which is 100% timsTOF) -- each with a known structure and a
ground-truth precursor_error_ppm. So we can simulate the competition's retrieval
exactly and measure, with no tuning against any score:

    fraction of molecules whose true structure lands inside the candidate window

That single number decides whether coverage or ordering is the bottleneck, using
the correct instrument and no circular calibration.

Sweeps window width and centre offset, including a polarity-aware offset derived
from the measured error distribution.
"""
import argparse

import numpy as np
import pandas as pd

PROTON = 1.00727646677
SODIUM = 22.989218
ADDUCT = {'[M+H]+': PROTON, '[M+Na]+': SODIUM, '[M-H]-': -PROTON,
          '[M+NH4]+': 18.033823, '[M+CH2O2-H]-': 45.993106}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                           columns=['inchikey14', 'exact_mass'])
    mass = np.sort(pool['exact_mass'].to_numpy(np.float64))
    key2mass = dict(zip(pool['inchikey14'].astype(str),
                        pool['exact_mass'].to_numpy(np.float64)))
    print('pool structures: %d' % len(mass))

    use = ['instrument_type', 'adduct', 'ionization_mode', 'precursor_mz',
           'precursor_error_ppm', 'inchikey14']
    tr = pd.read_parquet('dataset/train.parquet', columns=use)
    tr = tr[tr['instrument_type'] == 'timsTOF']
    tr = tr[np.isfinite(tr['precursor_error_ppm'])]
    tr = tr[tr['adduct'].astype(str).isin(ADDUCT)]
    tr = tr[tr['inchikey14'].astype(str).isin(key2mass)]
    tr = tr.drop_duplicates('inchikey14')
    print('timsTOF molecules with known structure in pool: %d' % len(tr))
    if len(tr) > args.n:
        tr = tr.sample(args.n, random_state=args.seed)
    tr = tr.reset_index(drop=True)

    truth = np.array([key2mass[k] for k in tr['inchikey14'].astype(str)])
    adduct = tr['adduct'].astype(str).to_numpy()
    pol = tr['ionization_mode'].astype(str).to_numpy()
    mz = tr['precursor_mz'].to_numpy(np.float64)
    measured = mz - np.array([ADDUCT[a] for a in adduct])
    err = tr['precursor_error_ppm'].to_numpy(np.float64)

    print('\n=== measured offset by polarity (this population) ===')
    for p in ('positive', 'negative'):
        m = pol == p
        if m.sum():
            print('  %-9s n=%6d median %+.3f  IQR %+.2f..%+.2f'
                  % (p, m.sum(), np.median(err[m]),
                     np.percentile(err[m], 25), np.percentile(err[m], 75)))
    off_pos = float(np.median(err[pol == 'positive'])) if (pol == 'positive').any() else 0.0
    off_neg = float(np.median(err[pol == 'negative'])) if (pol == 'negative').any() else 0.0
    print('  -> polarity-aware offset: positive %+.3f  negative %+.3f'
          % (off_pos, off_neg))

    off_aware = np.where(pol == 'positive', off_pos, off_neg)
    off_global = float(np.median(err))

    def capture(center, half):
        """fraction of truths inside [center-half, center+half] (Da)"""
        tol = center * (half * 1e-6)
        lo = np.searchsorted(mass, center - tol)
        hi = np.searchsorted(mass, center + tol)
        # per-molecule membership needs the truth mass, so test directly
        inside = (truth >= center - tol) & (truth <= center + tol)
        return inside.mean(), (hi - lo).mean()

    print('\n=== TRUTH CAPTURE vs WINDOW CONFIG (non-circular) ===')
    print('%-34s %10s %12s' % ('config', 'capture', 'cands/mol'))
    configs = []
    for half in (2.0, 3.0, 4.25, 6.0, 8.5):
        configs.append(('centered, half=%4.2f' % half, half, 0.0, 'center'))
        configs.append(('offset %+.2f, half=%4.2f' % (off_global, half),
                        half, off_global, 'global'))
        configs.append(('polarity-aware %+.2f, half=%4.2f' % (off_global, half),
                        half, None, 'aware'))
    for name, half, off, kind in configs:
        if kind == 'center':
            center = measured.copy()
        elif kind == 'global':
            center = measured * (1.0 - off * 1e-6)
        else:
            center = measured * (1.0 - off_aware * 1e-6)
        cap, nper = capture(center, half)
        print('%-34s %10.4f %12.1f' % (name, cap, nper))

    print('\n=== KEY COMPARISON: shipped config vs polarity-aware ===')
    for half in (3.0, 4.25):
        shipped = measured * (1.0 - 1.4e-6)   # CFG.PPM_OFFSET = 1.4
        cap_s, n_s = capture(shipped, half)
        cap_a, n_a = capture(measured * (1.0 - off_aware * 1e-6), half)
        print('  half=%4.2f  shipped(1.4 global): capture %.4f  cands %6.1f'
              % (half, cap_s, n_s))
        print('  half=%4.2f  polarity-aware    : capture %.4f  cands %6.1f'
              % (half, cap_a, n_a))
        print('             delta capture %+.4f' % (cap_a - cap_s))


if __name__ == '__main__':
    main()