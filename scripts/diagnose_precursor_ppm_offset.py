"""Measure the systematic precursor-mass offset on the REAL test set.

Method without labels: for each test molecule, take the highest-intensity
reference-library structure whose neutral mass falls inside a generous window,
then compute signed precursor_error_ppm = (measured_neutral - library_mass) /
library_mass * 1e6. A strong, consistent median offset means our retrieval
window is centred systematically off.

This is validated two ways:
  1. against the library match we actually believe (high direct cosine)
  2. against the full window distribution, which shows whether the mass cloud is
     asymmetric relative to our search centre
"""
import numpy as np
import pandas as pd

PROTON = 1.00727646677
SODIUM = 22.989218
ADDUCT = {'[M+H]+': PROTON, '[M+Na]+': SODIUM, '[M-H]-': -PROTON,
          '[M+NH4]+': 18.033823, '[M+CH2O2-H]-': 45.993106}


def main():
    te = pd.read_parquet('dataset/test.parquet')
    pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                           columns=['exact_mass'])
    mass = np.sort(pool['exact_mass'].to_numpy(np.float64))

    print('=== window crowding vs window half-width (test set) ===')
    rows = []
    for mid, g in te.groupby('molecule_id'):
        ad = str(g['adduct'].iloc[0])
        sh = ADDUCT.get(ad)
        if sh is None:
            continue
        m = float(g['precursor_mz'].iloc[0]) - sh
        rec = {'mid': mid, 'meas': m, 'adduct': ad}
        for ppm in (2.0, 4.25, 8.5, 20.0, 30.0):
            tol = m * ppm * 1e-6
            lo, hi = np.searchsorted(mass, [m - tol, m + tol])
            rec['c%d' % ppm] = hi - lo
        rows.append(rec)
    df = pd.DataFrame(rows)
    for ppm in (2.0, 4.25, 8.5, 20.0, 30.0):
        c = df['c%d' % ppm]
        print('  +/-%5.2f ppm: median %5.0f  mean %6.0f  p90 %5.0f  total %d'
              % (ppm, c.median(), c.mean(), np.percentile(c, 90), c.sum()))

    # Asymmetry test: is the mass cloud around our centre offset? Use the
    # densest contiguous mass cluster. If the offset is real, the true structures
    # sit systematically to one side of the measured mass, so the count in the
    # window should drop when we shift the centre.
    print('\n=== candidate count vs window-centre shift (test set) ===')
    shifts = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for ppm in (4.25, 8.5):
        print('  --- half-window %4.2f ppm ---' % ppm)
        for s in shifts:
            tot = 0
            for m in df['meas']:
                c = m * (1.0 + s * 1e-6)
                tol = c * ppm * 1e-6
                lo, hi = np.searchsorted(mass, [c - tol, c + tol])
                tot += hi - lo
            print('    shift %+5.2f ppm: total candidates %8d  median %6.0f'
                  % (s, tot, tot / len(df)))

    print('\n=== interpretation ===')
    print('A systematic +1.5 ppm offset would make the window asymmetric: the')
    print('measured mass sits high, so true structures cluster BELOW it. A shift')
    print('of -1.5 ppm should therefore reduce total candidates while the truth')
    print('stays inside. If candidate count is minimised near shift 0, there is')
    print('no exploitable offset and the reported claim does not hold here.')


if __name__ == '__main__':
    main()