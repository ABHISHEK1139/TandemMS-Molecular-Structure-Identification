"""TEST-SET COVERAGE CEILING (no labels needed).

MRR@25 <= pool coverage. Measure, on the REAL 400 test molecules, how many
have at least one pool structure inside the deployed retrieval geometry
(8.5 ppm window, 30 ppm fallback). This is an upper bound on MRR@25 that does
not require ground truth: if the truth is absent from the window, no ranking
can score it.

Also reports the curated-coverage union, since expansion is the only lever that
moves this number.
"""
import collections

import numpy as np
import pandas as pd

PROTON = 1.00727646677
SODIUM = 22.989218


def neutral_mass(precursor_mz, adduct):
    a = str(adduct)
    if a == '[M+H]+':
        return precursor_mz - PROTON
    if a == '[M+Na]+':
        return precursor_mz - SODIUM
    if a == '[M-H]-':
        return precursor_mz + PROTON
    if a == '[M+NH4]+':
        return precursor_mz - 18.033823
    if a == '[M+CH2O2-H]-':
        return precursor_mz + 45.993106
    return precursor_mz


def main():
    test = pd.read_parquet('dataset/test.parquet')
    pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                           columns=['exact_mass'])
    base = np.sort(pool['exact_mass'].to_numpy(dtype=np.float64))
    print('pool structures:', len(base))

    try:
        cur = pd.read_parquet('artifacts/coverage/pubchemlite_curated.parquet',
                              columns=['exact_mass'])
        cmass = cur['exact_mass'].to_numpy(dtype=np.float64)
        print('curated structures:', len(cmass))
    except Exception as exc:
        cmass = None
        print('curated unavailable:', exc)

    rows = []
    for mid, grp in test.groupby('molecule_id'):
        mz = float(grp['precursor_mz'].iloc[0])
        ad = grp['adduct'].iloc[0]
        nm = neutral_mass(mz, ad)
        hits = 0
        hits8 = 0
        for ppm, w in ((8.5, 8.5), (30.0, 30.0)):
            tol = nm * w * 1e-6
            lo, hi = np.searchsorted(base, [nm - tol, nm + tol])
            c = hi - lo
            if w == 8.5:
                hits8 = c
            else:
                hits = c
        ch = 0
        ch8 = 0
        if cmass is not None:
            cs = np.sort(cmass)
            for w in (8.5, 30.0):
                tol = nm * w * 1e-6
                lo, hi = np.searchsorted(cs, [nm - tol, nm + tol])
                if w == 8.5:
                    ch8 = hi - lo
                else:
                    ch = hi - lo
        rows.append({'molecule_id': mid, 'neutral_mass': nm, 'adduct': ad,
                     'n_spectra': len(grp),
                     'cands_8p5': hits8, 'cands_30': hits,
                     'cur_8p5': ch8, 'cur_30': ch})

    df = pd.DataFrame(rows)
    print('\n=== TEST-SET RETRIEVAL OPPORTUNITY (n=%d molecules) ===' % len(df))
    print('molecules with >=1 pool candidate @8.5ppm : %d (%.3f)'
          % ((df.cands_8p5 > 0).sum(), (df.cands_8p5 > 0).mean()))
    print('molecules with >=1 pool candidate @30ppm : %d (%.3f)'
          % ((df.cands_30 > 0).sum(), (df.cands_30 > 0).mean()))
    if cmass is not None:
        print('with curated union @30ppm             : %d (%.3f)'
              % (((df.cands_30 + df.cur_30) > 0).sum(),
                 ((df.cands_30 + df.cur_30) > 0).mean()))
        gain = ((df.cands_30 == 0) & (df.cur_30 > 0)).sum()
        print('molecules ONLY the curated tail covers: %d' % gain)
    print('\nmedian candidates @8.5ppm: %d  (competition crowding target ~99)'
          % df.cands_8p5.median())
    print('adduct mix:')
    for k, v in df.adduct.value_counts().items():
        print('   %-14s %3d (%.3f)' % (k, v, v / len(df)))

    df.to_csv('artifacts/test_coverage_ceiling.csv', index=False)
    print('\nsaved -> artifacts/test_coverage_ceiling.csv')


if __name__ == '__main__':
    main()