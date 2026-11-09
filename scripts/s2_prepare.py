"""Compact train.parquet into memmapped peak arrays + per-spectrum metadata + molecule table.

Output ($S2_DIR, default C:/Users/ak612/casmi_work/s2 — outside OneDrive so GB-scale arrays are not synced):
  peaks.f32      memmap [N, K, 2]  (mz, intensity) top-K by intensity, mz-sorted, base peak = 1
  meta.parquet   one row per kept spectrum (mol_idx, precursor_mz, adduct_id, polarity, ce_ev, n_ce,
                 inst_class, lib_id, n_peaks, ppm_err)
  mols.parquet   one row per inchikey14 (mol_idx, inchikey14, smiles, formula)
Peak filtering mirrors the hidden test: drop peaks above precursor + 2 Da, base-peak normalisation.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dataset' / 'train.parquet'
OUT = Path(os.environ.get('S2_DIR', 'C:/Users/ak612/casmi_work/s2'))
K = 128

TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
ADDUCT_ID = {a: i + 1 for i, a in enumerate(TEST_ADDUCTS)}


def inst_class(s):
    if s is None:
        return 0
    t = str(s).lower()
    if 'tims' in t:
        return 1
    if 'orbitrap' in t or 'exactive' in t or 'itft' in t or 'q-ft' in t or 'qft' in t or 'lumos' in t or 'fusion' in t or 'velos' in t:
        return 3
    if 'tof' in t:
        return 2
    if 'trap' in t or 'qqq' in t or 'triple' in t or 'itms' in t or 'qit' in t or 'qq' in t:
        return 4
    return 5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(SRC)
    n_total = pf.metadata.num_rows
    peaks = np.lib.format.open_memmap(OUT / 'peaks_tmp.npy', mode='w+', dtype=np.float32, shape=(n_total, K, 2))
    mol_index = {}
    mol_rows = []
    metas = []
    libs = {}
    w = 0
    t0 = time.time()
    cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ionization_mode',
            'instrument_type', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'ms2_mzs',
            'ms2_normalized_intensities', 'collision_energy_ev']
    for rg in range(pf.metadata.num_row_groups):
        tb = pf.read_row_group(rg, columns=cols)
        mz_list = tb.column('ms2_mzs').combine_chunks()
        it_list = tb.column('ms2_normalized_intensities').combine_chunks()
        mz_off = mz_list.offsets.to_numpy()
        it_off = it_list.offsets.to_numpy()
        mz_flat = mz_list.values.to_numpy(zero_copy_only=False)
        it_flat = it_list.values.to_numpy(zero_copy_only=False)
        ce_list = tb.column('collision_energy_ev').combine_chunks()
        ce_off = ce_list.offsets.to_numpy()
        ce_flat = ce_list.values.to_numpy(zero_copy_only=False)
        ce_valid = ce_list.is_valid().to_numpy(zero_copy_only=False)
        df = tb.drop(['ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev']).to_pandas()
        prec = df.precursor_mz.to_numpy()
        for i in range(len(df)):
            a, b = mz_off[i], mz_off[i + 1]
            if b - a == 0 or it_off[i + 1] - it_off[i] != b - a:
                continue
            mz = mz_flat[a:b]
            it = it_flat[it_off[i]:it_off[i + 1]]
            p = prec[i]
            if not np.isfinite(p) or p <= 0:
                continue
            keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= p + 2.0)
            if keep.sum() < 3:
                continue
            mz = mz[keep]
            it = it[keep]
            if len(mz) > K:
                sel = np.argpartition(-it, K - 1)[:K]
                mz, it = mz[sel], it[sel]
            o = np.argsort(mz, kind='stable')
            mz, it = mz[o], it[o]
            it = it / it.max()
            n = len(mz)
            peaks[w, :n, 0] = mz
            peaks[w, :n, 1] = it
            ik = df.inchikey14.iat[i]
            mi = mol_index.get(ik)
            if mi is None:
                mi = len(mol_rows)
                mol_index[ik] = mi
                mol_rows.append((mi, ik, df.normalized_smiles.iat[i], df.molecular_formula.iat[i]))
            lib = df.ingest_lib.iat[i]
            li = libs.setdefault(lib, len(libs))
            if ce_valid[i] and ce_off[i + 1] > ce_off[i]:
                ce = ce_flat[ce_off[i]:ce_off[i + 1]]
                ce = ce[np.isfinite(ce)]
            else:
                ce = np.zeros(0)
            mode = str(df.ionization_mode.iat[i]).lower()
            pol = 1 if mode.startswith('pos') else -1 if mode.startswith('neg') else 0
            metas.append((w, mi, p, ADDUCT_ID.get(df.adduct.iat[i], 0), pol,
                          float(ce.mean()) if len(ce) else np.nan, len(ce),
                          inst_class(df.instrument_type.iat[i]), li, n,
                          float(df.precursor_error_ppm.iat[i]) if df.precursor_error_ppm.iat[i] is not None else np.nan))
            w += 1
        print(f'rg {rg + 1}/{pf.metadata.num_row_groups} kept {w} mols {len(mol_rows)} {time.time() - t0:.0f}s', flush=True)
        del tb, df
    peaks.flush()
    del peaks
    meta = pd.DataFrame(metas, columns=['row', 'mol_idx', 'precursor_mz', 'adduct_id', 'polarity', 'ce_ev', 'n_ce',
                                        'inst_class', 'lib_id', 'n_peaks', 'ppm_err'])
    meta.to_parquet(OUT / 'meta.parquet', index=False)
    pd.DataFrame(mol_rows, columns=['mol_idx', 'inchikey14', 'smiles', 'formula']).to_parquet(OUT / 'mols.parquet', index=False)
    (OUT / 'libs.json').write_text(json.dumps(libs, indent=1))
    src = np.load(OUT / 'peaks_tmp.npy', mmap_mode='r')
    final = np.lib.format.open_memmap(OUT / 'peaks.npy', mode='w+', dtype=np.float32, shape=(w, K, 2))
    for s in range(0, w, 200000):
        final[s:s + 200000] = src[s:min(w, s + 200000)]
    final.flush()
    del final, src
    (OUT / 'peaks_tmp.npy').unlink()
    print('done', w, 'spectra', len(mol_rows), 'molecules', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    sys.exit(main())
