"""Unified molecule table (train structures + local candidate pool) with sparse count fingerprints.

Output ($S2_DIR):
  umols.parquet  uidx, key14, smiles, mass, formula, in_train, in_pool, pool_source
  ufp_idx.npy / ufp_cnt.npy / ufp_off.npy   CSR sparse fingerprint (Morgan r3 4096 counts + FCFP r2 1024 counts)
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S2 = Path(os.environ.get('S2_DIR', 'C:/Users/ak612/casmi_work/s2'))
ECFP_BITS = 4096
FCFP_BITS = 1024
DIM = ECFP_BITS + FCFP_BITS

_G = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    _G['ecfp'] = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=ECFP_BITS)
    _G['fcfp'] = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=FCFP_BITS,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())


def featurize(smiles):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    e = _G['ecfp'].GetCountFingerprint(m).GetNonzeroElements()
    f = _G['fcfp'].GetCountFingerprint(m).GetNonzeroElements()
    idx = np.fromiter(list(e.keys()) + [ECFP_BITS + k for k in f.keys()], dtype=np.int16)
    cnt = np.fromiter(list(e.values()) + list(f.values()), dtype=np.int32).clip(0, 255).astype(np.uint8)
    return idx, cnt, rdMolDescriptors.CalcExactMolWt(m), rdMolDescriptors.CalcMolFormula(m)


def _work(chunk):
    return [featurize(s) for s in chunk]


def main():
    t0 = time.time()
    mols = pd.read_parquet(S2 / 'mols.parquet')
    pool = np.load(ROOT / 'artifacts' / 'cache' / 'pool.npz', allow_pickle=True)
    pk, ps, src = pool['keys'], pool['smiles'], pool['sources']
    table = {}
    for k, s, so in zip(pk, ps, src):
        if k not in table:
            table[k] = [str(s), False, True, str(so)]
    for k, s in zip(mols.inchikey14, mols.smiles):
        if k in table:
            table[k][1] = True
        else:
            table[k] = [str(s), True, False, '']
    keys = list(table.keys())
    smiles = [table[k][0] for k in keys]
    print('unique structures', len(keys), f'{time.time() - t0:.0f}s', flush=True)
    chunks = [smiles[i:i + 2000] for i in range(0, len(smiles), 2000)]
    nproc = int(os.environ.get('S2_PROCS', '6'))
    res = []
    with Pool(nproc, initializer=_init) as p:
        for j, r in enumerate(p.imap(_work, chunks, chunksize=1)):
            res.extend(r)
            if j % 50 == 0:
                print('featurized', len(res), f'{time.time() - t0:.0f}s', flush=True)
    ok = np.array([r is not None for r in res])
    print('parse failures', int((~ok).sum()), flush=True)
    rows, idx_parts, cnt_parts, off = [], [], [], [0]
    for k, s, r in zip(keys, smiles, res):
        if r is None:
            continue
        idx_parts.append(r[0])
        cnt_parts.append(r[1])
        off.append(off[-1] + len(r[0]))
        t = table[k]
        rows.append((len(rows), k, s, r[2], r[3], t[1], t[2], t[3]))
    um = pd.DataFrame(rows, columns=['uidx', 'key14', 'smiles', 'mass', 'formula', 'in_train', 'in_pool', 'pool_source'])
    um.to_parquet(S2 / 'umols.parquet', index=False)
    np.save(S2 / 'ufp_idx.npy', np.concatenate(idx_parts))
    np.save(S2 / 'ufp_cnt.npy', np.concatenate(cnt_parts))
    np.save(S2 / 'ufp_off.npy', np.asarray(off, dtype=np.int64))
    print('done', len(um), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    sys.exit(main())
