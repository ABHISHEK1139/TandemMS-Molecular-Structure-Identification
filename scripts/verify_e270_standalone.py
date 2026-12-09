import os
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

def test_standalone():
    t0 = time.time()
    work = 'artifacts/scratch'
    Path(work).mkdir(parents=True, exist_ok=True)
    comp_dir = 'dataset'
    
    # Create mock submission.csv with 20 molecules
    test_t = pq.read_table(f'{comp_dir}/test.parquet', columns=['molecule_id']).slice(0, 20)
    mids = [str(m) for m in test_t.column('molecule_id').to_pylist()]
    
    # Grab 25 smiles from train.parquet to populate candidates
    train_t = pq.ParquetFile(f'{comp_dir}/train.parquet').read_row_group(0, columns=['normalized_smiles', 'inchikey14'])
    sample_smiles = train_t.column('normalized_smiles').to_pylist()[:25]
    
    sub_path = os.path.join(work, 'submission.csv')
    with open(sub_path, 'w', encoding='utf-8') as f:
        f.write('molecule_id,smiles\n')
        for m in mids:
            f.write(f'{m},{";".join(sample_smiles)}\n')
            
    print(f"Created mock submission with {len(mids)} molecules at {sub_path}")
    
    # Now run the logic
    tau = 0.45
    bw = 0.01
    nb = 200000

    def _binned(mz, it):
        m = np.asarray(mz, np.float64); v = np.asarray(it, np.float64)
        if m.size == 0:
            return np.zeros(0, np.int32), np.zeros(0, np.float32)
        b = np.clip((m / bw).astype(np.int64), 0, nb - 1)
        u, inv = np.unique(b, return_inverse=True)
        agg = np.bincount(inv, weights=np.sqrt(np.clip(v, 0, None)))
        w = agg.astype(np.float32)
        nrm = float(np.sqrt((w * w).sum()))
        if nrm > 0:
            w /= nrm
        return u.astype(np.int32), w

    def _ik14(smiles_list):
        cache = {}
        out = []
        for s in smiles_list:
            if s not in cache:
                k = None
                try:
                    mol = Chem.MolFromSmiles(s)
                    if mol is not None:
                        k = Chem.MolToInchiKey(mol)[:14]
                except Exception:
                    k = None
                cache[s] = k
            out.append(cache[s])
        return out

    # Read submission
    rows = []
    with open(sub_path, 'r', encoding='utf-8') as fh:
        fh.readline()
        for line in fh:
            mid, smi = line.rstrip('\n').split(',', 1)
            rows.append(smi.split(';'))

    keys = [_ik14(r) for r in rows]
    cand_keys = {k for ks in keys for k in ks if k}
    print(f"Extracted {len(cand_keys)} unique candidate keys.")

    # Scan 1 batch of train.parquet
    f = pq.ParquetFile(f'{comp_dir}/train.parquet')
    idx_parts, dat_parts, indptr = [], [], [0]
    key_rows = {}
    cols = ['inchikey14', 'instrument_type', 'ms2_mzs', 'ms2_normalized_intensities']
    for i, batch in enumerate(f.iter_batches(batch_size=120000, columns=cols)):
        k_list = batch.column('inchikey14').to_pylist()
        inst_list = batch.column('instrument_type').to_pylist()
        keep = np.fromiter(((k in cand_keys) and (inst == 'timsTOF') for k, inst in zip(k_list, inst_list)),
                           dtype=bool, count=len(k_list))
        if keep.any():
            mzs = batch.column('ms2_mzs'); its = batch.column('ms2_normalized_intensities')
            for r in np.flatnonzero(keep):
                u, w = _binned(mzs[r].as_py(), its[r].as_py())
                if u.size == 0: continue
                key_rows.setdefault(k_list[r], []).append(len(indptr) - 1)
                idx_parts.append(u); dat_parts.append(w)
                indptr.append(indptr[-1] + u.size)
        if i >= 1: # check first 2 batches for fast test
            break

    print(f"Batch scan kept {len(idx_parts)} spectra for {len(key_rows)} keys.")
    if idx_parts:
        X = sp.csr_matrix((np.concatenate(dat_parts), np.concatenate(idx_parts),
                           np.array(indptr, np.int64)), shape=(len(indptr) - 1, nb))
        print("Sparse matrix shape:", X.shape)
    print(f"Verification complete in {time.time()-t0:.2f}s!")

if __name__ == '__main__':
    test_standalone()
