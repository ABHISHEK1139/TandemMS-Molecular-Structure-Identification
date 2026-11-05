"""One-time cache of the expensive, experiment-independent artefacts.

build_candidate_pool() fingerprints ~777k structures and load_unified_library()
parses 1.38M spectra; together they dominate every local experiment (~1 h). None
of it changes between ordering experiments, so build it once and cache to disk.

Artefacts cached:
  candidate pool : packed fingerprints, mass, key14, smiles, sources
  reference lib  : the loaded library dict (peaks are the bulk)
  analog reps    : representative spectrum index per scaffold

After this runs, scripts/measure_timstoof_ordering.py and any ordering
experiment load in seconds and only the scoring path is timed.
"""
import importlib.util
import os
import pickle
import shutil
import sys
import tempfile
import time

import numpy as np

CACHE = 'artifacts/cache'


def load_kernel():
    """Import the packaged kernel as a REAL, importable module.

    Two constraints make this non-trivial:
      - build_candidate_pool() uses multiprocessing, which pickles workers by
        MODULE REFERENCE, so functions from an exec()'d synthetic module cannot
        be pickled ("import of module 'kernelpkg' failed").
      - Spawned workers start with a clean sys.path, so the module must live in
        the working directory, not %TEMP% ("No module named ...cachebuild").
    """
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


def main():
    os.makedirs(CACHE, exist_ok=True)
    K = load_kernel()
    CFG = K.CFG
    # The coverage channel is rejected on Kaggle; never build the extra pool.
    CFG.USE_COVERAGE_EXPANSION = False
    CFG.COV_CHANNEL = False

    t0 = time.time()
    print('=== building candidate pool ===', flush=True)
    pool, cov_pool = K.build_candidate_pool()
    print('pool: %d structures in %.0fs' % (len(pool.mass), time.time() - t0),
          flush=True)

    np.savez_compressed(
        os.path.join(CACHE, 'pool.npz'),
        fp=pool._fp, mass=pool.mass,
        keys=np.asarray(pool.keys, dtype=object).astype(str),
        smiles=np.asarray(pool.smiles, dtype=object).astype(str),
        sources=np.asarray(pool.sources, dtype=object).astype(str),
        nbits=np.int64(pool.nbits))
    print('pool cached', flush=True)

    t0 = time.time()
    print('=== loading unified library ===', flush=True)
    L = K.load_unified_library()
    print('library loaded in %.0fs' % (time.time() - t0), flush=True)

    t0 = time.time()
    rep, rep_key, rep_nm = K.build_analog_reps(L)
    print('analog reps: %d in %.0fs' % (len(rep), time.time() - t0), flush=True)

    with open(os.path.join(CACHE, 'library.pkl'), 'wb') as f:
        pickle.dump({'L': L, 'rep': rep, 'rep_key': rep_key, 'rep_nm': rep_nm},
                    f, protocol=4)
    print('library+analog cached ->', CACHE)
    print('total %.0fs' % (time.time() - t0 + 0,))


if __name__ == '__main__':
    main()