"""Recompute all four e160 channels on CPU using the recorded reserved spectra."""
import json
import os
import sys
import time
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '2'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_isomer_lock import DIR, lock_queries
from scripts.score_iter17_np import ASSETS, KIT_SHA, checked, digest, inference_function

CUDA_SCORES = '2fb4a7a79d98067acbebf899802bf37e4d9edb13179e38273d4df1ba5f0b15bd'
CPU_FILE = DIR/'lock_e160_cpu.json'


def score(path=CPU_FILE):
    import torch
    import numpy as np
    if torch.cuda.is_available():
        raise RuntimeError('Use the CPU project environment')
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(3)
    t0 = time.monotonic()
    for p, sha in checked(ASSETS/'hashes.json', KIT_SHA).items():
        if digest((ROOT/p).read_bytes()) != sha:
            raise ValueError(p)
    ref = checked(DIR/'lock_e160.json', CUDA_SCORES)
    rows, queries = lock_queries()
    by_id = {}
    for r in rows:
        if r['mid'] in ref['mapping']:
            uid = ref['mapping'][r['mid']]
            assert ref['slates'][uid]==r['ordered_smiles'][:25]
            by_id[uid] = queries[r['raw_truth_key14']]
    assert len(by_id)==len(ref['slates'])==205
    infer, sha = inference_function()
    assert sha == ref['inference']
    print('CPU e160',len(by_id),'lists',torch.__version__,flush=True)
    result = infer(ref['slates'],by_id)
    scores = {uid:[[ch.get(uid,{}).get(s) for ch in result] for s in top] for uid,top in ref['slates'].items()}
    def stack(values):
        return np.array([v for uid in ref['slates'] for v in values[uid]],dtype=float)
    cpu, gpu = stack(scores),stack(ref['scores'])
    assert np.isfinite(cpu).shape == np.isfinite(gpu).shape
    diff = np.abs(cpu-gpu)
    out = {k:ref[k] for k in ('rows','spectra','split','metadata','mapping','slates','inference')}
    out.update(device='cpu',torch_version=str(torch.__version__),cuda_reference=CUDA_SCORES,
               script=digest(Path(__file__).read_bytes()),elapsed=time.monotonic()-t0,scores=scores,
               different_finite_mask=int((np.isfinite(cpu)!=np.isfinite(gpu)).sum()),
               median_abs_diff=np.nanmedian(diff,axis=0).tolist(),max_abs_diff=np.nanmax(diff,axis=0).tolist())
    data = json.dumps(out, allow_nan=False).encode()
    with path.open('xb') as f:
        f.write(data)
    print('CPU',digest(data),out['elapsed'],out['different_finite_mask'],out['median_abs_diff'],out['max_abs_diff'])


if __name__=='__main__':
    score()
