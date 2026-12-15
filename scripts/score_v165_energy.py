"""Restore measured collision energies in the four public e160 channels."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_isomer_lock import DIR, SPLIT_SHA
from scripts.score_isomer_spectra import META_SHA, spectrum_meta
from scripts.score_iter17_np import (ASSETS, KIT_SHA, ROWS_SHA, SPEC_SHA, checked, digest,
                                     inference_function, inputs, spec_record)

LOCK = DIR / 'lock_e160.json'
LOCK_SHA = '2fb4a7a79d98067acbebf899802bf37e4d9edb13179e38273d4df1ba5f0b15bd'
ENERGY = ROOT / 'artifacts/scratch/v165_energy_e160.json'


def score():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if ENERGY.exists():
        raise FileExistsError(ENERGY)
    start = time.monotonic()
    for file, sha in checked(ASSETS / 'hashes.json', KIT_SHA).items():
        if digest((ROOT / file).read_bytes()) != sha:
            raise ValueError(file)
    rows, spectra = inputs()
    meta = spectrum_meta(spectra)
    known = {key for key, group in meta.items() if any(m['collision_energy_ev'] for m in group)}
    lock = checked(LOCK, LOCK_SHA)
    infer, sha = inference_function()
    assert [lock[k] for k in ('rows', 'spectra', 'split', 'metadata', 'inference')] == [
        ROWS_SHA, SPEC_SHA, SPLIT_SHA, META_SHA, sha]
    mapping, slates, queries, unique = {}, {}, {}, {}
    for r in rows:
        key, mid, top = r['raw_truth_key14'], r['mid'], r['ordered_smiles'][:25]
        if key not in known or r['d_max'] >= .825 or len(top) < 2:
            continue
        if mid in lock['mapping']:
            assert lock['slates'][lock['mapping'][mid]] == top
            continue
        uid = unique.setdefault((key, tuple(top)), f'dev{len(unique)}')
        mapping[mid] = uid
        if uid in slates:
            continue
        slates[uid] = top
        queries[uid] = []
        for spec, info in zip(spectra[key], meta[key], strict=True):
            q = spec_record(spec)
            q.collision_energy_ev = np.asarray(info['collision_energy_ev'], dtype=float)
            queries[uid].append(q)
    assert len(known) == 250 and len(mapping) == 277 and len(unique) == 216
    print('Scoring', len(slates), 'new lists on', torch.cuda.get_device_name(), flush=True)
    channels = infer(slates, queries)
    scores = {uid: [[c.get(uid, {}).get(s) for c in channels] for s in top] for uid, top in slates.items()}
    out = dict(rows=ROWS_SHA, spectra=SPEC_SHA, metadata=META_SHA, lock=LOCK_SHA,
               script=digest(Path(__file__).read_bytes()), inference=sha, assets=KIT_SHA,
               mapping=mapping | lock['mapping'], slates=slates | lock['slates'], scores=scores | lock['scores'],
               seconds=time.monotonic() - start)
    assert len(out['mapping']) == 554 and len(out['scores']) == 421
    payload = json.dumps(out, allow_nan=False).encode()
    with ENERGY.open('xb') as f:
        f.write(payload)
    print(ENERGY, digest(payload), out['seconds'], flush=True)


if __name__ == '__main__':
    score()
