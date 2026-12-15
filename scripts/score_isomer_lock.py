"""Run the four e160 spectrum scorers with restored energy on the reserved queries."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_isomer_spectra import DIR, META_SHA, spectrum_meta
from scripts.score_iter17_np import (ASSETS, KIT_SHA, ROWS_SHA, SPEC_SHA, checked, digest,
                                     inference_function, inputs, spec_record)

SPLIT = ROOT / 'artifacts/ref_datasets/training_code/fpnet_v2/np_split.parquet'
SPLIT_SHA = 'a231fae064b982108799ab827b6a5e06195490b68d366ef004f7ff33dd23f490'


def lock_queries():
    assert digest(SPLIT.read_bytes()) == SPLIT_SHA
    members = {r['key'] for r in pq.read_table(SPLIT, columns=['key','split']).to_pylist() if r['split']=='lock'}
    rows, spectra = inputs()
    meta = spectrum_meta(spectra)
    selected = [r for r in rows if r['truth_official_key14'] in members]
    assert len(selected) == 3*len(members) == 375
    queries = {}
    for r in selected:
        key = r['raw_truth_key14']
        if key in queries:
            continue
        specs = []
        for s, m in zip(spectra[key], meta[key], strict=True):
            sp = spec_record(s)
            sp.collision_energy_ev = np.asarray(m['collision_energy_ev'], dtype=float)
            specs.append(sp)
        queries[key] = specs
    return selected, queries


def score(path):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if path.exists():
        raise FileExistsError(path)
    t0 = time.monotonic()
    for p, sha in checked(ASSETS/'hashes.json', KIT_SHA).items():
        if digest((ROOT/p).read_bytes()) != sha:
            raise ValueError(p)
    rows, queries = lock_queries()
    slates, inputs_by_id, ids, mapping = {}, {}, {}, {}
    for r in rows:
        if r['d_max'] >= .825 or len(r['ordered_smiles']) < 2:
            continue
        key, top = r['raw_truth_key14'], r['ordered_smiles'][:25]
        uid = ids.setdefault((key, tuple(top)), f'list{len(ids)}')
        mapping[r['mid']] = uid
        slates[uid] = top
        inputs_by_id[uid] = queries[key]
    print('Reserved lists',len(ids),'tier records',len(mapping), flush=True)
    infer, sha = inference_function()
    result = infer(slates, inputs_by_id)
    scores = {uid:[[ch.get(uid, {}).get(s) for ch in result] for s in top] for uid, top in slates.items()}
    out = dict(rows=ROWS_SHA, spectra=SPEC_SHA, split=SPLIT_SHA, metadata=META_SHA, script=digest(Path(__file__).read_bytes()),
               inference=sha, mapping=mapping, slates=slates, scores=scores, elapsed=time.monotonic()-t0)
    payload = json.dumps(out, allow_nan=False).encode('utf8')
    with path.open('xb') as f:
        f.write(payload)
    print('Lock e160', digest(payload), out['elapsed'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIR/'lock_e160.json')
    score(parser.parse_args().output)
