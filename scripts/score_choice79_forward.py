"""Score the fixed reserved lists with the two auxiliary forward models.

The evaluator uses the competition RDKit. Each model starts a fresh Python
process with a project-local target directory containing RDKit 2025.03.6 and
the four pure Python wheels from the ICEBERG bundle. No fitting is performed.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_choice79_cpu import E160_SHA, forward_plan
from scripts.score_isomer_lock import DIR, lock_queries
from scripts.score_isomer_spectra import spectrum_meta
from scripts.score_iter17_np import (ASSETS, DEFAULT_SOURCE, KIT_SHA, check_cells, checked, digest,
                                     formula, inference_function, inputs)

WORK = ROOT / 'artifacts/v169_forward_check_20261214'
FOUR = DIR / 'lock_e160_cpu.json'
FOUR_SHA = '3d5a33b76a75ba8bcd857014333229f3ef9b561afc38156795df5bf2ac75417c'
PACKAGES = {
    'gl': ('glacier', '53bf3f8724cb0d8ddbb104254deda88b0a90502e3ab031aa42cbbf010b38634d'),
    'ice': ('iceberg', '78ab2dff112b1e9a043a8025bf8b57839be3f4b94f2e87fc61becbef4c804f8b'),
}


def packages():
    dirs = {}
    for model, (name, sha) in PACKAGES.items():
        folder = ROOT / 'artifacts/ref_datasets' / name
        for rel, f in checked(folder / 'MANIFEST.json', sha)['files'].items():
            if rel != 'dataset-metadata.json' and digest((folder / rel).read_bytes()) != f['sha256']:
                raise ValueError('Forward dependency changed ' + rel)
        dirs[model] = folder
    return dirs


def source():
    meta = json.loads((DEFAULT_SOURCE/'kernel-metadata.json').read_bytes())
    cells = json.loads((DEFAULT_SOURCE/meta['code_file']).read_bytes())['cells']
    check_cells(cells)
    wrapper = [''.join(c['source']) for c in cells if c['cell_type'] == 'code'][35]
    compressed = ast.literal_eval(ast.parse(wrapper).body[1].value)
    code = zlib.decompress(base64.b64decode(compressed))
    if digest(code) != E160_SHA:
        raise ValueError('Unexpected e160 source')
    return code.decode().splitlines()


def supplementary(rows, four):
    """Library-protected queries consume late forward work before the final shield."""
    def identity(r):
        return r['raw_truth_key14'], tuple(r['ordered_smiles'][:25])
    known = {identity(r): four['mapping'][r['mid']] for r in rows if r['mid'] in four['mapping']}
    mapping, slates, reuse = {}, {}, {}
    extra = {}
    for r in rows:
        mid = r['mid']
        if mid in four['mapping'] or len(r['ordered_smiles']) < 2:
            continue
        assert r['d_max'] >= .825
        molecule = identity(r)
        if molecule in known:
            reuse[mid] = known[molecule]
            continue
        uid = extra.setdefault(molecule, 'protected'+str(len(extra)))
        mapping[mid] = uid
        slates[uid] = list(molecule[1])
    return dict(mapping=mapping, slates=slates, reuse=reuse)


def extra_cpu(rows, spectra, four, path):
    import torch
    if torch.cuda.is_available() or path.exists():
        raise RuntimeError('Use the CPU environment and a new output file')
    for p, sha in checked(ASSETS/'hashes.json', KIT_SHA).items():
        if digest((ROOT/p).read_bytes()) != sha:
            raise ValueError(p)
    torch.set_num_threads(3)
    infer, sha = inference_function()
    assert sha == four['inference']
    extra = supplementary(rows, four)
    queries = {extra['mapping'][r['mid']]: spectra[r['raw_truth_key14']] for r in rows if r['mid'] in extra['mapping']}
    assert queries.keys() == extra['slates'].keys()
    start = time.monotonic()
    print('Additional CPU lists', len(queries), flush=True)
    scores = infer(extra['slates'], queries)
    assert len(scores) == 4 and all(set(c) >= set(queries) for c in scores)
    extra['scores'] = {uid: [[c[uid].get(s) for c in scores] for s in top] for uid, top in extra['slates'].items()}
    extra.update(four=FOUR_SHA, script=digest(Path(__file__).read_bytes()), inference=sha, device='cpu',
                 torch_version=str(torch.__version__), elapsed=time.monotonic()-start)
    data = json.dumps(extra, allow_nan=False).encode()
    with path.open('xb') as f:
        f.write(data)
    print('Additional CPU evidence', len(queries), digest(data), extra['elapsed'], flush=True)


def runner_inputs(rows, spectra, four):
    from artifacts.ref_datasets.iceberg.fuse import build_ice_input, ice_candidates

    lines = source()
    scope = {'_ig_math': math}
    exec(compile('\n'.join(lines[20:21] + lines[82:133]), '<pinned H1N1>', 'exec'), scope)
    meta = spectrum_meta(inputs()[1])
    frame, cands, keys = [], {}, {}
    for row in rows:
        uid = four['mapping'].get(row['mid'])
        if uid is None:
            continue
        key = row['raw_truth_key14']
        top = row['ordered_smiles'][:25]
        assert four['slates'][uid] == top and keys.setdefault(uid, key) == key
        if uid in cands:
            continue
        chosen = ice_candidates(top, list(map(formula, top)), top_n=25)
        if chosen:
            cands[uid] = chosen
            for sp, info in zip(spectra[key], meta[key], strict=True):
                frame.append(dict(molecule_id=uid, instrument_type=info['instrument_type'], **vars(sp)))
    measurements = pd.DataFrame(frame)
    covered = build_ice_input(measurements, cands, covered_only=True)
    all_items = build_ice_input(measurements, cands, covered_only=False)
    gl, counts = scope['_fw_gl_items_h1n1'](covered, all_items)
    return {'ice': covered, 'gl': gl}, counts


def validate_scores(folder, model, items):
    scores = json.loads((folder / (model + '_out.json')).read_bytes())
    meta = json.loads((folder / (model + '_out.json.meta.json')).read_bytes())
    if not (meta['status'] == 'ok' and not meta['errors'] and meta['device'] == 'cuda'
            and meta['rdkit'] == '2025.03.6' and meta['n_mols_scored'] == meta['n_mols_covered'] > 0
            and meta['n_scored'] > 0 and meta['n_pred'] > 0):
        raise ValueError(meta)
    assert set(scores) == {it['mid'] for it in items}
    for it in items:
        values = scores[it['mid']]
        assert values.keys() == set(it['cands'])
        assert all(v is None or math.isfinite(v) for v in values.values())
    assert meta['n_scored'] == sum(v is not None for m in scores.values() for v in m.values())
    return scores, meta


def score(work, site, models, additional=False):
    dirs = packages()
    if not (site / 'rdkit').is_dir():
        raise ValueError('Expected an isolated RDKit target directory')
    rows, spectra = lock_queries()
    four = checked(FOUR, FOUR_SHA)
    items, counts = runner_inputs(rows, spectra, supplementary(rows, four) if additional else four)
    print('Distinct inputs', len(items['ice']), 'proxy', counts, flush=True)
    for model in models:
        batch = items[model]
        folder = work / model
        folder.mkdir(exist_ok=False, parents=True)
        inp, out = folder / (model + '_in.json'), folder / (model + '_out.json')
        with inp.open('x', encoding='utf8') as f:
            json.dump(batch, f, allow_nan=False)
        print(model, forward_plan(batch, 10**8)[1], digest(inp.read_bytes()), flush=True)
        cmd = [sys.executable, '-B', '-X', 'utf8', str(dirs[model] / (model + '_runner.py')),
               str(dirs[model]), str(inp), str(out), '--device', 'cuda', '--site', 'none',
               '--threads', '2', '--bs', '12' if model == 'gl' else '24', '--chunk-jobs', '600']
        subprocess.run(cmd, env=dict(os.environ, PYTHONPATH=str(site.resolve())), check=True)
        _, meta = validate_scores(folder, model, batch)
        print(model, meta['n_scored'], 'scored', meta['n_pred'], 'predictions', digest(out.read_bytes()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--site', type=Path, default=WORK / 'site')
    parser.add_argument('--model', choices=('gl', 'ice', 'both', 'extra-cpu'), default='both')
    parser.add_argument('--additional', action='store_true', help='Score only previously omitted shielded lists')
    args = parser.parse_args()
    if args.model == 'extra-cpu':
        extra_cpu(*lock_queries(), checked(FOUR, FOUR_SHA), args.work/'supplementary_cpu.json')
    else:
        score(args.work / 'supplementary' if args.additional else args.work, args.site,
              list(PACKAGES) if args.model == 'both' else [args.model], args.additional)
