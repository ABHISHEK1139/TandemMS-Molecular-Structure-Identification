"""Isolate the four public e160 scorers on frozen NP slates. Run with venv_gpu.

The public inference blocks are from jnliang via the pinned cosmorin release in
build_iter17_kernel. Only the scoring loops are used. Safe checkpoint loads,
strict spectrum conversion, and no access to truth from the model inputs.
"""
from __future__ import annotations
import argparse
import ast
import base64
import hashlib
import json
import sys
import textwrap
import time
import zlib
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_iter17_kernel import DEFAULT_SOURCE, check_cells, digest, CODE_SHA

ASSETS = ROOT / 'artifacts/iter17_local_20261214'
COHORT = ROOT / 'artifacts/mist_np_gate_20261212'
ROWS_SHA = '876324448d9fef21cc07f4dd7c4273408cd20b1e50ce303b775b9990c73c7052'
SPEC_SHA = 'da8853e6e49730436154e9d587bfe90e8129722ace7c0f24db04e1bf2165e19c'
KIT_SHA = 'a0ed6bb0220b8aa01e86cf4ffe8204062759956335673b055be7bd59baa80d8e'


def checked(path, sha):
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError(f'Input changed: {path}')
    return json.loads(data)


def inputs():
    rows = checked(COHORT / 'baseline_rows.json', ROWS_SHA)['rows']
    specs = checked(COHORT / 'primary_queries.json', SPEC_SHA)['rows']
    if rdBase.rdkitVersion != '2026.03.3' or len(rows) != 1836:
        raise RuntimeError('Unexpected identity or validation contract')
    spectra = {r['raw_key14']: r['spectra'] for r in specs if r['included_in_primary_metrics']}
    return rows, spectra


@lru_cache(None)
def formula(s):
    return CalcMolFormula(Chem.MolFromSmiles(s))


def inference_function():
    meta = json.loads((DEFAULT_SOURCE / 'kernel-metadata.json').read_bytes())
    cells = json.loads((DEFAULT_SOURCE / meta['code_file']).read_bytes())['cells']
    check_cells(cells)
    source = [''.join(c['source']) for c in cells if c['cell_type'] == 'code'][35]
    tree = ast.parse(source)
    lines = zlib.decompress(base64.b64decode(ast.literal_eval(tree.body[1].value))).decode().splitlines()
    imports = '\n'.join(lines[4:14])
    kits = "_audit = {}\n" + textwrap.dedent('\n'.join(lines[215:234])).replace('/kaggle/input', ASSETS.as_posix())
    scoring = textwrap.dedent('\n'.join(lines[334:699])).replace('weights_only=False', 'weights_only=True')
    scoring = scoring.replace('except Exception:', 'except (ValueError, TypeError, ArithmeticError):')
    for suffix in ['v10', 'v9', 'cp', 'v11']:
        line = f"_audit['n_{suffix}_scored'] = len(_{suffix}_out)"
        scoring = scoring.replace(line, line + '\nprint(_audit, flush=True)')
    body = "_audit = {}\n" + scoring + '\nreturn _v10_out, _v9_out, _cp_out, _v11_out'
    script = imports + '\n' + kits + '\ndef infer(_top25_by_mid, _qrows):\n' + textwrap.indent(body, '    ')
    ns = {'_identify': lambda s: (None, formula(s))}
    exec(compile(script, '<pinned e160 inference>', 'exec'), ns)
    return ns['infer'], digest(script.encode())


def spec_record(s):
    return SimpleNamespace(precursor_mz=s['precursor_mz'], ms2_mzs=s['mz'],
                           ms2_normalized_intensities=s['intensity'], adduct=s['adduct'],
                           ionization_mode='positive' if s['adduct'].endswith('+') else 'negative',
                           collision_energy_ev=None)


def run(output, limit):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The local validation run requires CUDA')
    if output.exists():
        raise FileExistsError(output)
    start = time.monotonic()
    hashes = checked(ASSETS / 'hashes.json', KIT_SHA)
    for name, expected in hashes.items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f'Changed public scorer dependency: {name}')
    rows, spectra = inputs()
    fn, code = inference_function()
    slates, queries, mapping, unique = {}, {}, {}, {}
    for row in rows:
        top = row['ordered_smiles'][:25]
        if row['d_max'] >= 0.825 or len(top) < 2 or not any(formula(s) == formula(top[0]) for s in top[1:]):
            continue
        key = row['mid'].rsplit('_', 1)[0]
        token = (key, tuple(top))
        if token not in unique:
            if limit and len(unique) >= limit:
                continue
            uid = str(len(unique))
            unique[token] = uid
            slates[uid] = top
            queries[uid] = [spec_record(s) for s in spectra[key]]
        mapping[row['mid']] = unique[token]
    print(f'{len(slates)} unique slates, {len(mapping)} tier records', flush=True)
    columns = fn(slates, queries)
    scores = {k: [[c.get(k, {}).get(s) for c in columns] for s in candidates] for k, candidates in slates.items()}
    export = dict(parent=CODE_SHA, inference_sha256=code, source_sha256=digest(Path(__file__).read_bytes()),
                  model_hashes=hashes, device=torch.cuda.get_device_name(), training_overlap='unknown',
                  baseline_sha256=ROWS_SHA, spectra_sha256=SPEC_SHA, elapsed=time.monotonic()-start,
                  limit=limit, mapping=mapping, slates=slates, scores=scores,
                  channels=['v10','v9','crossphys','v11'], collision_energy='missing in frozen export')
    with output.open('x', encoding='utf8') as handle:
        json.dump(export, handle, allow_nan=False)
    print('Wrote', output, digest(output.read_bytes()), export['elapsed'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ASSETS/'scores.json')
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    run(args.output, args.limit)
