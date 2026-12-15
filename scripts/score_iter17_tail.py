"""Run the published Iter17 ranks 2-25 model on the frozen local benchmark.

Uses the exact scoring function from the pinned notebook. Restrict checkpoint
loads to weights, reduce minibatches on the 4 GiB GPU and retain model outputs.
No truth fields are passed into the scoring function.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_iter17_kernel import DEFAULT_SOURCE, check_cells
from scripts.score_iter17_np import (ASSETS, CODE_SHA, KIT_SHA, ROWS_SHA, SPEC_SHA, checked,
                                     digest, inference_function, inputs, spec_record)

TAIL = ROOT / 'artifacts/iter17_tail_20261214'
MODELS = TAIL / 'models'
CHECKSUM = 'bcf48493e974d919b2da3581146e6e4b4bef3215bdb682698eac4a2d230d7c45'
FOUR_SHA = 'bc8a2fd9775f68e827c1527c6156b3b7a8a491611d3e9a6a3b860943613cc3b4'
EXTRA_SHA = '845caed5fa8c4b6b4438ed859ebba1c7ffcf06f382ad4e59be1113543bf73927'
BITS = ROOT / 'artifacts/ref_datasets/v2_pool/fp_bits.npy'
CODE = ROOT / 'artifacts/ref_datasets/v4b/code'
FEATURES = {BITS: 'c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677',
            CODE / 'casmi/chem.py': '99474f23d8a67040b0c0f8c70e73592a6f7f656f50103e350ca473451e2169f1',
            CODE / 'casmi/fpnet6.py': '32542bb0039b2d24d9911030559f13221e630cef7df0d10c7d65f54424da2633',
            CODE / 'casmi/__init__.py': digest(b'')}


def tail_eligible(r):
    return r['d_max'] < .80 and len(r['ordered_smiles']) >= 3


def score_missing(base, rows, specs, output):
    """Score the extra lists without a same-formula challenger in the first 25."""
    import time
    start = time.monotonic()
    for path, sha in checked(ASSETS / 'hashes.json', KIT_SHA).items():
        if digest((ROOT / path).read_bytes()) != sha:
            raise ValueError(path)
    fn, sha = inference_function()
    assert sha == base['inference_sha256']
    slates, queries, mapping, unique = {}, {}, {}, {}
    for r in rows:
        mid = r['mid']
        if mid in base['mapping'] or not tail_eligible(r):
            continue
        top, key = r['ordered_smiles'][:25], mid.rsplit('_', 1)[0]
        token = key, tuple(top)
        if token not in unique:
            uid = str(len(unique))
            unique[token] = uid
            slates[uid] = top
            queries[uid] = [spec_record(s) for s in specs[key]]
        mapping[mid] = unique[token]
    assert len(slates) == 130 and len(mapping) == 174
    columns = fn(slates, queries)
    scores = {k: [[c.get(k, {}).get(s) for c in columns] for s in ss] for k, ss in slates.items()}
    export = dict(inference_sha256=sha, original_export=FOUR_SHA, elapsed=time.monotonic()-start,
                  slates=slates, mapping=mapping, scores=scores, channels=base['channels'])
    with output.open('x', encoding='utf8') as f:
        json.dump(export, f, allow_nan=False)


def runtime():
    for p, sha in FEATURES.items():
        if digest(p.read_bytes()) != sha:
            raise ValueError(f'Feature code or bits changed at {p}')
    for name, sha in checked(TAIL / 'hashes.json', CHECKSUM).items():
        if digest((MODELS / name).read_bytes()) != sha:
            raise ValueError(f'Model dependency changed at {name}')
    meta = json.loads((DEFAULT_SOURCE / 'kernel-metadata.json').read_bytes())
    cells = json.loads((DEFAULT_SOURCE / meta['code_file']).read_bytes())['cells']
    check_cells(cells)
    source = ''.join([c for c in cells if c['cell_type'] == 'code'][-2]['source'])
    source = source[source.index('import importlib.util'):source.index('def _run_neon17_cell39')]
    source = source.replace('weights_only=False', 'weights_only=True')
    for old in ('bs: int = 128', 'bs: int = 64', 'bs_g: int = 384', 'bs_m: int = 512'):
        source = source.replace(old, old.split('=')[0] + '= 16')
    # Capture normalized scores without changing the order or the fusion arithmetic.
    line = '        sc = -np.log1p(ix) + w_log * sig'
    assert source.count(line) == 1
    source = source.replace(line, line + '\n        recorded[mid] = dict(signal=sig.tolist(),'
                            ' channels={m: model_scores[m][mid].tolist() for m in model_names})')
    namespace = dict(recorded={}, __name__='iter17_local')
    exec(compile(source, '<pinned Iter17 tail>', 'exec'), namespace)
    return namespace['run_neon17_e160_12arch_fdb_fusion'], namespace['recorded'], digest(source.encode())


def run(out, base, extra, rows, specs, limit):
    import pandas as pd
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this validation')
    infer, recorded, sha = runtime()
    assert extra['inference_sha256'] == base['inference_sha256'] and extra['original_export'] == FOUR_SHA
    assert not set(base['mapping']).intersection(extra['mapping'])
    lookup, unique, spectra, candidates, shields = {}, {}, [], [], {}
    four = {key: {} for key in ('v10', 'v9', 'cp', 'v11')}
    for r in rows:
        if not tail_eligible(r):
            continue
        mid, top = r['mid'], r['ordered_smiles'][:25]
        key = mid.rsplit('_', 1)[0]
        token = key, tuple(top)
        if token not in unique:
            if limit and len(unique) >= limit:
                continue
            uid = f'q{len(unique)}'
            unique[token] = uid
            shields[uid] = r['d_max']
            candidates.append(dict(molecule_id=uid, smiles=';'.join(top)))
            spectra.extend(dict(molecule_id=uid, **vars(spec_record(s))) for s in specs[key])
            data = base if mid in base['mapping'] else extra
            idx = data['mapping'][mid]
            assert data['slates'][idx] == top and len(data['scores'][idx]) == len(top)
            for i, channel in enumerate(four.values()):
                channel[uid] = {s: v[i] for s, v in zip(top, data['scores'][idx]) if v[i] is not None}
        lookup[mid] = unique[token]
    out.mkdir(parents=True, exist_ok=False)
    sub = out / 'submission.csv'
    test = out / 'spectra.parquet'
    pd.DataFrame(candidates).to_csv(sub, index=False)
    pd.DataFrame(spectra).to_parquet(test, index=False)
    print('Lists', len(candidates), 'tier records', len(lookup), 'spectra', len(spectra), flush=True)
    audit = infer(out, sub, jn4_cache=four, test_parquet=test, assets_root=MODELS, device='cuda',
                  models_dir_override=MODELS, lib_shield_override=shields, fp_bits_override=BITS,
                  v2_pool_override=out, casmi_code_override=CODE)
    print(audit, flush=True)
    assert audit['status'] == 'written' and audit['all_eight_self_ok'] and audit['r1_moved'] == 0
    assert audit['n_active'] == len(candidates) == len(recorded)
    output = pd.read_csv(sub, dtype=str, keep_default_na=False)
    answers = {r.molecule_id: r.smiles.split(';') for r in output.itertuples()}
    assert len(output) == len(answers) == len(candidates)
    for r in candidates:
        before, after = r['smiles'].split(';'), answers[r['molecule_id']]
        assert before[0] == after[0] and sorted(before) == sorted(after)
    export = dict(baseline=ROWS_SHA, spectra=SPEC_SHA, parent=CODE_SHA, four=FOUR_SHA, extension=EXTRA_SHA,
                  script=digest(Path(__file__).read_bytes()), inference=sha, assets=CHECKSUM,
                  features={str(p.relative_to(ROOT)): h for p, h in FEATURES.items()},
                  limit=limit, device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
                  audit=audit, mapping=lookup, recorded=recorded, answers=answers)
    with (out / 'result.json').open('x', encoding='utf8') as f:
        json.dump(export, f, allow_nan=False)
    print('Peak tensor MiB', export['peak_bytes']/2**20, digest((out / 'result.json').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--limit', type=int, default=0)
    cli.add_argument('--output', type=Path, default=TAIL / 'full')
    cli.add_argument('--rebuild-extra', type=Path)
    args = cli.parse_args()
    rows, spectra = inputs()
    base = checked(ASSETS / 'scores.json', FOUR_SHA)
    if args.rebuild_extra:
        score_missing(base, rows, spectra, args.rebuild_extra)
    else:
        extra = checked(ASSETS / 'tail_extension.json', EXTRA_SHA)
        run(args.output, base, extra, rows, spectra, args.limit)
