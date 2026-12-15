"""Replay the v165 notebook cell with measured energies and one excluded fold per identity."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_isomer_kernel import replace_once
from scripts.build_v165_kernel import DEFAULT_OUTPUT
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_iter17_tail import lower_ranks, reproduce
from scripts.evaluate_v165_v167 import A, BUNDLES, S, folds, sha
from scripts.score_isomer_spectra import DREAMS, META_SHA, MODULE_SHA, WEIGHTS_SHA, spectrum_meta
from scripts.score_iter17_np import ASSETS, ROWS_SHA, SPEC_SHA, checked, digest, inputs, spec_record
from scripts.score_iter17_tail import BITS, CHECKSUM, CODE, EXTRA_SHA, FEATURES, FOUR_SHA, MODELS, TAIL, tail_eligible
from scripts.score_v165_energy import ENERGY

ENERGY_SHA = 'c4da5ae5ba902e80de2f23e371e34dc3800521194d39231601e7421ac41c65c3'
NOTEBOOK_SHA = '1b27de9cdf23104e7bc9e2036240e2b1e2427ea299381d5a170edac3469fdf84'
OOF = S / 'v165_v167_oof_20261214T165111Z.json'
OOF_SHA = 'cfb2db21aca28606d8452989fc9a7364f0b31bde4bd348984883a91fb89c769b'


def inputs_with_energy():
    rows, specs = inputs()
    meta = spectrum_meta(specs)
    energy = checked(ENERGY, ENERGY_SHA)
    assert (energy['rows'], energy['spectra'], energy['metadata']) == (ROWS_SHA, SPEC_SHA, META_SHA)
    original, extra = checked(ASSETS / 'scores.json', FOUR_SHA), checked(ASSETS / 'tail_extension.json', EXTRA_SHA)
    bank = {}
    for r in rows:
        m = r['mid']
        src = next((z for z in (energy, original, extra) if m in z['mapping']), None)
        if src is None:
            assert not tail_eligible(r)
            continue
        j = src['mapping'][m]
        assert r['ordered_smiles'][:25] == src['slates'][j]
        if any(sp['collision_energy_ev'] for sp in meta[r['raw_truth_key14']]):
            assert src is energy
        bank[m] = np.asarray(src['scores'][j], dtype=float)
    return rows, specs, meta, bank


def choices(rows, specs, bank, permutations):
    locked = {}
    for tier in TIERS:
        candidates = []
        for r in rows:
            mid = r['mid']
            if mid not in bank or r['tier'] != tier or r['d_max'] >= .825:
                continue
            perm = permutations[mid]
            pick = challenger([r['ordered_smiles'][i] for i in perm], [r['ordered_official_keys'][i] for i in perm],
                              bank[mid][perm])
            blind = all(s['adduct'] not in COVERED for s in specs[r['raw_truth_key14']])
            candidates.append(dict(mid=mid, pick=pick, blind=blind))
        locked.update(moves(candidates, True))
    return locked


def stage(folder, evidence):
    for name, h in checked(TAIL / 'hashes.json', CHECKSUM).items():
        assert sha(MODELS / name) == h
    for p, h in FEATURES.items():
        assert sha(p) == h
    deps = {DREAMS / 'dreamsfp_d2.pt': WEIGHTS_SHA, DREAMS / 'dreams_model.py': MODULE_SHA}
    for name in ('meta_ranker_infer_v2.py', 'meta_models.json.zlib', 'meta_arrays.npz'):
        p = BUNDLES[165] / name
        deps[p] = evidence['hashes'][str(p.relative_to(ROOT))]
    folder.mkdir()
    for p, h in deps.items():
        assert sha(p) == h
        dest = folder / p.name
        try:
            dest.hardlink_to(p)
        except OSError:
            shutil.copyfile(p, dest)


def packaged(fold_by_id, observed, *, output=DEFAULT_OUTPUT, notebook_sha=NOTEBOOK_SHA, parent_orders=None):
    info = json.loads((output / 'kernel-metadata.json').read_bytes())
    nb = checked(output / info['code_file'], notebook_sha)
    code = ''.join([c for c in nb['cells'] if c['cell_type'] == 'code'][39]['source'])
    code = code[code.index('import importlib.util'):code.index('def _run_neon17_cell39')]
    code = code.replace('weights_only=False', 'weights_only=True')
    for old in ('bs: int = 128', 'bs: int = 64', 'bs_g: int = 384', 'bs_m: int = 512'):
        code = code.replace(old, old.split('=')[0] + '= 16')
    # A closure in the held-out predictor keeps the ranker alive past the
    # lifetime of the staging directory. Release its lazy NPZ handle on Windows.
    load = '            _mr_ranker = _mr_mod.SwarmMetaRankerV2(_mr_dir)'
    code = replace_once(code, load, load + '''
            with _mr_ranker.arr as archive:
                _mr_ranker.arr = {k: archive[k] for k in archive.files if k.startswith(('all_', 'd2_'))
                                  or k.endswith(('_med', '_mean', '_scale'))}''')
    # Leave the packaged margin, sorting, lock handling and feature pipeline in place.
    # Only route the five-fold score average to the model held out for this query.
    anchor = '            _c2a_lock = (mid in _c2a_fired_mids)'
    code = replace_once(code, anchor, anchor + '''
            _mr_ranker.score_molecule = lambda X, X79, edge: _mr_ranker.predict_fold(X, X79, edge, fold_by_id[mid])
            observed[mid] = (_cos8_mat, _jn4_raw, _d2t, _d2c, _d2e1, _c2a_lock, _X_meta)''')
    scope = dict(__name__='v165_replay', fold_by_id=fold_by_id, observed=observed)
    if parent_orders is not None:
        anchor = '        _reordered_by_mid[mid] = reordered'
        code = replace_once(code, anchor, anchor + '\n        parent_orders[mid] = reordered.copy()')
        scope['parent_orders'] = parent_orders
    exec(compile(code, '<v165 packaged scoring cell>', 'exec'), scope)
    return scope['run_neon17_e160_12arch_fdb_fusion'], digest(code.encode())


def control(perm, pick, eight, four, names):
    order = list(perm)
    if pick is not None:
        order.insert(0, order.pop(pick))
    if eight is None:
        return order
    signal, _ = reproduce(dict(zip(names, eight[order].T, strict=True)), four[order])
    return lower_ranks(order, signal)


def run(strict=None):
    from scripts.evaluate_v165_v167 import infer
    if not torch.cuda.is_available():
        raise RuntimeError('Use venv_gpu')
    torch.set_num_threads(1)
    rows, specs, meta, bank = inputs_with_energy()
    split = folds(rows)
    orig = {r['mid']: list(range(min(25, len(r['ordered_smiles'])))) for r in rows}
    locked = choices(rows, specs, bank, orig)
    assert len(locked) == 26
    evidence = checked(OOF, OOF_SHA)
    old = {r['mid']: r for r in evidence['rows']}
    results, audits, numeric = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='v165_replay_', dir=S) as temp:
        assets = Path(temp) / 'inputs'
        stage(assets, evidence)
        if strict is not None:
            strict.stage(assets, evidence)
        for tier in TIERS:
            work = Path(temp) / tier
            work.mkdir()
            batch = [r for r in rows if r['tier'] == tier]
            candidates, measurements, protected = [], [], []
            channels = {n: {} for n in infer.FOUR_NAMES}
            shields, held_out, observed, pre = {}, {}, {}, {}
            for i, r in enumerate(batch):
                uid, mid, key = f'case{i}', r['mid'], r['raw_truth_key14']
                order = orig[mid].copy()
                if not order:
                    continue
                if mid in locked:
                    j = locked[mid]
                    order[0], order[j] = order[j], order[0]
                    protected.append(dict(mid=uid))
                pre[uid] = order
                if tail_eligible(r):
                    held_out[uid] = split[r['truth_official_key14']]
                    assert old[mid]['fold'] == held_out[uid]
                top = r['ordered_smiles'][:25]
                candidates.append(dict(molecule_id=uid, smiles=';'.join(top[j] for j in order)))
                shields[uid] = float(r['d_max'])
                for s, info in zip(specs[key], meta[key], strict=True):
                    raw = vars(spec_record(s))
                    raw['collision_energy_ev'] = info['collision_energy_ev']
                    measurements.append(dict(molecule_id=uid, **raw))
                if mid in bank:
                    for col, d in enumerate(channels.values()):
                        d[uid] = {s: v for s, v in zip(top, bank[mid][:, col], strict=True) if np.isfinite(v)}
            (work / 'c2a_real_audit.json').write_text(json.dumps(dict(written=len(protected), fired=protected,
                                                                     fallback_unchanged=False)))
            sub, test = work / 'submission.csv', work / 'spectra.parquet'
            pd.DataFrame(candidates).to_csv(sub, index=False)
            pd.DataFrame(measurements).to_parquet(test, index=False)
            parents = {}
            options = {} if strict is None else dict(output=strict.output, notebook_sha=strict.notebook_sha,
                                                      parent_orders=parents)
            fn, code_sha = packaged(held_out, observed, **options)
            print(tier, 'lists', len(candidates), 'active', len(held_out), 'locks', len(protected), flush=True)
            audit = fn(work, sub, jn4_cache=channels, test_parquet=test, assets_root=assets, device='cuda',
                       models_dir_override=MODELS, lib_shield_override=shields, fp_bits_override=BITS,
                       v2_pool_override=work, casmi_code_override=CODE)
            assert audit['status'] == 'written' and audit['all_eight_self_ok'] and audit['meta_ranker_ok']
            assert audit['d2_ok'] and audit['d2_scored'] == len(held_out) and set(observed) == set(held_out)
            assert audit['meta_r1_margin'] == .35 and audit['c2a_fired_shielded'] == len(protected)
            assert audit['graph_fail'] == audit['fp_stats']['rdkit_fail'] == 0
            audits[tier] = audit
            answers = pd.read_csv(sub, dtype=str, keep_default_na=False).set_index('molecule_id').smiles.to_dict()
            assert set(answers) == set(pre)
            if strict is not None:
                strict.check_tier(batch, answers, parents, held_out, locked, old, audit)
                answers.update({uid: ';'.join(order) for uid, order in parents.items()})
            moved = 0
            for i, r in enumerate(batch):
                uid, mid = f'case{i}', r['mid']
                top = r['ordered_smiles'][:25]
                after = [top.index(s) for s in answers[uid].split(';')] if top else []
                assert sorted(after) == orig[mid]
                assert mid not in locked or after[0] == locked[mid]
                eight = None
                if uid in observed:
                    e, j, tan, cos, e1, lock, features = observed[uid]
                    undo = np.argsort(pre[uid])
                    np.testing.assert_allclose(j[undo], bank[mid], equal_nan=True, rtol=0, atol=0)
                    assert lock == (mid in locked) and np.isfinite(e).all() and np.isfinite(e1).all()
                    eight = e[undo]
                    numeric[mid] = np.column_stack((eight, tan[undo], cos[undo], e1[undo], features[undo]))
                    moved += int(after[0] != pre[uid][0])
                else:
                    assert after == pre.get(uid, [])
                base = control(orig[mid], locked.get(mid), eight, bank.get(mid), infer.EIGHT_NAMES)
                results[mid] = dict(base=base, v165=after, pick=locked.get(mid), fold=held_out.get(uid))
            assert moved == audit['r1_moved']
        if strict is None:
            save_replay(numeric, results, audits, code_sha)
        else:
            strict.save(results, audits, code_sha)


def save_replay(numeric, results, audits, code_sha):
    assert len(numeric) == 1380 and len(results) == 1836
    now = datetime.now(timezone.utc)
    cache = S / f'v165_replay_{now:%Y%m%dT%H%M%SZ}.npz'
    with cache.open('xb') as f:
        np.savez_compressed(f, **numeric)
    out = dict(utc=now.isoformat(), inputs=ROWS_SHA, spectra=SPEC_SHA, energy=ENERGY_SHA, meta=META_SHA,
               notebook=NOTEBOOK_SHA, model_manifest=OOF_SHA, runtime=code_sha, script=sha(Path(__file__)),
               device=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated() / 2**20,
               features=cache.name, features_sha=sha(cache), audits=audits, orders=results)
    path = cache.with_suffix('.json')
    with path.open('x') as f:
        json.dump(out, f, allow_nan=False)
    print(path, sha(path), flush=True)


if __name__ == '__main__':
    run()
