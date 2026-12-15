"""Replay exported models with only the fold that excluded each official identity.

Use the frozen 12 neural score exports and FIORA predictions. Rebuild the
multi-spectrum features on CUDA. Write per-query evidence before computing
metrics so alternative insertion policies can be priced on identical inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'artifacts'
S = A / 'scratch'
V = A / 'validation'
BUNDLES = {v: A / f'swarm_v{v}_bundle' for v in (165, 166, 167)}
sys.path[:0] = list(map(str, (ROOT, A / 'ref_datasets/v4b/code', A / 'ref_datasets/dreamsfp_d2', BUNDLES[165])))

import meta_ranker_infer_v2 as infer
from casmi import chem, fpnet6, spectra as spmod
from scripts.build_v165_kernel import ranker_spectra
from scripts.evaluate_iter17_np import COVERED, TIERS, challenger, moves
from scripts.evaluate_iter17_swap import swap
from scripts.score_iter17_np import ASSETS, ROWS_SHA, SPEC_SHA, checked, inputs, spec_record
from scripts.score_iter17_tail import BITS, EXTRA_SHA, FOUR_SHA, TAIL, tail_eligible
from src.inference import kaggle_mm_helpers as mm
from src.models.spec2mol_runtime import load_dreams_fp_safe


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def folds(rows):
    # Weight by the number of candidate observations. Two-candidate slates
    # participated in training even though the runtime only reranks K >= 3.
    ids = np.array([r['truth_official_key14'] for r in rows if len(r['ordered_smiles']) >= 2
                    for _ in r['ordered_smiles'][:25]])
    assert len(ids) == 35424 and len(set(ids)) == 588
    holdout = {}
    for fold, (train, test) in enumerate(GroupKFold(5).split(ids, groups=ids)):
        keys = set(ids[test])
        assert not keys.intersection(ids[train]) and not keys.intersection(holdout)
        holdout.update(dict.fromkeys(keys, fold))
    return holdout


def c2a(rows, specs, four):
    locked = {}
    for tier in TIERS:
        choices = []
        for r in rows:
            mid = r['mid']
            if r['tier'] != tier or mid not in four['mapping']:
                continue
            uid = four['mapping'][mid]
            top = r['ordered_smiles'][:25]
            assert four['slates'][uid] == top
            pick = challenger(top, r['ordered_official_keys'][:25], four['scores'][uid])
            blind = not any(s['adduct'] in COVERED for s in specs[r['raw_truth_key14']])
            choices.append(dict(mid=mid, pick=pick, blind=blind))
        locked.update(moves(choices, True))
    assert len(locked) == 26
    return locked


def exposure():
    tab = pd.read_parquet(A / 'spec2mol_data/structs.parquet', columns=['scorer_key', 'mol_id', 'is_np_example'])
    sp = pd.read_parquet(A / 'spec2mol_data/spec_meta.parquet', columns=['mol_id', 'is_holdout'])
    exposed = tab.mol_id.isin(sp.loc[~sp.is_holdout, 'mol_id'])
    return set(tab.loc[exposed, 'scorer_key']), set(tab.loc[tab.is_np_example, 'scorer_key'])


def query_frame(mids, specs, meta):
    frame = []
    for mid in mids:
        key = mid.split('_')[0]
        for sp, info in zip(specs[key], meta[key]['spectra'], strict=True):
            assert sp['adduct'] == info['adduct'] and abs(sp['precursor_mz'] - info['precursor_mz']) < 1e-4
            record = vars(spec_record(sp))
            record['collision_energy_ev'] = info['collision_energy_ev']
            frame.append(dict(molecule_id=mid, **record))
    return pd.DataFrame(frame)


@torch.inference_mode()
def d2_queries(specs, meta):
    keys = sorted(specs)
    frame = query_frame(keys, specs, meta)
    single, spans, merged, mspans, bins = ranker_spectra(keys, frame, chem, fpnet6, spmod.merge_spectra)
    model = load_dreams_fp_safe(A / 'ref_datasets/dreamsfp_d2/dreamsfp_d2.pt', device='cuda')

    def encode(items):
        return np.concatenate([model(*fpnet6.collate(items[i:i+64], 'cuda'))[0].float().cpu().numpy()
                               for i in range(0, len(items), 64)])

    zs, zm = encode(single), encode(merged)
    ref = np.load(S / 'd2_per_spec_logits_np.npz')
    ref2 = np.load(S / 'class3_query_embeddings.npz')
    assert list(ref2['qkeys']) == keys
    combined, individual = {}, {}
    for key, (a, b), (c, d) in zip(keys, spans, mspans, strict=True):
        assert b > a and d > c
        assert bins[key] == [(s['ce_bins10'] or [None])[0] for s in meta[key]['spectra'][:16]]
        smeta = [(s['mode'], s['adduct_ix'], e) for s, e in zip(single[a:b], bins[key], strict=True)]
        combined[key] = 0.5 * (zs[a:b].mean(0) + zm[c:d].mean(0))
        individual[key] = (smeta, zs[a:b])
    err = dict(single=float(np.max(abs(zs - ref['logits']))),
               combined=float(np.max(abs(np.stack(list(combined.values())) - ref2['d2_z']))))
    print('D2 max absolute logit differences', err, 'spectra', len(zs), len(zm), flush=True)
    assert max(err.values()) < 1e-3
    return combined, individual, err


def fingerprints(rows, bits):
    smiles = sorted({s for r in rows for s in r['ordered_smiles']})
    cache = S / 'np_fp36k_cache.npz'
    assert sha(cache) == '6f8a8bf2d08fe46c2ecc0010ab28523c264be69bfd7e73182d196cb3f17a1eef'
    with np.load(cache) as data:
        packed, valid = data['fp10k'], data['ok10k']
    assert len(smiles) == len(valid)
    for i in range(0, len(smiles), 397):
        np.testing.assert_array_equal(np.unpackbits(packed[i])[:len(bits)], chem.raw_fingerprint(smiles[i])[bits])
    return {s: i for i, s in enumerate(smiles)}, packed, valid


def score():
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    raw, specs = inputs()
    rows = {r['mid']: r for r in raw}
    split = folds(raw)
    seen, examples = exposure()
    four = checked(ASSETS / 'scores.json', FOUR_SHA)
    extra = checked(ASSETS / 'tail_extension.json', EXTRA_SHA)
    tail = checked(TAIL / 'full/result.json', 'df4475e5deb43a083c1f40e65d8d7af45a6710eb184c6627626dd6c2d393b356')
    meta = checked(S / 'np_gate_per_spec_meta.json', '3bf5dc6c9d341e89c0e968e7b5d48c9354eb16270582d01b9a2be4a3d3626edd')['by_raw_key14']
    fiora = checked(S / 'fiora_np_per_spec_scores.json', '07afafd092fc6c896eb90f2e0f06b1dbb610a515285fda7a8b7c3125b0d099ad')['mean']
    active = [mid for mid, r in rows.items() if tail_eligible(r)]
    locked = c2a(raw, specs, four)
    assert set(active) == set(tail['mapping']) and len(active) == 1380 and set(locked) <= set(active)
    assert sum(r['truth_official_key14'] in seen for r in raw) == 3 * 226
    combined, individual, err = d2_queries(specs, meta)
    top, idx, d2, tan, cos, fps = {}, {}, {}, {}, {}, {}
    bits = np.load(BITS)
    smiles_index, packed, valid = fingerprints(raw, bits)
    for mid in active:
        r = rows[mid]
        ss = r['ordered_smiles'][:25]
        order = list(range(len(ss)))
        if mid in locked:
            order = swap(order, locked[mid])
        idx[mid] = order
        top[mid] = [ss[i] for i in order]
        indices = [smiles_index[s] for s in top[mid]]
        f = np.unpackbits(packed[indices], axis=1, count=len(bits))
        assert valid[indices].all()
        fps[mid] = f, valid[indices]
        z = combined[r['raw_truth_key14']].astype(float)
        d2[mid] = z
        p = 1. / (1. + np.exp(-np.clip(z, -20., 20.)))
        fdot = f @ p
        tan[mid] = fdot / np.maximum(1e-9, f.sum(1) + p @ p - fdot)
        cos[mid] = (f @ z) / np.sqrt(np.maximum(1., f.sum(1)))
    del packed
    df = query_frame(active, specs, meta)
    single, spans, merged, mspans, _ = ranker_spectra(active, df, chem, fpnet6, spmod.merge_spectra)
    sf, sc, sctx, s_info = mm.score_spec2mol_np(A / 'spec2mol_np_dataset', active, single, spans, merged,
                                                mspans, fps, top, len(bits), fpnet6, 'cuda', keep_model=True)
    print('Spec2Mol', s_info, flush=True)
    cc, cf, cctx, c_info = mm.score_class3_dual_contrast(BUNDLES[167], active, df, single, spans, top,
                                                        fpnet6, 'cuda', keep_model=True)
    print('Class3', c_info, flush=True)
    assert s_info['scored'] == c_info['scored'] == len(active)
    models = {v: infer.SwarmMetaRankerV2(path) for v, path in BUNDLES.items()}
    # The exported NPZ is lazy. Avoid repeated file decompression in this full-cohort run.
    for model in models.values():
        with model.arr as arrays:
            model.arr = {k: arrays[k] for k in arrays.files if k.startswith(('d2_', 'all_')) or
                         k.endswith(('_med', '_mean', '_scale'))}
    prediction = {f'v{v}': {} for v in BUNDLES}
    for i, mid in enumerate(active):
        r = rows[mid]
        raw_key = r['raw_truth_key14']
        fold = split[r['truth_official_key14']]
        channels = tail['recorded'][tail['mapping'][mid]]['channels']
        eight = np.array([channels[n] for n in infer.EIGHT_NAMES], dtype=np.float32).T[idx[mid]]
        j = four if mid in four['mapping'] else extra
        uid = j['mapping'][mid]
        assert j['slates'][uid] == r['ordered_smiles'][:25]
        jn4 = np.asarray(j['scores'][uid], dtype=np.float32)[idx[mid]]
        e1 = infer.compute_d2_e1_from_logits(*individual[raw_key], *fps[mid])
        fi = np.array([fiora.get(mid, {}).get(s, np.nan) for s in top[mid]])
        full, x79, edge = infer.build_features_v2(top[mid], eight, jn4, tan[mid].astype('f'), cos[mid].astype('f'),
            d2_e1=e1, s2m_fp=sf[mid], s2m_ct=sc[mid], c3_cos=cc[mid], c3_fp=cf[mid], fiora_raw=fi,
            include_s2m_c3=True, include_fiora=True)
        for v, model in models.items():
            scores = model.predict_fold(full[:, :model.n_feat], x79, edge, fold)
            assert np.isfinite(scores).all()
            scores[0] += np.inf if mid in locked else model.default_r1_margin
            prediction[f'v{v}'][mid] = [top[mid][k] for k in np.argsort(-scores, kind='stable')]
        if (i+1) % 300 == 0:
            print('Held-out slates', i+1, flush=True)
    del fps, models
    print('Evaluating external candidates', flush=True)
    evidence = {}
    protected, rescue = mm.conditional_pool_rescue_v167(A, active, df, prediction['v167'], top,
        {m: rows[m]['d_max'] for m in active}, tan, cos, d2, sf, sc, sctx, cc, cf, cctx, bits, chem,
        'cuda', locked_mids=locked, evidence=evidence)
    print('External retrieval', rescue, flush=True)
    assert rescue['ok'] and rescue['eligible_ext_mols'] == len(evidence) > 0
    keymap = {s: k for r in raw for s, k in zip(r['ordered_smiles'], r['ordered_official_keys'], strict=True)}
    records = []
    for mid, r in rows.items():
        truth, orig = r['truth_official_key14'], r['ordered_official_keys']
        rec = dict(mid=mid, truth=truth, tier=r['tier'], stable=not r['raw_identity_changed'],
                   exposed=truth in seen, np_example=truth in examples, eligible=mid in top, locked=mid in locked,
                   fold=split.get(truth), baseline=r['baseline_rank'], original=orig[:25],
                   predictions={}, external=[], signals=[])
        if mid in top:
            for label, lists in prediction.items():
                result = [keymap[s] for s in lists[mid]]
                assert sorted(result) == sorted(orig[:25])
                rec['predictions'][label] = result
            rec['predictions']['iter17'] = [keymap[s] for s in tail['answers'][tail['mapping'][mid]]]
        if mid in evidence:
            base, ext, signals = evidence[mid]
            assert base == prediction['v167'][mid] and np.isfinite(signals).all()
            rec['external'] = [mm._canonical_key14(s) for s in ext]
            rec['signals'] = signals.tolist()
            assert not set(rec['external']).intersection(rec['original'])
            assert len(set(rec['external'])) == len(ext)
            assert protected[mid] == mm._insert_candidates(base, ext, signals)[0]
        records.append(rec)
    paths = [Path(__file__), ROOT / 'scripts/build_v165_kernel.py', ROOT / 'src/inference/kaggle_mm_helpers.py',
             S / 'np_fp36k_cache.npz', S / 'd2_per_spec_logits_np.npz', S / 'class3_query_embeddings.npz',
             S / 'fiora_np_per_spec_scores.json', S / 'np_gate_per_spec_meta.json', BITS,
             A / 'spec2mol_np_dataset/spec2mol_np_best.pt', A / 'ref_datasets/dreamsfp_d2/dreamsfp_d2.pt',
             A / 'coverage/pubchemlite_curated.parquet', A / 'ref_datasets/lotus_np/natural_products.parquet',
             A / 'spec2mol_data/spec_meta.parquet', A / 'spec2mol_data/structs.parquet',
             TAIL / 'full/result.json', *(p for d in BUNDLES.values() for p in d.iterdir() if p.is_file())]
    now = datetime.now(timezone.utc)
    data = dict(utc=now.isoformat(), raw=ROWS_SHA, spectra=SPEC_SHA, four=FOUR_SHA, extension=EXTRA_SHA,
                hashes={str(p.relative_to(ROOT)): sha(p) for p in paths}, device=torch.cuda.get_device_name(),
                d2_max_error=err, class3=c_info, spec2mol=s_info, rescue=rescue,
                fiora_cached_slates=sum(mid in fiora for mid in active), rows=records)
    path = S / f'v165_v167_oof_{now:%Y%m%dT%H%M%SZ}.json'
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False)
    print(path, sha(path), flush=True)
    return path


if __name__ == '__main__':
    score()
