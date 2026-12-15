"""Evaluate candidate discovery from measured mass windows in the original catalogue."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

for env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'artifacts'
S = A / 'scratch'
V = A / 'validation'
sys.path[:0] = [str(ROOT), str(A / 'ref_datasets/v4b/code')]
from casmi import chem
from scripts.score_iter17_np import ROWS_SHA, SPEC_SHA, checked, digest, inputs
from scripts.score_iter17_tail import BITS, FEATURES

SLATES = S / 'catalogue_slates_35d36fd93824.json'
SLATES_SHA = 'd0cd5d3c6bba7d4ca0afb581bdd3b5715aac75f29bb4726cde2b6a903608bafe'
C3 = A / 'swarm_v167_bundle'
SELECT = C3 / 'fp_bits_6930.npy'
PACKED = S / f'v167_catalogue_split_{SLATES_SHA[:12]}.npz'


def raw(batch):
    # Store the two model-specific bit spaces separately. The packed byte
    # representation is only an on-disk acceleration; consumers unpack with
    # the original bit count before matrix operations.
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    bits10, bits69 = np.load(BITS), np.load(SELECT)
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    m2_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
    rk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)
    mat10, mat69 = [], []
    for s in batch:
        fp = chem.raw_fingerprint(s)
        if fp is None or len(fp) != 16551:
            raise ValueError(s)
        mat10.append(np.packbits(fp[bits10]))
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(s)
        parts = [
            m2_gen.GetFingerprintAsNumPy(mol).astype(np.uint8),
            m3_gen.GetFingerprintAsNumPy(mol).astype(np.uint8),
            rk_gen.GetFingerprintAsNumPy(mol).astype(np.uint8),
            np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8),
        ]
        mat69.append(np.packbits(np.concatenate(parts)[bits69]))
    return np.stack(mat10), np.stack(mat69)


def pack():
    from rdkit import rdBase
    assert rdBase.rdkitVersion == '2026.03.3'
    for p, h in FEATURES.items():
        assert digest(p.read_bytes()) == h
    slates = checked(SLATES, SLATES_SHA)
    smis = sorted({s for v in slates.values() for block in v.values() for s in block.values()})
    assert len(smis) == 27550
    if PACKED.exists():
        raise FileExistsError(PACKED)
    print('Encoding', len(smis), 'distinct structures', flush=True)
    with ProcessPoolExecutor(max_workers=4) as executor:
        blocks = [smis[j:j+96] for j in range(0, len(smis), 96)]
        pairs = list(executor.map(raw, blocks))
        fp10 = np.concatenate([pair[0] for pair in pairs])
        fp69 = np.concatenate([pair[1] for pair in pairs])
    with PACKED.open('xb') as f:
        np.savez_compressed(
            f, smiles=smis, fp10=fp10, fp69=fp69, ledger=SLATES_SHA,
            bits10=digest(BITS.read_bytes()), bits69=digest(SELECT.read_bytes()),
        )
    print(PACKED, fp10.shape, fp69.shape, digest(PACKED.read_bytes()), flush=True)


def catalogue_scores():
    import torch
    from casmi import fpnet6, spectra as spmod
    from scripts.evaluate_v165_v167 import exposure, query_frame, ranker_spectra, sha
    from scripts.score_isomer_spectra import META, META_SHA
    from scripts.replay_v165_energy import OOF, OOF_SHA
    from scripts.report_v165_v167 import paired
    from src.inference import kaggle_mm_helpers as mm

    if not torch.cuda.is_available():
        raise RuntimeError('Use venv_gpu for scoring')
    torch.set_num_threads(1)
    refs = checked(OOF, OOF_SHA)['hashes']
    deps = [C3 / 'class3_dual_contrast_net.pt', SELECT, A / 'spec2mol_np_dataset/spec2mol_np_best.pt',
            S / 'class3_query_embeddings.npz', BITS]
    for p in deps:
        assert sha(p) == refs[str(p.relative_to(ROOT))]
    slates = checked(SLATES, SLATES_SHA)
    with np.load(PACKED, allow_pickle=False) as stored:
        assert str(stored['ledger']) == SLATES_SHA
        assert str(stored['bits10']) == sha(BITS) and str(stored['bits69']) == sha(SELECT)
        smiles = stored['smiles'].tolist()
        fp10_store, fp69_store = stored['fp10'], stored['fp69']
    idx = {s: j for j, s in enumerate(smiles)}
    assert len(idx) == 27550 and fp10_store.shape == (len(idx), 1279) and fp69_store.shape == (len(idx), 867)
    bits10 = np.load(BITS)
    probe = smiles[::311]
    np.testing.assert_array_equal(
        np.unpackbits(fp10_store[::311], count=10226, axis=1),
        np.stack([chem.raw_fingerprint(s)[bits10] for s in probe]),
    )
    sample = np.unpackbits(fp69_store[::311], count=6930, axis=1)
    np.testing.assert_array_equal(sample, mm.compute_fp6930_for_smiles(probe, np.load(SELECT))[0])
    rows, spectra = inputs()
    query = {r['raw_truth_key14']: r for r in rows if r['tier'] == 'D2'}
    mids = sorted(query)
    meta = checked(META, META_SHA)['by_raw_key14']
    frame = query_frame(mids, spectra, meta)
    single, ss, merged, ms, _ = ranker_spectra(mids, frame, chem, fpnet6, spmod.merge_spectra)
    with np.load(S / 'class3_query_embeddings.npz', allow_pickle=False) as queries:
        assert queries['qkeys'].tolist() == mids
        logits = queries['d2_z']
    # Score one fixed candidate to obtain each spectrum embedding using the same
    # preprocessing as the notebook. Catalogue entries are encoded in batches below.
    sentinel = {m: [smiles[0]] for m in mids}
    seed = np.unpackbits(fp10_store[:1], count=10226, axis=1)
    sfps = dict.fromkeys(mids, (seed, np.ones(1, dtype=bool)))
    _, _, sctx, smeta = mm.score_spec2mol_np(A / 'spec2mol_np_dataset', mids, single, ss, merged, ms,
                                             sfps, sentinel, 10226, fpnet6, 'cuda', keep_model=True)
    _, _, cctx, cmeta = mm.score_class3_dual_contrast(C3, mids, frame, single, ss, sentinel, fpnet6,
                                                    'cuda', keep_model=True)
    assert smeta['scored'] == cmeta['scored'] == len(mids) == 612
    print('Real catalogue queries', smeta, cmeta, flush=True)
    def encode(packed, bits, fn):
        result = []
        with torch.inference_mode():
            for st in range(0, len(packed), 512):
                fp = np.unpackbits(packed[st:st+512], axis=1, count=bits)
                result.append(fn(torch.as_tensor(fp, device='cuda', dtype=torch.float32)).cpu().numpy())
        return np.concatenate(result)
    spec_emb = encode(fp10_store, 10226, sctx['model'].encode_molecules)
    c3_emb = encode(fp69_store, 6930, cctx['model'].encode_molecule)
    z = mm._z_vec
    def scores(mid, ix, d2):
        fp10 = np.unpackbits(fp10_store[ix], axis=1, count=10226).astype(float)
        fp69 = np.unpackbits(fp69_store[ix], axis=1, count=6930).astype(float)
        p = 1 / (1 + np.exp(-np.clip(d2, -20., 20.)))
        dot = fp10 @ p
        tan = dot / np.maximum(1e-9, fp10.sum(1) + p @ p - dot)
        cos = (fp10 @ d2) / np.sqrt(np.maximum(1., fp10.sum(1)))
        s_fp, s_ct = fp10 @ sctx['q_fp'][mid], spec_emb[ix].astype(float) @ sctx['q_z'][mid]
        c_fp = (fp69 @ cctx['q_fp'][mid]) / np.sqrt(np.maximum(1., fp69.sum(1)))
        c_cos = c3_emb[ix].astype(float) @ cctx['q_z'][mid]
        return np.array([tan, cos, s_fp, s_ct, c_cos, c_fp])

    def channels(values):
        tan, cos, sf, sc, cc, cf = map(z, values)
        return np.stack([z(.5*tan + .5*cos), z(.5*sf + .5*sc), z(.65*cc + .35*cf)])

    seen, _ = exposure()
    outcomes = []
    for i, mid in enumerate(mids):
        r = query[mid]
        pools = slates[mid]
        base = pools['coconut']
        ext = {k: s for k, s in (pools['np'] | pools['pcl']).items() if k not in base}
        union = base | ext
        keys = list(union)
        n = len(base)
        values = scores(mid, [idx[s] for s in union.values()], logits[i].astype(float))
        # COCONUT has no main ranker. Preorder just its structures by DreamsFP.
        # Insertion is measured relative to that fixed ranking, including its tail.
        lead = np.argsort(-channels(values[:, :n])[0], kind='stable').tolist() if n else []
        k = min(25, n)
        ids = lead[:k] + list(range(n, len(keys)))
        signals = channels(values[:, ids])
        original = [keys[j] for j in lead]
        after = dict(base=original)
        eligible = r['d_max'] < .80 and k >= 3 and bool(ext)
        for label, strict in [('insertion', False), ('strict', True)]:
            order = original
            if eligible:
                top, _, _ = mm._insert_candidates(
                    original[:k], list(ext), signals,
                    max_add=1 if strict else 5,
                    unlock=bool(strict),
                    strict_only=strict,
                )
                order = list(dict.fromkeys(top + original))
            after[label] = order
        # The truth is consulted only after retrieval, scoring, and insertion.
        truth = r['truth_official_key14']
        ranks = {name: order.index(truth)+1 if truth in order else -1 for name, order in after.items()}
        changed = {name: order[:25] != original[:25] for name, order in after.items()}
        outcomes.append(dict(mid=mid, stable=not r['raw_identity_changed'], exposed=truth in seen,
                             eligible=eligible, potential=truth in ext, in_base=truth in base,
                             frozen_d2=r['baseline_rank'], ranks=ranks, changed=changed))
    assert sum(x['in_base'] for x in outcomes) == 548 and sum(x['potential'] for x in outcomes) == 59
    def summary(group):
        res = dict(n=len(group), eligible=sum(x['eligible'] for x in group), added=sum(x['potential'] for x in group))
        for label in ('insertion', 'strict'):
            res[label] = paired([x['ranks']['base'] for x in group], [x['ranks'][label] for x in group],
                                [x['changed'][label] for x in group])
        return res
    cohorts = dict(all=outcomes, stable=[x for x in outcomes if x['stable']],
                   unexposed=[x for x in outcomes if not x['exposed']],
                   stable_unexposed=[x for x in outcomes if x['stable'] and not x['exposed']],
                   potential=[x for x in outcomes if x['potential']],
                   potential_stable_unexposed=[x for x in outcomes if x['potential'] and x['stable'] and not x['exposed']])
    results = {k: summary(g) for k, g in cohorts.items()}
    for name, res in results.items():
        print(name, res['n'], 'eligible', res['eligible'], 'potential', res['added'])
        for rule in ('insertion', 'strict'):
            m = res[rule]
            print(rule, 'delta', round(m['delta'], 6), 'new top25', m['gained_top25'], 'rescues/damage',
                  m['rank1_rescues'], m['rank1_damage'], 'changed', m['changed_lists'])
    now = datetime.now(timezone.utc)
    data = dict(utc=now.isoformat(), baseline='Original COCONUT ordered by DreamsFP D2 combined tan/cos',
                change='Add PubChemLite and non-pool NP candidates using v167 broad or strict-only rule',
                controls=['No truth deletion. Observed mass +/-8.5 ppm. One official identity per candidate.',
                          'D2 library guard, no C2a in this catalogue-only test. No TRAIN structures added.',
                          'All 59 potential additions already occur in the frozen D2 top 25. No estimate of live marginal coverage.',
                          'Public checkpoint overlap unknown. Unexposed slice excludes Spec2Mol training spectra.'],
                provenance=dict(spectra=SPEC_SHA, rows=ROWS_SHA, ledger=SLATES_SHA, oof=OOF_SHA, packed=sha(PACKED),
                                script=sha(Path(__file__)), helpers=sha(Path(mm.__file__))),
                cohorts=results, rows=outcomes, kernel_version=None, submission_ref=None, kaggle_score=None,
                decision='KEEP as catalogue diagnostic only', conclusion='Assess insertion on naturally absent answers separately from the full gate.')
    path = V / f'v167_catalogue_{now:%Y%m%dT%H%M%SZ}.json'
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(path, sha(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', action='store_true')
    if parser.parse_args().score:
        catalogue_scores()
    else:
        pack()
