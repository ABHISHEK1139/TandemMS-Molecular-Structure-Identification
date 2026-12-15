"""Measure candidate discovery on the original COCONUT release and measured MS/MS.

The cached COCONUT pool has already been deduplicated against TRAIN and cannot
answer whether a query could be identified independently from the catalogue.
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'artifacts'
sys.path[:0] = [str(ROOT), str(A / 'ref_datasets/v4b/code')]
from casmi.chem import neutral_mass


def catalogue(path, targets):
    # The SDF is several GB. Scan its property blocks and keep only observed
    # mass windows. Use a small rounding allowance before exact RDKit filtering.
    digest = hashlib.sha256()
    records = 0
    smiles = set()
    with path.open('rb') as f:
        tail = b''
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
            chunks = (tail + block).split(b'$$$$\n')
            tail = chunks.pop()
            masses, structures = [], []
            for chunk in chunks:
                records += 1
                mass = chunk.partition(b'>  <exact_molecular_weight>')[2].partition(b'\n')[2].partition(b'\n')[0]
                smi = chunk.partition(b'>  <canonical_smiles>')[2].partition(b'\n')[2].partition(b'\n')[0]
                if mass and smi and smi != b'nan':
                    masses.append(float(mass))
                    structures.append(smi)
            m = np.asarray(masses)
            near = targets.searchsorted(m * (1 + 9e-6)) > targets.searchsorted(m * (1 - 9e-6))
            smiles.update(structures[i].decode() for i in np.flatnonzero(near))
        assert not tail.strip() and records > 400_000
    print('SDF records, unique candidate SMILES', records, len(smiles), flush=True)
    return sorted(smiles), records, digest.hexdigest()


def identify(batch):
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    result = {}
    for s, hint in batch:
        mol = Chem.MolFromSmiles(s)
        if mol is None or '.' in s:
            continue
        key = hint or Chem.MolToInchiKey(te.Canonicalize(mol))[:14]
        if len(key) == 14:
            result[s] = (CalcExactMolWt(mol), key)
    return result


def candidate_identities(sources, hints):
    # Expensive molecules can take seconds to enumerate. Persist completed
    # batches independently, with immutable bindings to inputs and scorer.
    smiles = sorted(set().union(*sources.values()), key=lambda s: (-len(s), s))
    jobs = [(s, hints.get(s)) for s in smiles]
    name = hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:16]
    folder = A / 'scratch' / f'catalogue_rdkit2026033_{name}'
    folder.mkdir(exist_ok=True)
    identities = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        pending = {}
        for offset in range(0, len(jobs), 32):
            path = folder / f'{offset}.json'
            if path.exists():
                identities.update(json.loads(path.read_bytes()))
            else:
                pending[pool.submit(identify, jobs[offset:offset+32])] = path
        print('Catalogue candidates, cached, pending batches', len(jobs), len(identities), len(pending), flush=True)
        for i, fut in enumerate(as_completed(pending), 1):
            path = pending[fut]
            result = fut.result()
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(result))
            temp.replace(path)
            identities.update(result)
            if i % 200 == 0:
                print('Batches completed', i, '/', len(pending), flush=True)
    return identities


def massbank():
    # Screen by raw connectivity and exclude the competition subset.
    import pandas as pd
    train = set(pd.read_parquet(ROOT / 'dataset/train.parquet', columns=['inchikey14']).inchikey14)
    known = set(pd.read_parquet(A / 'spec2mol_data/structs.parquet', columns=['scorer_key']).scorer_key)
    df = pd.read_parquet(A / 'ref_datasets/massbank/spectra.parquet', columns=[
        'smiles', 'inchikey', 'adduct', 'precursor_mz', 'is_casmi_subset', 'ms_type', 'num_peaks'])
    df = df[(df.ms_type == 'MS2') & ~df.is_casmi_subset & df.adduct.isin(['[M+H]+', '[M-H]-']) &
            df.smiles.notna() & df.inchikey.notna() & df.precursor_mz.notna() & (df.num_peaks >= 5)]
    raw = set(df.inchikey.str[:14]) - train - known
    union = set(pd.read_parquet(A / 'v3_clean/candidate_union.parquet', columns=['inchikey14']).inchikey14)
    pcl = set(pd.read_parquet(A / 'coverage/pubchemlite_curated.parquet', columns=['inchikey14']).inchikey14)
    return dict(raw_disjoint=len(raw), missing_union=len(raw - union), added_pcl=len((raw - union) & pcl),
                scope='Connectivity screen only. Insufficient independent MS2 positives for assessing promotion.')


def main():
    import pandas as pd
    from scripts.score_iter17_np import inputs
    RDLogger.DisableLog('rdApp.*')
    rows, spectra = inputs()
    table = {r['raw_truth_key14']: r['truth_official_key14'] for r in rows if r['tier'] == 'D2'}
    # Freeze retrieval before using any known answer. Match the first valid
    # measured precursor/adduct and 8.5 ppm window used by the insertion arm.
    qmass = {}
    for raw, specs in spectra.items():
        masses = neutral_mass([s['precursor_mz'] for s in specs], [s['adduct'] for s in specs])
        qmass[raw] = float(masses[np.isfinite(masses) & (masses > 0)][0])
    target = np.sort(list(qmass.values()))
    smiles, n, sha = catalogue(next((ROOT / 'dataset').glob('coconut_sdf_2d-*.sdf')), target)
    pcl = pd.read_parquet(A / 'coverage/pubchemlite_curated.parquet')
    npdb = pd.read_parquet(A / 'ref_datasets/lotus_np/natural_products.parquet')
    npdb = npdb[~npdb.in_casmi_pool & npdb.mono_mass.notna()]
    sources = {'coconut': smiles}
    for name, series, m in [('pcl', pcl.canonical_smiles, pcl.exact_mass), ('np', npdb.smiles, npdb.mono_mass)]:
        sources[name] = sorted(set(series[target.searchsorted(m * (1 + 9e-6)) > target.searchsorted(m * (1 - 9e-6))]))
    hints = {s: k for r in rows for s, k in zip(r['ordered_smiles'], r['ordered_official_keys'])}
    identities = candidate_identities(sources, hints)
    print('Candidate identities', len(identities), flush=True)
    slates = {raw: {} for raw in qmass}
    for name, structures in sources.items():
        candidates = sorted((identities[s][0], identities[s][1], s) for s in structures if s in identities)
        masses = np.asarray([c[0] for c in candidates])
        for raw, m in qmass.items():
            lo, hi = np.searchsorted(masses, [m * (1 - 8.5e-6), m * (1 + 8.5e-6)])
            slates[raw][name] = dict((k, s) for _, k, s in candidates[lo:hi])
    records = []
    for raw, slate in slates.items():
        truth = table[raw]
        records.append(dict(raw=raw, **{k: truth in v for k, v in slate.items()},
                            n_base=len(slate['coconut']), n_union=len(set().union(*slate.values()))))
    summary = dict(n=len(records), **{k: sum(r[k] for r in records) for k in sources},
                   new_truths=sum((r['pcl'] or r['np']) and not r['coconut'] for r in records),
                   missing_union=sum(not any(r[k] for k in sources) for r in records),
                   median_base_size=float(np.median([r['n_base'] for r in records])))
    now = datetime.now(timezone.utc)
    cache = A / 'scratch' / f'catalogue_slates_{sha[:12]}.json'
    data = json.dumps(slates, sort_keys=True).encode()
    if not cache.exists():
        with cache.open('xb') as f:
            f.write(data)
    assert cache.read_bytes() == data
    receipt = dict(utc=now.isoformat(), baseline='COCONUT September 2026, no TRAIN deduplication',
                   change='Add PubChemLite and non-pool natural products at fixed observed mass',
                   leakage_controls='No reference spectra, truth deletion or answer-dependent retrieval. Official RDKit 2026.03.3 identity.',
                   sdf_records=n, sdf_sha256=sha, slates=str(cache.relative_to(ROOT)),
                   slates_sha256=hashlib.sha256(data).hexdigest(), coverage=summary, massbank=massbank(), rows=records,
                   kernel=None, submission=None, kaggle_score=None, decision='KEEP as catalogue coverage diagnostic only',
                   conclusion='Coverage oracle only. No ordering, MRR or leaderboard estimate.')
    out = A / 'validation' / f'casmi_catalogue_{now:%Y%m%dT%H%M%SZ}.json'
    with out.open('x') as f:
        json.dump(receipt, f, indent=2)
    print(out, summary, receipt['massbank'], flush=True)


if __name__ == '__main__':
    main()
