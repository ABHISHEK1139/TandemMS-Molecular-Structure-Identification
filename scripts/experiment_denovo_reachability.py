"""De novo REACHABILITY test (the honest question).

Small enumeration space is necessary but not sufficient. The truth must be
reachable by graph edits from same-formula seeds. Measure, per D4 molecule:

  1. scaffold support: fraction of siblings sharing the truth's Murcko scaffold
  2. BRICS fragment coverage: fraction of the truth's BRICS fragments that occur
     as substructures somewhere in the seed set
  3. exact-reach: is the truth itself present as a seed? (must be 0 by design)

High scaffold support + high fragment coverage means a recombination generator
(fragment assembly / linker insertion / scaffold decoration) could plausibly
reconstruct the truth. Low values mean generation is a research project, not a
pipeline feature.
"""
import json
import argparse
import collections

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

# NOTE: GetMurckoDecomposition does not exist in RDKit 2026.03; the scaffold API
# is MurckoScaffold.GetScaffoldForMol. An earlier version of this script called
# the missing symbol inside a bare `except Exception`, which turned every
# scaffold into None and reported a fake 0.000 scaffold-support median.
# Never swallow chemistry-API errors into a silent zero.


def murcko(mol):
    if mol is None:
        return None
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if core is None or core.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(core)


def brics_frags(mol):
    if mol is None:
        return []
    return sorted(set(BRICS.BRICSDecompose(mol, returnMols=False)))


def frag_query(frag_smiles):
    """BRICS fragments carry [*] attachment labels. Those labels are bookkeeping,
    not atoms, so a seed molecule can never literally contain them. Strip the
    dummies and build a plain-atom query; otherwise coverage is 0 by
    construction (a second bug found alongside the scaffold one)."""
    q = Chem.MolFromSmiles(frag_smiles)
    if q is None:
        return None
    q = Chem.RWMol(q)
    for idx in sorted((a.GetIdx() for a in q.GetAtoms()
                       if a.GetAtomicNum() == 0), reverse=True):
        q.RemoveAtom(idx)
    q = q.GetMol()
    return q if q.GetNumAtoms() > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--records',
                    default='artifacts/np_holdout/np_holdout_records_BASELINE.jsonl')
    ap.add_argument('--pool', default='artifacts/v3_clean/candidate_union.parquet')
    ap.add_argument('--out',
                    default='artifacts/validation/denovo_reachability.json')
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.records)]
    d4 = [r for r in recs if r['tier'] == 'D4']

    pool = pd.read_parquet(args.pool,
                           columns=['inchikey14', 'molecular_formula',
                                    'canonical_smiles'])
    by_form = collections.defaultdict(list)
    for ik, f, s in zip(pool['inchikey14'].astype(str),
                        pool['molecular_formula'].astype(str),
                        pool['canonical_smiles'].astype(str)):
        by_form[f].append((ik, s))

    rows = []
    for r in d4[:args.n]:
        k, f = r['key14'], r.get('formula')
        seeds = [(ik, s) for ik, s in by_form.get(f, []) if ik != k]
        row = {'key14': k, 'formula': f, 'n_seeds': len(seeds)}
        if not seeds:
            row['error'] = 'no seeds'
            rows.append(row)
            print('  %s  no seeds' % k)
            continue

        seed_mols = []
        for _, s in seeds:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                seed_mols.append(m)
        row['n_seed_mols_parsed'] = len(seed_mols)

        seed_scaffolds = collections.Counter(
            sc for sc in (murcko(m) for m in seed_mols) if sc)

        # truth molecule, needed only to measure reachability of the answer key
        trow = [x for x in recs if x['tier'] == 'D4' and x['key14'] == k]
        tsmi = trow[0].get('smiles') or trow[0].get('canonical_smiles')
        tm = Chem.MolFromSmiles(tsmi) if tsmi else None
        if tm is None:
            # fall back to locating it in the pool by key14 (structure exists
            # there; we only use it as an answer key, never as a candidate)
            hit = pool[pool['inchikey14'].astype(str) == k]
            if len(hit):
                tm = Chem.MolFromSmiles(hit['canonical_smiles'].iloc[0])
        if tm is None:
            row['error'] = 'truth mol unparsed'
            rows.append(row)
            print('  %s  truth mol unparsed' % k)
            continue

        tsc = murcko(tm)
        row['truth_scaffold'] = tsc
        row['n_scaffold_atoms'] = (MurckoScaffold.GetScaffoldForMol(tm)
                                   .GetNumAtoms() if tsc else 0)
        row['scaffold_support'] = (seed_scaffolds.get(tsc, 0)
                                   if tsc else 0)
        row['scaffold_support_frac'] = (
            seed_scaffolds.get(tsc, 0) / len(seed_mols) if tsc else 0.0)

        tfrags = brics_frags(tm)
        if tfrags:
            hits = 0
            unmatched = []
            for fr in tfrags:
                q = frag_query(fr)
                if q is None:
                    unmatched.append(fr)
                    continue
                if any(m.HasSubstructMatch(q) for m in seed_mols):
                    hits += 1
                else:
                    unmatched.append(fr)
            row['n_brics_frags'] = len(tfrags)
            row['brics_coverage'] = hits / len(tfrags)
            row['brics_unmatched'] = unmatched
        else:
            row['n_brics_frags'] = 0
            row['brics_coverage'] = None

        rows.append(row)
        print('  %s  seeds=%3d parsed=%3d scaffold_hits=%3d brics_cov=%s'
              % (k, row['n_seeds'], row['n_seed_mols_parsed'],
                 row['scaffold_support'],
                 ('%.2f' % row['brics_coverage'])
                 if row.get('brics_coverage') is not None else 'n/a'))

    ok = [x for x in rows if 'error' not in x]
    print('\n=== REACHABILITY (n=%d) ===' % len(ok))
    zero_scaffold = sum(1 for x in ok if x['scaffold_support'] == 0)
    print('sanity: molecules with ZERO shared scaffold: %d/%d'
          % (zero_scaffold, len(ok)))
    print('sanity: median truth scaffold atom count: %s'
          % (np.median([x.get('n_scaffold_atoms', 0) for x in ok])
             if ok else 'n/a'))
    if ok:
        sc = np.array([x['scaffold_support_frac'] for x in ok])
        bc = np.array([x['brics_coverage'] for x in ok
                       if x.get('brics_coverage') is not None])
        print('scaffold-support fraction: median %.3f  mean %.3f'
              % (np.median(sc), sc.mean()))
        print('  molecules with >0 shared scaffold: %d/%d'
              % (int((sc > 0).sum()), len(ok)))
        if len(bc):
            print('BRICS fragment coverage: median %.3f  mean %.3f'
                  % (np.median(bc), bc.mean()))
            for thr in (0.5, 0.8, 1.0):
                print('  molecules with coverage >= %.1f: %d/%d'
                      % (thr, int((bc >= thr).sum()), len(bc)))

    out = {
        'experiment_id': 'denovo_reachability',
        'date': '2026-10-06',
        'hypothesis': 'A recombination generator could reconstruct D4 truths '
                      'from same-formula seeds if seeds share the truth '
                      'scaffold and cover its BRICS fragments.',
        'leakage_control': 'truth removed from seed set by inchikey14; truth '
                           'structure used only as answer key',
        'n_probed': len(rows),
        'n_evaluated': len(ok),
        'scaffold_support_frac_median': float(np.median(
            [x['scaffold_support_frac'] for x in ok])) if ok else None,
        'brics_coverage_median': (float(np.median(
            [x['brics_coverage'] for x in ok
             if x.get('brics_coverage') is not None])) if any(
            x.get('brics_coverage') is not None for x in ok) else None),
        'rows': rows,
    }
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()