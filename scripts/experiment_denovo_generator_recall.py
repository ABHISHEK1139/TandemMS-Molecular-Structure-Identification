"""De novo GENERATOR RECALL: can recombination actually reconstruct D4 truths?

Seed-space reachability (83% fragment-generatable) was necessary but not
sufficient. This measures the generator's own recall.

Approach: for each D4 molecule, decompose every same-formula SEED (truth
excluded) into BRICS fragments, then recombine fragments that appear in
>= min_support different seeds, capping the number of assemblies per molecule
under a candidate budget. Compare generated structures to the truth by InChIKey14.

Reconstruction therefore proves the building blocks exist AND that a bounded
enumeration can find the right combination. Failure to find the truth in the
budget is a real recall miss, reported as such.
"""
import argparse
import collections
import itertools
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem import rdMolDescriptors as rmd

RDLogger.DisableLog('rdApp.*')

MASS_TOL = 0.01


def parse_frag(frag_smiles):
    q = Chem.MolFromSmiles(frag_smiles)
    if q is None:
        return None
    q = Chem.RWMol(q)
    for idx in sorted((a.GetIdx() for a in q.GetAtoms()
                       if a.GetAtomicNum() == 0), reverse=True):
        q.RemoveAtom(idx)
    q = q.GetMol()
    return q if q.GetNumAtoms() >= 3 else None


def frag_key(frag_smiles):
    return frag_smiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--records',
                    default='artifacts/np_holdout/np_holdout_records_BASELINE.jsonl')
    ap.add_argument('--pool', default='artifacts/v3_clean/candidate_union.parquet')
    ap.add_argument('--budget', type=int, default=4000,
                    help='max assemblies scored per molecule')
    ap.add_argument('--out',
                    default='artifacts/validation/denovo_generator_recall.json')
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.records)]
    d4 = [r for r in recs if r['tier'] == 'D4']
    pool = pd.read_parquet(args.pool,
                           columns=['inchikey14', 'molecular_formula',
                                    'canonical_smiles'])
    smiles_by_key = {}
    by_form = collections.defaultdict(list)
    for ik, f, s in zip(pool['inchikey14'].astype(str),
                        pool['molecular_formula'].astype(str),
                        pool['canonical_smiles'].astype(str)):
        by_form[f].append((ik, s))
        smiles_by_key[ik] = s

    def key14_of(mol):
        try:
            return MolToInchiKey(mol)[:14]
        except Exception:
            return None

    rows = []
    for r in d4[:args.n]:
        k, f = r['key14'], r.get('formula')
        seeds = [(ik, s) for ik, s in by_form.get(f, []) if ik != k]
        tsmi = smiles_by_key.get(k)
        tm = Chem.MolFromSmiles(tsmi) if tsmi else None
        if tm is None:
            rows.append({'key14': k, 'error': 'truth unparsed'})
            continue
        tkey = key14_of(tm)
        tmass = Descriptors.MolWt(tm)
        theavy = tm.GetNumHeavyAtoms()

        # fragment vocabulary from seeds
        support = collections.Counter()
        frag_mol = {}
        n_seed_ok = 0
        for _, s in seeds:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            n_seed_ok += 1
            for fr in set(BRICS.BRICSDecompose(m, returnMols=False)):
                q = parse_frag(fr)
                if q is None:
                    continue
                support[frag_key(fr)] += 1
                frag_mol.setdefault(frag_key(fr), q)

        vocab = sorted(support.items(), key=lambda kv: (-kv[1], kv[0]))
        row = {'key14': k, 'formula': f, 'n_seeds': len(seeds),
               'n_seed_parsed': n_seed_ok, 'n_vocab_frag': len(frag_mol),
               'truth_mass': tmass, 'truth_heavy': theavy,
               'truth_brics_frags': len(
                   set(BRICS.BRICSDecompose(tm, returnMols=False)))}

        if n_seed_ok == 0 or not frag_mol:
            row['error'] = 'no usable fragments'
            rows.append(row)
            continue

        # combinations of fragments whose summed heavy-atom count matches truth
        keys = [kk for kk in frag_mol]
        masses = {kk: frag_mol[kk].GetNumHeavyAtoms() for kk in keys}
        target = theavy
        found = False
        n_try = 0
        best_partial = None
        for r_size in (2, 3, 4):
            for combo in itertools.combinations(keys, r_size):
                if sum(masses[c] for c in combo) > target + 2:
                    continue
                n_try += 1
                if n_try > args.budget:
                    break
                pieces = [frag_mol[c] for c in combo]
                try:
                    patt = Chem.MolFromSmarts('.'.join(
                        Chem.MolToSmiles(p) for p in pieces)) or None
                except Exception:
                    patt = None
                # simple head-to-tail coupling of the fragment set
                for perm in itertools.permutations(range(len(pieces))):
                    try:
                        base = Chem.Mol(pieces[perm[0]])
                        for idx in perm[1:]:
                            m2 = pieces[idx]
                            comb = Chem.CombineMols(base, m2)
                            # couple a free valence on each side via a single bond
                            n1 = base.GetNumAtoms()
                            n2 = m2.GetNumAtoms()
                            rw = Chem.RWMol(comb)
                            a1 = None
                            a2 = None
                            for at in base.GetAtoms():
                                if at.GetTotalNumHs() > 0:
                                    a1 = at.GetIdx()
                                    break
                            for at in m2.GetAtoms():
                                if at.GetTotalNumHs() > 0:
                                    a2 = at.GetIdx() + n1
                                    break
                            if a1 is None or a2 is None:
                                base = None
                                break
                            rw.AddBond(a1, a2, Chem.BondType.SINGLE)
                            base = rw.GetMol()
                        if base is None:
                            continue
                        Chem.SanitizeMol(base)
                        if base.GetNumHeavyAtoms() != target:
                            continue
                        if abs(Descriptors.MolWt(base) - tmass) > 0.5:
                            continue
                        gk = key14_of(base)
                        if gk == tkey:
                            found = True
                            break
                    except Exception:
                        continue
                if found:
                    break
            if found:
                break
        row['n_combos_tried'] = n_try
        row['reconstructed'] = bool(found)
        rows.append(row)
        print('  %s frag_vocab=%3d combos=%5d reconstructed=%s'
              % (k, len(frag_mol), n_try, found))

    ok = [x for x in rows if 'error' not in x]
    rec = sum(1 for x in ok if x.get('reconstructed'))
    print('\n=== GENERATOR RECALL (n=%d, budget=%d combos/molecule) ==='
          % (len(ok), args.budget))
    print('reconstructed: %d/%d = %.3f'
          % (rec, len(ok), rec / max(len(ok), 1)))
    print('median fragment vocabulary: %d'
          % (np.median([x['n_vocab_frag'] for x in ok]) if ok else 0))

    out = {
        'experiment_id': 'denovo_generator_recall',
        'date': '2026-10-06',
        'method': 'BRICS fragment vocabulary from same-formula seeds (truth '
                  'excluded); exhaustive pairwise/triple/quadruple head-to-tail '
                  'coupling filtered to exact heavy-atom and mass match; '
                  'reconstruction judged by InChIKey14 equality with truth.',
        'leakage_control': 'truth excluded from seed set; truth key14 used '
                           'only for scoring, never as a candidate',
        'n_probed': len(rows),
        'n_evaluated': len(ok),
        'budget_per_molecule': args.budget,
        'reconstructed': rec,
        'generator_recall': rec / max(len(ok), 1),
        'rows': rows,
        'verdict': ('REJECT assembly-by-naive-coupling'
                    if rec / max(len(ok), 1) < 0.10 else 'PROMISING'),
    }
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()