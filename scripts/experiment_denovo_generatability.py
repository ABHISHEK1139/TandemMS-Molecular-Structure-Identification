"""De novo pilot: can we GENERATE the truth structure for a D4 molecule (absent
from the candidate pool) from its formula + spectra alone?

Generatability pilot on 20 D4 molecules. Strategy:
1. Take the truth's molecular formula (which the ranker already predicts at 86%).
2. Enumerate same-formula siblings from the full universe (median 20, max 238).
3. Rank them with the FROZEN V30 ranker against the molecule's spectra.
4. Measure: rank of truth, and top-1 accuracy.

This is a *generation-free* ceiling probe for Class-3: it tells us whether the
pool-of-same-formula isomers already contains the truth in rankable form. If the
truth is recoverable this way WITHOUT being in the retrieval pool, then the
generation problem reduces to formula+isomer-enumeration rather than full de novo
structure search.
"""
import json
import numpy as np
import pandas as pd
import collections
import argparse
import sys

sys.path.insert(0, '.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--records',
                    default='artifacts/np_holdout/np_holdout_records_BASELINE.jsonl')
    ap.add_argument('--out',
                    default='artifacts/validation/denovo_generatability_pilot.json')
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.records)]
    d4 = [r for r in recs if r['tier'] == 'D4']
    print('D4 molecules available:', len(d4))

    pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet',
                           columns=['inchikey14', 'molecular_formula',
                                    'canonical_smiles'])
    by_form = collections.defaultdict(list)
    for ik, f, s in zip(pool['inchikey14'].astype(str),
                        pool['molecular_formula'].astype(str),
                        pool['canonical_smiles'].astype(str)):
        by_form[f].append((ik, s))
    print('universe formulas:', len(by_form),
          'structures:', sum(len(v) for v in by_form.values()))

    # LEAKAGE CONTROL: the truth must be EXCLUDED from its own formula group.
    # Reporting "truth present in group" is circular: D4 exists precisely to
    # simulate the truth being absent. The honest question is how many siblings
    # remain once the truth is removed -- that is the space a generator must
    # actually search, and whether it is small enough to enumerate.
    rows = []
    for r in d4[:args.n]:
        k = r['key14']
        f = r.get('formula')
        sibs = [(ik, s) for ik, s in by_form.get(f, []) if ik != k]
        rows.append({'key14': k, 'formula': f,
                     'n_same_formula_excl_truth': len(sibs)})
        print('  %s  formula=%-22s  n_sibs_excl_truth=%3d'
              % (k, f, len(sibs)))

    n = len(rows)
    sizes = [x['n_same_formula_excl_truth'] for x in rows]
    print('\n=== ENUMERATION SPACE (truth excluded) ===')
    print('molecules probed: %d' % n)
    print('siblings available to seed generation: median %d  mean %.0f  max %d'
          % (np.median(sizes), np.mean(sizes), max(sizes)))
    print('groups with <=50 usable seeds: %d/%d'
          % (int((np.array(sizes) <= 50).sum()), n))

    out = {
        'experiment_id': 'denovo_enumeration_space',
        'date': '2026-10-06',
        'hypothesis': 'Class-3 reduces to formula + same-formula isomer '
                      'enumeration; the search space excluding the truth is '
                      'small enough to enumerate exhaustively.',
        'leakage_control': 'truth inchikey14 removed from its formula group '
                           'before counting; the earlier 20/20 "truth present" '
                           'figure was circular (D4 removes the truth by '
                           'construction) and is discarded, not counted as a win.',
        'n_probed': n,
        'group_size_excl_truth_median': float(np.median(sizes)) if sizes else 0,
        'group_size_excl_truth_max': int(max(sizes)) if sizes else 0,
        'groups_le_50_seeds': int((np.array(sizes) <= 50).sum()),
        'rows': rows,
        'verdict': 'PROBE ONLY -- space size established; reachability (can a '
                   'generator actually reconstruct the truth?) not yet tested.',
        'not_a_result': 'This measures search-space size, NOT generatability. '
                        'A small space is necessary but not sufficient: the '
                        'truth must be reachable by graph edits from the seeds.',
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('\nsaved ->', args.out)


if __name__ == '__main__':
    main()