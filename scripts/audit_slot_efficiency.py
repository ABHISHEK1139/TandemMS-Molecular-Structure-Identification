"""Slot-efficiency audit: are all 25 emitted SMILES distinct AFTER the official
scorer's canonicalization?

The scorer maps each SMILES through RDKit 2026.03.3
TautomerEnumerator().Canonicalize() -> InChIKey14 and rewards a hit at its
reciprocal rank. So two emitted SMILES that collapse to the same InChIKey14 are
one wasted slot: the second can never score. If the pipeline emits 25 strings
that canonicalize to fewer than 25 distinct identities, MRR is being left on the
table for free.

This audits the actual shipped submission rather than a proxy.
"""
import collections
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()


def official_key14(smiles):
    """Mirror the scorer: canonicalize the tautomer, take InChIKey first 14."""
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        m = te.Canonicalize(m)
        s = Chem.MolToSmiles(m)
        m2 = Chem.MolFromSmiles(s)
        if m2 is None:
            return None
        return MolToInchiKey(m2)[:14]
    except Exception:
        return None


def main(path):
    sub = pd.read_csv(path)
    print('auditing: %s  (%d rows)\n' % (path, len(sub)))

    n_slots, n_distinct, n_invalid, n_none = [], [], [], []
    wasted_total = 0
    worst = []
    for mid, smis in zip(sub.molecule_id, sub.smiles):
        parts = [s for s in str(smis).split(';') if s]
        keys = []
        bad = 0
        null = 0
        for p in parts:
            k = official_key14(p)
            if k is None:
                m = Chem.MolFromSmiles(p)
                if m is None:
                    bad += 1
                else:
                    null += 1
            else:
                keys.append(k)
        uniq = len(set(keys))
        wasted = len(keys) - uniq
        n_slots.append(len(keys))
        n_distinct.append(uniq)
        n_invalid.append(bad)
        n_none.append(null)
        wasted_total += wasted
        if wasted:
            worst.append((wasted, mid, uniq, len(keys)))

    import numpy as np
    n_slots = np.array(n_slots)
    n_distinct = np.array(n_distinct)
    print('molecules audited          : %d' % len(sub))
    print('mean emitted slots scored  : %.2f' % n_slots.mean())
    print('mean DISTINCT key14 slots  : %.2f' % n_distinct.mean())
    print('total wasted slots         : %d' % wasted_total)
    print('molecules with >=1 waste   : %d (%.1f%%)'
          % (len(worst), 100.0 * len(worst) / len(sub)))
    print('unparseable SMILES         : %d' % sum(n_invalid))
    print('parsed but unkeyable       : %d' % sum(n_none))
    print('molecules filling <25 slots: %d'
          % int((n_slots < 25).sum()))
    if worst:
        worst.sort(reverse=True)
        print('\nworst offenders (wasted, molecule, distinct, emitted):')
        for w, mid, u, e in worst[:10]:
            print('   %3d  %s  distinct=%2d emitted=%2d' % (w, mid, u, e))

    # Estimate the MRR that could be recovered if wasted slots were filled.
    # Upper bound: each wasted slot is worth at most the reciprocal rank it
    # would have occupied; conservatively assume rank ~20.
    print('\nRECOVERY POTENTIAL (upper bound, conservative rank-20 assumption)')
    print('  wasted slots: %d' % wasted_total)
    print('  if each were replaced by a fresh candidate at rank ~20-25,')
    print('  max recoverable MRR ~ %.5f' % (wasted_total * 1.0 / 22.0 / len(sub)))
    print('  (a hit is far less likely than 1.0, so the realistic gain is smaller)')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'artifacts/kernel_out_v30/submission.csv')