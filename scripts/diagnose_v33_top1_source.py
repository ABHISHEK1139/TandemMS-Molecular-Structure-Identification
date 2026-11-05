"""Where did V33's 12 new top-1 picks come from: tail structures or base reordering?"""
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

te = rdMolStandardize.TautomerEnumerator()
def key14(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m else None
    except Exception:
        return None

v30 = pd.read_csv('artifacts/kernel_out_v30/submission.csv')
v33 = pd.read_csv('artifacts/kernel_out_v33/submission.csv')
pool = pd.read_parquet('artifacts/v3_clean/candidate_union.parquet', columns=['inchikey14'])
tail = pd.read_parquet('artifacts/coverage/pubchemlite_curated.parquet', columns=['inchikey14'])
base_keys = set(pool['inchikey14'].astype(str))
tail_keys = set(tail['inchikey14'].astype(str)) - base_keys

print(f"base pool keys: {len(base_keys)}, tail-only keys: {len(tail_keys)}")
n_tail_top1 = 0
n_base_top1 = 0
changed = []
for _, r30 in v30.iterrows():
    mid = r30['molecule_id']
    r33 = v33[v33['molecule_id'] == mid].iloc[0]
    t30 = str(r30['smiles']).split(';')[0]
    t33 = str(r33['smiles']).split(';')[0]
    k30, k33 = key14(t30), key14(t33)
    if k30 != k33:
        src = 'TAIL' if k33 in tail_keys else ('BASE' if k33 in base_keys else 'UNKNOWN')
        changed.append((mid, k30, k33, src))
        if src == 'TAIL':
            n_tail_top1 += 1
        else:
            n_base_top1 += 1
print(f"\nchanged top-1: {len(changed)}; new top-1 from TAIL: {n_tail_top1}, from BASE/other: {n_base_top1}")
for mid, k30, k33, src in changed:
    print(f"  {mid}: {k30} -> {k33} [{src}]")
# how many v33 rank-1 picks overall are tail structures?
v33_top1_tail = 0
for _, r in v33.iterrows():
    k = key14(str(r['smiles']).split(';')[0])
    if k in tail_keys:
        v33_top1_tail += 1
print(f"\nv33 rank-1 picks from tail overall: {v33_top1_tail}/400")
