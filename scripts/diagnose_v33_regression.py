"""Differential diagnosis: why did V33 (coverage expansion) score 0.254 vs V30 0.314?

Measures per-molecule rank-list displacement between the two submissions and
correlates it with curated-tail density in that molecule's mass window.
"""
import sys
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

te = rdMolStandardize.TautomerEnumerator()

def key14(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToInchiKey(te.Canonicalize(m))[:14]
    except Exception:
        return None

v30 = pd.read_csv('artifacts/kernel_out_v30/submission.csv')
v33 = pd.read_csv('artifacts/kernel_out_v33/submission.csv')
test = pd.read_parquet('dataset/test.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
tail = pd.read_parquet('artifacts/coverage/pubchemlite_curated.parquet', columns=['exact_mass'])

# precursor neutral mass per molecule (first spectrum)
prec = test.groupby('molecule_id').first().reset_index()
ADDUCT_DELTA = {'[M+H]+': 1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
                '[M+NH4]+': 18.033823, '[M-H]-': -1.007276, '[M+Cl]-': 34.968853,
                '[M-H2O+H]+': -17.003074, '[M+H-H2O]+': -17.003074}
def neutral_mass(row):
    return row['precursor_mz'] - ADDUCT_DELTA.get(row['adduct'], 1.007276)
prec['neutral_mass'] = prec.apply(neutral_mass, axis=1)

tail_m = np.sort(tail['exact_mass'].values)
def tail_density(m0, ppm=8.5):
    tol = m0 * ppm / 1e6
    lo = np.searchsorted(tail_m, m0 - tol, side='left')
    hi = np.searchsorted(tail_m, m0 + tol, side='right')
    return hi - lo

rows = []
for _, r30 in v30.iterrows():
    mid = r30['molecule_id']
    r33 = v33[v33['molecule_id'] == mid].iloc[0]
    l30 = [key14(s) for s in str(r30['smiles']).split(';')]
    l33 = [key14(s) for s in str(r33['smiles']).split(';')]
    l30 = [k for k in l30 if k]; l33 = [k for k in l33 if k]
    set30, set33 = set(l30), set(l33)
    inter = len(set30 & set33)
    union = len(set30 | set33)
    jacc = inter / union if union else 0
    # rank displacement of v30 top-1 in v33 list
    top1 = l30[0] if l30 else None
    try:
        new_rank = l33.index(top1) + 1 if top1 in l33 else 99
    except Exception:
        new_rank = 99
    m0 = prec[prec['molecule_id'] == mid]['neutral_mass'].values
    m0 = float(m0[0]) if len(m0) else np.nan
    td = tail_density(m0) if np.isfinite(m0) else -1
    rows.append({'molecule_id': mid, 'jaccard': jaccard if False else jacc,
                 'v30_top1_new_rank': new_rank, 'tail_density': td,
                 'n30': len(l30), 'n33': len(l33), 'mass': m0})

df = pd.DataFrame(rows)
print(f"molecules: {len(df)}")
print(f"identical rank lists: {(df['jaccard'] == 1.0).sum()}")
print(f"v30 top-1 still rank-1 in v33: {(df['v30_top1_new_rank'] == 1).sum()}")
print(f"v30 top-1 pushed out of top-25 in v33: {(df['v30_top1_new_rank'] > 25).sum()}")
print(f"v30 top-1 rank distribution in v33:\n{df['v30_top1_new_rank'].value_counts().head(12)}")
print(f"\nmedian tail density: {df['tail_density'].median():.0f}, mean: {df['tail_density'].mean():.1f}, max: {df['tail_density'].max()}")
# correlate displacement with tail density
sub = df[np.isfinite(df['tail_density'])]
print(f"\nSpearman(jaccard vs tail_density): {sub[['jaccard','tail_density']].corr(method='spearman').iloc[0,1]:.3f}")
print(f"Spearman(v30top1_new_rank vs tail_density): {sub[['v30_top1_new_rank','tail_density']].corr(method='spearman').iloc[0,1]:.3f}")
print("\nBy tail-density quartile, mean jaccard:")
sub['q'] = pd.qcut(sub['tail_density'], 4, labels=['Q1','Q2','Q3','Q4'], duplicates='drop')
print(sub.groupby('q', observed=True)['jaccard'].mean().to_string())
print("\nBy tail-density quartile, P(v30 top1 out of top-25):")
print((sub.assign(out=(sub['v30_top1_new_rank'] > 25).astype(int)).groupby('q', observed=True)['out'].mean()).to_string())
df.to_csv('artifacts/validation/v30_v33_differential.csv', index=False)
print("\nwrote artifacts/validation/v30_v33_differential.csv")
