import pandas as pd
from rdkit import Chem
from pathlib import Path
from tqdm import tqdm

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')
df_meta = pd.read_parquet(ROOT / 'artifacts/fm1/query_meta_split.parquet')
df_gnps = pd.read_parquet(ROOT / 'artifacts/external/gnps_spectra.parquet')

# Build a mapping from spectrum_id to InChIKey14
gnps_smiles_map = dict(zip(df_gnps['spectrum_id'], df_gnps['canonical_smiles']))

missing_mask = (df_meta['true_inchikey14'] == '') | df_meta['true_inchikey14'].isna()
print(f"Fixing {missing_mask.sum()} missing InChIKeys...")

def get_ik14(smiles):
    if not isinstance(smiles, str) or not smiles: return ''
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return ''
        ik = Chem.MolToInchiKey(mol)
        return ik.split('-')[0]
    except:
        return ''

fixed_count = 0
new_iks = []
for idx, row in tqdm(df_meta.iterrows(), total=len(df_meta)):
    ik = row['true_inchikey14']
    if not ik:
        smiles = gnps_smiles_map.get(row['query_id'], '')
        ik14 = get_ik14(smiles)
        if ik14:
            fixed_count += 1
        new_iks.append(ik14)
    else:
        new_iks.append(ik)

df_meta['true_inchikey14'] = new_iks
df_meta.to_parquet(ROOT / 'artifacts/fm1/query_meta_split_fixed.parquet')
print(f"Successfully generated {fixed_count} InChIKey14s using RDKit!")
