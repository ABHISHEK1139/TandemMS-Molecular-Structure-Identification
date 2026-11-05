import pyarrow.parquet as pq
import pandas as pd
import numpy as np

tbl = pq.read_table("dataset/test.parquet")
df = tbl.to_pandas()
print(f"Test Parquet Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Unique molecule_id: {df['molecule_id'].nunique()}")
print(f"Precursor mz range: {df['precursor_mz'].min():.2f} - {df['precursor_mz'].max():.2f}")
if 'adduct' in df.columns:
    print(f"Adduct distribution:\n{df['adduct'].value_counts()}")
if 'ionization_mode' in df.columns:
    print(f"Ionization modes:\n{df['ionization_mode'].value_counts()}")
if 'collision_energy' in df.columns:
    print(f"Collision energy stats:\n{df['collision_energy'].describe()}")

# Peak count stats
n_peaks = df['ms2_mzs'].apply(len)
print(f"Peak counts per spectrum:\n{n_peaks.describe()}")

# Spectra per molecule
spec_per_mol = df.groupby('molecule_id').size()
print(f"Spectra per molecule:\n{spec_per_mol.describe()}")
