import pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_parquet('dataset/test.parquet')
print(f"Total rows in dataset/test.parquet: {len(df)}")
print(f"Unique molecules: {df['molecule_id'].nunique()}")
print("Adduct counts:")
print(df['adduct'].value_counts())
