import pandas as pd
import collections

df = pd.read_parquet("dataset/test.parquet")
print(f"Total rows in test.parquet: {len(df)}")
print(f"Unique molecule_ids: {df['molecule_id'].nunique()}")

mols = df.groupby("molecule_id")
adduct_dist = collections.Counter()
mode_dist = collections.Counter()
ce_counts = []
bpi_vals = []

for mid, grp in mols:
    adducts = tuple(sorted(grp["adduct"].unique()))
    adduct_dist[adducts] += 1
    modes = tuple(sorted(grp["ionization_mode"].unique()))
    mode_dist[modes] += 1
    ce_counts.append(len(grp))
    if "base_peak_intensity" in grp.columns:
        bpi_vals.extend(grp["base_peak_intensity"].dropna().tolist())

print("\nMolecule-level adduct combinations:")
for k, v in adduct_dist.most_common(20):
    print(f"  {k}: {v} molecules")

print("\nMolecule-level ionization modes:")
for k, v in mode_dist.items():
    print(f"  {k}: {v} molecules")

print(f"\nSpectra per molecule: min={min(ce_counts)}, max={max(ce_counts)}, median={pd.Series(ce_counts).median()}")
if bpi_vals:
    bpi_s = pd.Series(bpi_vals)
    print(f"Base peak intensity: min={bpi_s.min():.0f}, median={bpi_s.median():.0f}, max={bpi_s.max():.0f}")

# Check specific non-[M+H]+ positive-mode adducts
print("\nIndividual spectrum-level adduct counts:")
print(df["adduct"].value_counts())
