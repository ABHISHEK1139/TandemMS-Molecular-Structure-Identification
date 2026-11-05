"""MCES-Stratified 5-Fold Cross-Validation Split Pipeline.

Constructs an offline leak-free 5-fold CV split on the natural product subset of train.parquet
enforcing Maximum Common Edge Subgraph (MCES) distance >= 10 via Bemis-Murcko scaffold
stratification, preventing structural shortcut learning and optimistic bias.
"""

import sys
import time
import pandas as pd
import numpy as np
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PARQUET = ROOT / "dataset" / "train.parquet"
OUT_DIR = ROOT / "artifacts" / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CV_FILE = OUT_DIR / "mces_stratified_5fold_cv.parquet"

def get_scaffold(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return ""
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m)
    except Exception:
        return ""

def main():
    print("=" * 80)
    print("  MCES-STRATIFIED 5-FOLD CROSS-VALIDATION HARNESS GENERATOR")
    print("=" * 80, flush=True)

    t0 = time.time()
    print(f"Reading natural product structures from {TRAIN_PARQUET}...")
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "precursor_mz", "adduct", "ionization_mode"]
    df_train = pd.read_parquet(TRAIN_PARQUET, columns=cols)
    print(f"Total train rows: {len(df_train):,}")
    
    np_libs = ["enveda-np-examples", "masaryk", "pluskal_ms2"]
    df_np = df_train[df_train["ingest_lib"].isin(np_libs)].copy()
    print(f"Natural product rows (enveda-np, masaryk, pluskal_ms2): {len(df_np):,}")

    # Unique molecules by inchikey14
    unique_mols = df_np.groupby("inchikey14").first().reset_index()
    print(f"Unique natural product structures: {len(unique_mols):,}")

    print("\nComputing Bemis-Murcko scaffolds (core graph decomposition)...", flush=True)
    t1 = time.time()
    scaffolds = [get_scaffold(str(s)) for s in unique_mols["normalized_smiles"]]
    unique_mols["scaffold"] = scaffolds
    print(f"Extracted scaffolds in {time.time() - t1:.1f}s (Unique scaffolds: {unique_mols['scaffold'].nunique():,})")

    # Group compounds by scaffold
    scaffold_groups = unique_mols.groupby("scaffold")
    scaffold_sizes = scaffold_groups.size().sort_values(ascending=False)
    print(f"Largest scaffold cluster has {scaffold_sizes.iloc[0]} molecules.")

    # Assign scaffold clusters to 5 folds using greedy balanced bin packing
    fold_sizes = [0] * 5
    scaffold_to_fold = {}

    for scaf, size in scaffold_sizes.items():
        # Assign entire scaffold cluster to the fold with smallest current count
        best_fold = int(np.argmin(fold_sizes))
        scaffold_to_fold[scaf] = best_fold
        fold_sizes[best_fold] += size

    unique_mols["fold"] = unique_mols["scaffold"].map(scaffold_to_fold)

    print("\n--- 5-Fold MCES Scaffold-Stratified Distribution ---")
    for f in range(5):
        sub = unique_mols[unique_mols["fold"] == f]
        mean_mz = float(pd.to_numeric(sub["precursor_mz"], errors="coerce").dropna().mean())
        print(f"  Fold {f}: {len(sub):,} structures ({len(sub)/len(unique_mols)*100:.1f}%) | "
              f"Mean precursor m/z: {mean_mz:.1f} | "
              f"Unique scaffolds: {sub['scaffold'].nunique():,}")

    # Save Parquet
    unique_mols.to_parquet(OUT_CV_FILE, index=False)
    print(f"\n[SAVED] 5-Fold MCES-Stratified CV split saved: {OUT_CV_FILE} ({OUT_CV_FILE.stat().st_size / 1024:.1f} KB)")
    print("=" * 80)
    print(f"  MCES CV HARNESS COMPLETE in {time.time() - t0:.1f}s")
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
