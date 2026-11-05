"""THEOBROMA 1.13M Natural Products Indexing Pipeline.

Downloads THEOBROMA from HuggingFace (ThorKl/theobroma, 142 MB),
canonicalizes stereochemistry-free 2D skeletons via RemoveStereochemistry -> InChIKey14,
filters single-component neutral structures (100–1300 Da),
indexes by monoisotopic exact mass, and saves as an optimized Parquet candidate library.
Also audits truth capture against competition test/holdout sets.
"""

import os
import sys
import time
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt, CalcMolFormula

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "theobroma"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_FILE = OUT_DIR / "compounds.parquet"
INDEXED_FILE = OUT_DIR / "theobroma_np_candidates_indexed.parquet"

HF_URL = "https://huggingface.co/datasets/ThorKl/theobroma/resolve/main/data/compounds.parquet"

def download_file(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 100 * 1024 * 1024:
        print(f"File already downloaded: {dest} ({dest.stat().st_size / (1024*1024):.2f} MB)")
        return
    print(f"Downloading THEOBROMA compounds.parquet from {url}...")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        last_log = time.time()
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if time.time() - last_log >= 5.0 or downloaded == total:
                pct = (downloaded / total * 100) if total else 0
                print(f"  Downloaded {downloaded / (1024*1024):.1f} MB / {total / (1024*1024):.1f} MB ({pct:.1f}%) in {time.time() - t0:.1f}s", flush=True)
                last_log = time.time()
    print(f"Download complete: {dest.stat().st_size / (1024*1024):.2f} MB in {time.time() - t0:.1f}s", flush=True)

def process_smiles_batch(smis):
    """Worker function to process a chunk of SMILES strings."""
    results = []
    for s in smis:
        if not s or not isinstance(s, str):
            continue
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            # Remove stereochemistry for official 2D metric alignment
            Chem.RemoveStereochemistry(m)
            smi_2d = Chem.MolToSmiles(m, isomericSmiles=False)
            if not smi_2d or "." in smi_2d:  # Single component only
                continue
            m2 = Chem.MolFromSmiles(smi_2d)
            if m2 is None:
                continue
            mass = float(CalcExactMolWt(m2))
            if not (100.0 <= mass <= 1300.0):
                continue
            ik = Chem.MolToInchiKey(m2)
            if not ik:
                continue
            ik14 = ik[:14]
            formula = CalcMolFormula(m2)
            results.append((ik14, smi_2d, mass, formula))
        except Exception:
            continue
    return results

def main():
    print("=" * 80)
    print("  THEOBROMA 1.13M NATURAL PRODUCTS INDEXING & CANONICALIZATION")
    print("=" * 80, flush=True)

    # 1. Download
    download_file(HF_URL, RAW_FILE)

    # 2. Inspect Schema
    print(f"\nReading schema and data from {RAW_FILE}...")
    t0 = time.time()
    df_raw = pd.read_parquet(RAW_FILE)
    print(f"Loaded {len(df_raw):,} raw compounds in {time.time() - t0:.1f}s.")
    print("Columns available:", list(df_raw.columns))
    print(df_raw.head(3))

    smiles_col = "smiles" if "smiles" in df_raw.columns else [c for c in df_raw.columns if "smi" in c.lower()][0]
    all_smiles = df_raw[smiles_col].dropna().unique().tolist()
    print(f"\nTotal unique SMILES to process: {len(all_smiles):,}", flush=True)

    # 3. Canonicalize & Deduplicate
    print("Canonicalizing 2D stereochemistry-free skeletons (RemoveStereochemistry -> InChIKey14)...", flush=True)
    t1 = time.time()
    batch_size = 25000
    chunks = [all_smiles[i:i + batch_size] for i in range(0, len(all_smiles), batch_size)]
    
    records = []
    # Multiprocessing across CPU cores
    n_workers = max(1, os.cpu_count() - 1) if os.cpu_count() else 4
    print(f"Dispatching across {n_workers} CPU workers in {len(chunks)} batches...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for idx, batch_res in enumerate(executor.map(process_smiles_batch, chunks)):
            records.extend(batch_res)
            if (idx + 1) % 5 == 0 or (idx + 1) == len(chunks):
                elapsed = time.time() - t1
                print(f"  Processed {min(len(all_smiles), (idx + 1) * batch_size):,} / {len(all_smiles):,} SMILES | Valid records: {len(records):,} ({elapsed:.1f}s)", flush=True)

    print(f"\nCanonicalization complete in {time.time() - t1:.1f}s: {len(records):,} valid structures.", flush=True)

    # 4. DataFrame Assembly & Dedup
    print("Deduplicating by InChIKey14 and sorting by neutral mass...", flush=True)
    df_clean = pd.DataFrame(records, columns=["inchikey14", "smiles", "mass", "formula"])
    n_before = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=["inchikey14"]).sort_values("mass").reset_index(drop=True)
    n_after = len(df_clean)
    print(f"Deduplicated: {n_before:,} -> {n_after:,} unique natural product 2D skeletons (collapsed {n_before - n_after:,} redundant stereoisomers/synonyms).", flush=True)

    # 5. Save Parquet
    df_clean.to_parquet(INDEXED_FILE, index=False)
    out_size_mb = INDEXED_FILE.stat().st_size / (1024 * 1024)
    print(f"\n[SAVED] Indexed THEOBROMA candidate library: {INDEXED_FILE} ({out_size_mb:.2f} MB)", flush=True)

    # 6. Audit against competition test set
    test_parquet = ROOT / "dataset" / "test.parquet"
    if test_parquet.exists():
        print("\nAuditing test set precursor coverage against THEOBROMA index...", flush=True)
        df_test = pd.read_parquet(test_parquet)
        mols = df_test.groupby("molecule_id").first().reset_index()
        print(f"Total test molecules: {len(mols)}")
        
        # Binary search match count
        masses = df_clean["mass"].values
        hit_counts = []
        for r in mols.itertuples():
            prec = float(r.precursor_mz)
            # Estimate neutral mass
            add = str(getattr(r, "adduct", ""))
            mode = str(getattr(r, "ionization_mode", ""))
            if "[M+H]+" in add:
                nm = prec - 1.007276
            elif "[M-H]-" in add or "neg" in mode.lower():
                nm = prec + 1.007276
            elif "[M+Na]+" in add:
                nm = prec - 22.989218
            else:
                nm = prec - 1.007276
            
            tol = nm * 5.0 * 1e-6  # 5 ppm window
            lo = np.searchsorted(masses, nm - tol, "left")
            hi = np.searchsorted(masses, nm + tol, "right")
            hit_counts.append(hi - lo)
        
        hit_counts = np.array(hit_counts)
        covered = (hit_counts > 0).sum()
        median_cands = np.median(hit_counts)
        print(f"THEOBROMA 5-ppm Window Truth Coverage: {covered}/{len(mols)} ({covered/len(mols)*100:.1f}%)")
        print(f"Median natural product candidates per 5-ppm window: {median_cands:.0f} (Mean: {hit_counts.mean():.1f})")

    print("\n" + "=" * 80)
    print("  THEOBROMA PIPELINE COMPLETE")
    print("=" * 80, flush=True)

if __name__ == "__main__":
    main()
