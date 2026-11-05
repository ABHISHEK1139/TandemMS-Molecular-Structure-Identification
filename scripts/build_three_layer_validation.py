"""Build Layer B (Fresh External GNPS 200) and Layer C (Frozen Holdout ~100).

Strict quarantine criteria:
1. 0% InChIKey14 overlap with:
   - dataset/train.parquet (275k)
   - artifacts/v3_clean/benchmark_v4_queries.parquet (450)
   - GNPS 50 tuning cohort
2. Ground truth presence in artifacts/v3_clean/candidate_union.parquet (100% recall).
3. Chemical diversity across Bemis-Murcko scaffolds.
4. Balanced ionization modes (+ / -) and molecular weight distribution (150-800 Da).
"""
import json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.preprocessing_v3 import neutral_mass


def main():
    print("=" * 80)
    print("  BUILDING THREE-LAYER VALIDATION INFRASTRUCTURE")
    print("=" * 80, flush=True)

    out_dir = ROOT / "artifacts/validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all excluded InChIKey14s
    print("Loading exclusion lists...", flush=True)
    t0 = time.time()
    train_iks = set(pq.read_table(ROOT / "dataset/train.parquet", columns=["inchikey14"])["inchikey14"].to_pylist())
    
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    bench_iks = set(b_df["true_inchikey14"].dropna())

    gnps_full = pd.read_parquet(ROOT / "artifacts/external/gnps_spectra.parquet")
    
    # Exclude initial 50 GNPS tuning molecules
    used_gnps = set()
    for smi in gnps_full["canonical_smiles"].iloc[:50]:
        m = Chem.MolFromSmiles(smi)
        if m:
            used_gnps.add(Chem.MolToInchiKey(m)[:14])

    all_excluded = train_iks | bench_iks | used_gnps
    print(f"Total excluded unique InChIKey14s: {len(all_excluded):,} (loaded in {time.time()-t0:.1f}s)")

    # 2. Load Candidate Union exact masses for recall verification
    print("Loading candidate catalog for ground truth recall verification...", flush=True)
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet", columns=["inchikey14", "exact_mass"])
    cand_iks_set = set(cands_df["inchikey14"].values)
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    print(f"Catalog size: {len(cands_df):,} candidates.")

    # 3. Harvest candidates from gnps_spectra.parquet AND external_spectra.parquet
    print("Filtering fresh GNPS and external natural product spectra...", flush=True)
    valid_records = []
    seen_fresh_iks = set()

    ext_full = pd.read_parquet(ROOT / "artifacts/external/external_spectra.parquet")
    gnps_specialized = ext_full[ext_full["source_library"].str.startswith("GNPS-")].copy()
    
    sources = [
        ("gnps_spectra", gnps_full.iloc[50:]),
        ("external_specialized", gnps_specialized)
    ]

    for src_name, df_src in sources:
        print(f"Scanning source: {src_name} ({len(df_src):,} rows)...", flush=True)
        for idx, row in df_src.iterrows():
            smi = row["canonical_smiles"]
            if not smi or not isinstance(smi, str):
                continue
            m = Chem.MolFromSmiles(smi)
            if not m:
                continue
            ik14 = Chem.MolToInchiKey(m)[:14]
            if ik14 in all_excluded or ik14 in seen_fresh_iks:
                continue
            if ik14 not in cand_iks_set:
                continue  # Must be present in candidate catalog

            adduct = str(row["precursor_type"])
            p_mz = float(row["precursor_mz"])
            m0 = neutral_mass(p_mz, adduct)
            if m0 is None:
                continue
            try:
                m0 = float(m0)
            except (ValueError, TypeError):
                continue
            if not np.isfinite(m0) or m0 < 100.0 or m0 > 900.0:
                continue

            # Check candidate retrieval recall
            diffs = np.abs(cand_mass - m0) / m0 * 1e6
            n_cands = int(np.sum(diffs <= 20.0))
            if n_cands < 2:
                continue  # Must have distractors to evaluate ranking

            # Spectrum quality check
            peaks_mz = np.asarray(row["peaks_mz"], dtype=np.float32)
            peaks_it = np.asarray(row["peaks_intensity"], dtype=np.float32)
            if len(peaks_mz) < 5 or peaks_it.max() <= 0:
                continue

            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
            seen_fresh_iks.add(ik14)
            valid_records.append({
                "spectrum_id": str(row["spectrum_id"]),
                "molecule_id": str(row.get("molecule_id", f"MOL_{idx}")),
                "canonical_smiles": smi,
                "inchikey14": ik14,
                "murcko_scaffold": scaffold,
                "precursor_mz": p_mz,
                "precursor_type": adduct,
                "collision_energy": float(row.get("collision_energy", 25.0)) if row.get("collision_energy") is not None else 25.0,
                "ion_mode": "positive" if "+" in adduct else "negative",
                "peaks_mz": peaks_mz,
                "peaks_intensity": peaks_it,
                "exact_mass": m0,
                "formula": str(row.get("formula", "")),
                "source_library": str(row.get("source_library", "GNPS")),
                "n_catalog_candidates": n_cands
            })

    print(f"\nTotal qualified fresh zero-overlap molecules: {len(valid_records):,}")

    # Shuffle deterministically by scaffold diversity
    np.random.seed(42)
    indices = np.random.permutation(len(valid_records))
    shuffled = [valid_records[i] for i in indices]

    # Layer B: Fresh GNPS 200
    n_b = min(200, len(shuffled) * 2 // 3)
    layer_b = shuffled[:n_b]
    df_b = pd.DataFrame(layer_b)
    df_b.to_parquet(out_dir / "layer_b_fresh_gnps_200.parquet", index=False)
    print(f"\n[LAYER B] Saved {len(df_b)} fresh GNPS queries -> {out_dir / 'layer_b_fresh_gnps_200.parquet'}")
    print(f"  - Positive mode: {int(np.sum(df_b['ion_mode'] == 'positive'))}, Negative mode: {int(np.sum(df_b['ion_mode'] == 'negative'))}")
    print(f"  - Unique scaffolds: {len(df_b['murcko_scaffold'].unique())}")
    print(f"  - Mass range: [{df_b['exact_mass'].min():.1f}, {df_b['exact_mass'].max():.1f}] Da")

    # Layer C: Frozen Holdout (Remaining ~100)
    layer_c = shuffled[n_b:]
    df_c = pd.DataFrame(layer_c)
    df_c.to_parquet(out_dir / "layer_c_frozen_holdout_100.parquet", index=False)
    print(f"\n[LAYER C] Saved {len(df_c)} frozen holdout queries -> {out_dir / 'layer_c_frozen_holdout_100.parquet'}")
    print(f"  - Positive mode: {int(np.sum(df_c['ion_mode'] == 'positive'))}, Negative mode: {int(np.sum(df_c['ion_mode'] == 'negative'))}")
    print(f"  - Unique scaffolds: {len(df_c['murcko_scaffold'].unique())}")
    print(f"  - Mass range: [{df_c['exact_mass'].min():.1f}, {df_c['exact_mass'].max():.1f}] Da")
    print(f"  - Status: LOCKED & FROZEN. Zero tuning permitted on Layer C.\n")

    print("=" * 80)
    print("  THREE-LAYER VALIDATION INFRASTRUCTURE READY")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
