"""Build a fine-tuning set for MIST from the official competition train file.

Domain adaptation: the pretrained MIST checkpoint was trained on CANOPUS
drug-like spectra; this is timsTOF natural-product data. We fine-tune on the
competition's own train.parquet, which is explicitly allowed.

The 60 validation molecules are excluded by inchikey14 so the held-out
discrimination test stays clean.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "temp_probe" / "mist"
OUT = MIST / "train_set"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
PER_MOL = 2

COLS = [
    "normalized_smiles", "inchikey14", "molecular_formula", "instrument_type",
    "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ms").mkdir(exist_ok=True)

    held = set(
        pd.read_csv(MIST / "val" / "val_truth.tsv", sep="\t").inchikey14.astype(str)
    )
    print(f"excluding {len(held)} held-out structures")

    df = pd.read_parquet(ROOT / "dataset" / "train.parquet", columns=COLS)
    df = df[
        (df.instrument_type.astype(str) == "timsTOF")
        & (df.num_peaks >= 5)
        & df.molecular_formula.notna()
        & df.normalized_smiles.notna()
        & df.inchikey14.notna()
    ]
    df = df[~df.inchikey14.astype(str).isin(held)]
    # up to PER_MOL spectra per structure: more views of the same molecule help
    df = df.groupby("inchikey14", sort=False, group_keys=False).head(PER_MOL).head(N)
    print(f"selected {len(df)} spectra / {df.inchikey14.nunique()} structures")

    lines, rows = [], []
    for i, r in enumerate(df.itertuples(index=False)):
        name = f"t{i:06d}"
        mzs = np.asarray(r.ms2_mzs, dtype=float)
        ints = np.asarray(r.ms2_normalized_intensities, dtype=float)
        keep = ints > 0
        mzs, ints = mzs[keep], ints[keep]
        if len(mzs) < 3:
            continue
        lines += [
            "BEGIN IONS", f"FEATURE_ID={name}", f"PEPMASS={float(r.precursor_mz):.6f}",
            "CHARGE=0",
        ]
        lines += [f"{mz:.4f} {it:.4e}" for mz, it in zip(mzs, ints)]
        lines.append("END IONS")
        rows.append(dict(
            spec=name, formula=r.molecular_formula, ionization=r.adduct,
            dataset="casmi_ft", compound=name, parentmass=float(r.precursor_mz),
            instrument=r.instrument_type, smiles=r.normalized_smiles,
        ))

    (OUT / "train.mgf").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "train_labels.tsv", sep="\t", index=False)
    print(f"wrote {OUT/'train.mgf'} ({len(rows)} spectra)")


if __name__ == "__main__":
    main()
