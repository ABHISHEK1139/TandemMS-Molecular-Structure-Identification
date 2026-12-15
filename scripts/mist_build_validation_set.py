"""Build a MIST-compatible input (mgf + labels.tsv) from the competition train file.

Purpose: validate MIST's fingerprint prediction on *this* data (timsTOF, natural
products) before investing in the reranker. train.parquet carries molecular_formula,
normalized_smiles and inchikey14, so ground truth is exact.

Run:  python scripts/mist_build_validation_set.py [N]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "temp_probe" / "mist" / "val"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60

COLS = [
    "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode",
    "instrument_type", "adduct", "precursor_mz", "ms2_mzs",
    "ms2_normalized_intensities", "num_peaks",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "dataset" / "train.parquet", columns=COLS)

    # timsTOF + protonated + enough peaks: closest to the competition's acquisition.
    m = (
        (df.instrument_type.astype(str) == "timsTOF")
        & (df.adduct.astype(str) == "[M+H]+")
        & (df.num_peaks >= 8)
        & df.molecular_formula.notna()
        & df.normalized_smiles.notna()
    )
    df = df[m]
    # one spectrum per distinct structure so the sample is not dominated by replicates
    df = df.drop_duplicates(subset=["inchikey14"]).head(N)
    print(f"selected {len(df)} spectra, {df.inchikey14.nunique()} distinct structures")

    lines, rows = [], []
    for i, r in enumerate(df.itertuples(index=False)):
        name = f"v{i:04d}"
        mzs = np.asarray(r.ms2_mzs, dtype=float)
        ints = np.asarray(r.ms2_normalized_intensities, dtype=float)
        keep = ints > 0
        mzs, ints = mzs[keep], ints[keep]
        lines.append("BEGIN IONS")
        lines.append(f"FEATURE_ID={name}")
        lines.append(f"PEPMASS={float(r.precursor_mz):.6f}")
        lines.append("CHARGE=0")
        for mz, it in zip(mzs, ints):
            lines.append(f"{mz:.4f} {it:.4e}")
        lines.append("END IONS")
        rows.append(
            dict(
                spec=name, formula=r.molecular_formula, ionization=r.adduct,
                dataset="casmi_val", compound=name,
                parentmass=float(r.precursor_mz), instrument=r.instrument_type,
            )
        )

    (OUT / "val.mgf").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "val_labels.tsv", sep="\t", index=False)

    # keep ground truth separately for scoring
    df.assign(spec=[f"v{i:04d}" for i in range(len(df))])[
        ["spec", "normalized_smiles", "inchikey14", "molecular_formula"]
    ].to_csv(OUT / "val_truth.tsv", sep="\t", index=False)

    print(f"wrote {OUT/'val.mgf'} and {OUT/'val_labels.tsv'}")
    print(df.molecular_formula.value_counts().head(3).to_dict(), "(top formulas)")


if __name__ == "__main__":
    main()
