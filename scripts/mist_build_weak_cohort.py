"""Build the WEAK-GROUP cohort: queries whose truth has no reference-library entry.

The 60-query val cohort is useless for testing complementarity: the library alone
scores MRR@25 0.888 there because the truths are covered by library spectra. The
competition's actual bottleneck is the opposite population -- molecules with no
usable library match, where every library mechanism scores ~0.

This cohort is defined by absence, not by score: timsTOF / [M+H]+ / >=8 peaks
structures whose inchikey14 appears nowhere in clean_v4_reference_library. The
library therefore cannot rank them at all, so any Recall@25 here is attributable
to the spectrum->fingerprint model alone.

Excluded to keep it clean: the 60 val structures and every fine-tuning structure.

Writes temp_probe/mist/weak/{weak.mgf, weak_labels.tsv, weak_truth.tsv}
Usage: python scripts/mist_build_weak_cohort.py [N]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "temp_probe" / "mist" / "weak"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 0  # 0 = all

COLS = [
    "normalized_smiles", "inchikey14", "molecular_formula", "instrument_type",
    "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    lib = pq.read_table(
        ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet",
        columns=["inchikey14"],
    ).to_pandas()
    lib_keys = set(lib.inchikey14.astype(str))

    ft = pd.read_csv(
        ROOT / "temp_probe/mist/train_set/train_labels_pos.tsv", sep="\t"
    ).astype(str)
    ft_keys = {
        Chem.MolToInchiKey(m)[:14]
        for m in (Chem.MolFromSmiles(s) for s in ft.smiles.unique())
        if m is not None
    }
    val = pd.read_csv(ROOT / "temp_probe/mist/val/val_truth.tsv", sep="\t").astype(str)
    val_keys = set(val.inchikey14)

    df = pd.read_parquet(ROOT / "dataset" / "train.parquet", columns=COLS)
    df = df[
        (df.adduct.astype(str) == "[M+H]+")
        & (df.instrument_type.astype(str) == "timsTOF")
        & (df.num_peaks >= 8)
        & df.inchikey14.notna()
        & df.normalized_smiles.notna()
        & df.molecular_formula.notna()
    ]
    print(f"timsTOF [M+H]+ spectra: {len(df)}")

    df = df[
        ~df.inchikey14.astype(str).isin(lib_keys)
        & ~df.inchikey14.astype(str).isin(ft_keys)
        & ~df.inchikey14.astype(str).isin(val_keys)
    ]
    # richest spectrum per structure: more peaks, better fingerprint signal
    df = (
        df.sort_values("num_peaks", ascending=False, kind="mergesort")
        .drop_duplicates("inchikey14", keep="first")
        .reset_index(drop=True)
    )
    if N:
        df = df.head(N)
    print(f"weak-group structures selected: {len(df)}")

    lines, rows = [], []
    for i, r in enumerate(df.itertuples(index=False)):
        name = f"w{i:04d}"
        mzs = np.asarray(r.ms2_mzs, dtype=float)
        ints = np.asarray(r.ms2_normalized_intensities, dtype=float)
        keep = ints > 0
        mzs, ints = mzs[keep], ints[keep]
        lines += [
            "BEGIN IONS",
            f"FEATURE_ID={name}",
            f"PEPMASS={float(r.precursor_mz):.6f}",
            "CHARGE=0",
        ]
        lines += [f"{mz:.4f} {it:.4e}" for mz, it in zip(mzs, ints)]
        lines.append("END IONS")
        rows.append(
            dict(
                spec=name, formula=r.molecular_formula, ionization=r.adduct,
                dataset="casmi_weak", compound=name,
                parentmass=float(r.precursor_mz), instrument=r.instrument_type,
            )
        )

    (OUT / "weak.mgf").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "weak_labels.tsv", sep="\t", index=False)
    df.assign(spec=[f"w{i:04d}" for i in range(len(df))])[
        ["spec", "normalized_smiles", "inchikey14", "molecular_formula"]
    ].to_csv(OUT / "weak_truth.tsv", sep="\t", index=False)

    print(f"wrote {OUT/'weak.mgf'}, {OUT/'weak_labels.tsv'}, {OUT/'weak_truth.tsv'}")


if __name__ == "__main__":
    main()
