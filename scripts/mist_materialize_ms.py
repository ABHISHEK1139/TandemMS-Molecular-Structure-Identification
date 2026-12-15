"""Materialise per-spectrum .ms files from an MGF, which MIST's training/prediction
dataset loader requires (it globs *.ms from the spec folder).

Usage: python scripts/mist_materialize_ms.py <mgf> <labels.tsv> <out_ms_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "temp_probe" / "mist" / "repo" / "src"))
from mist.utils import parse_utils  # noqa: E402


def main() -> None:
    mgf, labels, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(labels, sep="\t").astype(str)
    f2 = dict(lab[["spec", "formula"]].values)
    i2 = dict(lab[["spec", "ionization"]].values)
    recs = parse_utils.parse_spectra_mgf(mgf)
    n = 0
    for meta, sp in recs:
        name = meta.get("FEATURE_ID") or meta.get("spec")
        ess = {"parentmass": meta.get("PEPMASS", "0"), "ion": i2.get(name, "[M+H]+"),
               "formula": f2.get(name, "")}
        (out / f"{name}.ms").write_text(parse_utils.spec_to_ms_str(sp, ess), encoding="utf-8")
        n += 1
    print(f"wrote {n} .ms files to {out}")


if __name__ == "__main__":
    main()
