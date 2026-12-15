"""Build a multi-formula working set: one MIST inference per (spectrum, formula).

The kernel has no molecular_formula for test spectra, and blind enumeration from
mass is unreliable (truth formula is the closest-mass candidate only 4.3% of the
time). But the candidate pool supplies the formula prior for free: every structure
in the 8.5 ppm window carries a formula, and the truth's formula is guaranteed to
be among them whenever the truth is in the pool (measured: 100% on the weak cohort,
mean 5.6 distinct formulas per window).

So the shippable design is to run MIST conditioned on each window formula and let
the best-scoring candidate win. This script materialises that working set:
each (spec, formula) pair becomes its own pseudo-spectrum <spec>__<formula>.

Writes temp_probe/mist/multif/{multi.mgf, multi_labels.tsv, ms/}
Usage: python scripts/mist_build_multiformula.py [COHORT]
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "temp_probe" / "mist"
PROTON = 1.007276
PPM = 8.5


def read_ms(path: Path):
    """Return (header_lines, peak_lines) of a .ms file."""
    lines = path.read_text().splitlines()
    i = lines.index(">spec") if ">spec" in lines else len(lines)
    return lines[:i], lines[i + 1:]


SUPPORTED = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}


def supported(formula: str) -> bool:
    """MIST's subformula engine only handles CHNOPS + halogens."""
    import re
    els = {e for e, _ in re.findall(r"([A-Z][a-z]?)(\d*)", formula) if e}
    return bool(els) and els <= SUPPORTED


def main() -> None:
    cohort = sys.argv[1] if len(sys.argv) > 1 else "weak"
    cdir = MIST / cohort
    out = MIST / "multif"
    (out / "ms").mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(cdir / f"{cohort}_labels.tsv", sep="\t").astype(str)
    truth = pd.read_csv(cdir / f"{cohort}_truth.tsv", sep="\t").astype(str)
    tf = dict(truth[["spec", "molecular_formula"]].values)

    z = np.load(ROOT / "artifacts" / "cache" / "pool.npz", allow_pickle=True)
    keys, mass, smi = z["keys"], z["mass"], z["smiles"]
    order = np.argsort(mass)
    ms = mass[order]

    cache: dict[str, str] = {}
    pairs = []          # (pair_name, spec, formula)
    windows = {}        # spec -> {formula: [pool keys]}

    for r in labels.itertuples(index=False):
        neut = float(r.parentmass) - PROTON
        tol = neut * PPM / 1e6
        lo = np.searchsorted(ms, neut - tol, "left")
        hi = np.searchsorted(ms, neut + tol, "right")
        by_form: dict[str, list] = {}
        seen = set()
        for j in order[lo:hi]:
            k = str(keys[j])
            if k in seen:
                continue
            seen.add(k)
            s = str(smi[j])
            f = cache.get(s)
            if f is None:
                m = Chem.MolFromSmiles(s)
                f = rdMolDescriptors.CalcMolFormula(m) if m is not None else "?"
                cache[s] = f
            if f == "?":
                continue
            if not supported(f):
                continue
            by_form.setdefault(f, []).append(k)

        windows[r.spec] = by_form
        for f in by_form:
            pname = f"{r.spec}__{f}"
            pairs.append((pname, r.spec, f))

    print(f"queries: {len(labels)}   (spec,formula) pairs: {len(pairs)}")

    # --- materialise .ms per pair by renaming the parent spectrum ---
    mgf_lines, lab_rows = [], []
    src_ms = cdir / "ms"
    for pname, spec, f in pairs:
        src = src_ms / f"{spec}.ms"
        if not src.exists():
            continue
        header, peaks = read_ms(src)
        new_header = []
        for line in header:
            if line.startswith(">formula"):
                line = f">formula {f}"
            elif line.startswith("#formula"):
                line = f"#formula {f}"
            new_header.append(line)
        (out / "ms" / f"{pname}.ms").write_text(
            "\n".join(new_header + [">spec"] + peaks) + "\n"
        )
        pm = dict(zip(labels.spec, labels.parentmass))[spec]
        mgf_lines += ["BEGIN IONS", f"FEATURE_ID={pname}", f"PEPMASS={float(pm):.6f}",
                      "CHARGE=0"]
        mgf_lines += peaks
        mgf_lines += ["END IONS"]
        lab_rows.append(dict(spec=pname, formula=f, ionization="[M+H]+",
                             dataset=cohort, compound=pname,
                             parentmass=pm,
                             instrument="timsTOF"))

    (out / "multi.mgf").write_text("\n".join(mgf_lines) + "\n", encoding="utf-8")
    pd.DataFrame(lab_rows).to_csv(out / "multi_labels.tsv", sep="\t", index=False)

    # windows for the scorer
    import json
    json.dump({k: v for k, v in windows.items()}, open(out / "windows.json", "w"))
    print(f"wrote {out/'multi.mgf'} ({len(lab_rows)} pairs) and {out/'multi_labels.tsv'}")


if __name__ == "__main__":
    main()
