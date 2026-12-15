"""Restrict the MIST fine-tuning set to adducts MIST can actually represent.

MIST's ion vocabulary (`ION_LST` in utils/chem_utils.py) is 7 positive-mode
entries and its `get_ion_idx` does a raw dict lookup -- no fallback. Two classes
of spectrum in the CASMI train file therefore crash training:

  * dimers  ([2M+H]+, [2M+Na]+, [2M-H]-) -- 25,614 spectra
  * negative mode in any form           -- ~6,100 spectra
  * [M+NH4]+                            -- spelled [M+H3N+H]+ in ION_LST

Dimers are dropped rather than relabelled. A dimer's parentmass is 2M+adduct, so
calling it [M+H]+ would hand the model a precursor one whole monomer away from
the formula it is told to explain -- fabricating a mass error, not adapting a
domain. Negatives are dropped because no negative ion exists in the vocabulary
and adding one would change the embedding shape and break the checkpoint.

[M+NH4]+ is a genuine monomer and is kept, with the header rewritten to MIST's
spelling; `ion_remap` already maps it to the same adduct mass.

Writes train_labels_pos.tsv / split_pos.tsv next to the originals. Subformulae
are keyed by spec name and depend on formula + peaks, both unchanged, so the
existing train_set/subforms entries stay valid.

Usage: python scripts/mist_filter_adducts.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIST = ROOT / "temp_probe" / "mist"
TRAIN = MIST / "train_set"

# adduct -> (kept, header spelling)
KEEP = {
    "[M+H]+": "[M+H]+",
    "[M+Na]+": "[M+Na]+",
    "[M+NH4]+": "[M+H3N+H]+",  # MIST spelling; ion_remap gives the same mass
    "[M+K]+": "[M+K]+",
}


def rewrite_ion(ms_path: Path, new_ion: str) -> None:
    """Rewrite the >ion / #ion header lines in place."""
    text = ms_path.read_text()
    lines = text.splitlines()
    changed = False
    for i, line in enumerate(lines[:8]):
        for prefix in (">ion ", "#ion "):
            if line.startswith(prefix):
                if line != prefix + new_ion:
                    lines[i] = prefix + new_ion
                    changed = True
    if changed:
        ms_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    df = pd.read_csv(TRAIN / "train_labels.tsv", sep="\t").astype(str)
    print(f"input spectra: {len(df)}")

    keep = df[df.ionization.isin(KEEP)].copy()
    dropped = df[~df.ionization.isin(KEEP)]
    print(f"kept:    {len(keep)}")
    print(f"dropped: {len(dropped)}")
    print(dropped.ionization.value_counts().to_string())

    # Rewrite headers where the spelling changes (only [M+NH4]+).
    n_rewritten = 0
    for spec, ion in zip(keep.spec, keep.ionization):
        new_ion = KEEP[ion]
        if new_ion == ion:
            continue
        p = TRAIN / "ms" / f"{spec}.ms"
        if p.exists():
            rewrite_ion(p, new_ion)
            n_rewritten += 1
    print(f"headers rewritten: {n_rewritten}")

    keep["ionization"] = keep.ionization.map(KEEP)
    keep.to_csv(TRAIN / "train_labels_pos.tsv", sep="\t", index=False)

    # Structure-grouped split so one molecule's spectra never straddle folds.
    groups = keep.smiles.unique()
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(groups))
    n = len(groups)
    nt, nv = int(0.90 * n), int(0.05 * n)
    fold = {
        g: ("train" if perm[i] < nt else "val" if perm[i] < nt + nv else "test")
        for i, g in enumerate(groups)
    }
    split = keep[["spec", "smiles"]].copy()
    split["split"] = split.smiles.map(fold)
    split = split[["spec", "split"]].rename(columns={"spec": "name"})
    split.to_csv(TRAIN / "split_pos.tsv", sep="\t", index=False)

    print(f"\nstructures: {n}")
    print(split.split.value_counts().to_dict())
    print(f"wrote {TRAIN/'train_labels_pos.tsv'}")
    print(f"wrote {TRAIN/'split_pos.tsv'}")


if __name__ == "__main__":
    main()
