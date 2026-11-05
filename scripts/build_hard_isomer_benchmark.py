"""Build a hard, leakage-controlled timsTOF isomer benchmark.

Unlike the earlier ordering holdout, this records the exact library masks needed
to evaluate C2 (truth blind), same-formula-isomer blind, and scaffold blind
regimes.  Catalogue membership, mass-window recall, and ordering are stored as
separate fields; selected queries are pool-backed by construction and must never
be used to estimate hidden-test catalogue membership.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.hard_isomer import blind_key_sets, murcko_key, rank_hard_decoys


PROTON = 1.00727646677
SODIUM = 22.989218
ADDUCT = {"[M+H]+": PROTON, "[M+Na]+": SODIUM, "[M-H]-": -PROTON,
          "[M+NH4]+": 18.033823, "[M+CH2O2-H]-": 45.993106}
PPM_OFFSET = 1.4
HALF_WINDOW_PPM = 4.25


def window_indices(sorted_mass: np.ndarray, target: float) -> tuple[int, int]:
    tol = target * HALF_WINDOW_PPM * 1e-6
    return tuple(np.searchsorted(sorted_mass, [target - tol, target + tol]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--min-candidates", type=int, default=40)
    ap.add_argument("--max-candidates", type=int, default=260)
    ap.add_argument("--min-decoys", type=int, default=3)
    ap.add_argument("--decoys-per-query", type=int, default=20)
    ap.add_argument("--max-spectra", type=int, default=4)
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--out", default="artifacts/hard_isomer_holdout")
    args = ap.parse_args()

    pool = pd.read_parquet(
        "artifacts/v3_clean/candidate_union.parquet",
        columns=["inchikey14", "canonical_smiles", "molecular_formula", "exact_mass"],
    )
    pool["inchikey14"] = pool["inchikey14"].astype(str)
    mass_order = np.argsort(pool.exact_mass.to_numpy(np.float64), kind="stable")
    sorted_mass = pool.exact_mass.to_numpy(np.float64)[mass_order]
    key_to_row = dict(zip(pool.inchikey14, range(len(pool))))
    pool_scaffold = {}

    cols = ["instrument_type", "adduct", "ionization_mode", "precursor_mz",
            "precursor_error_ppm", "inchikey14", "normalized_smiles",
            "molecular_formula", "ms2_mzs", "ms2_normalized_intensities",
            "collision_energy_ev"]
    train = pd.read_parquet("dataset/train.parquet", columns=cols)
    train = train[(train.instrument_type == "timsTOF") &
                  train.adduct.astype(str).isin(ADDUCT) &
                  np.isfinite(train.precursor_error_ppm)]
    train["inchikey14"] = train.inchikey14.astype(str)
    train = train[train.inchikey14.isin(key_to_row)].reset_index(drop=True)

    grouped: dict[str, list[int]] = collections.defaultdict(list)
    for idx, key in enumerate(train.inchikey14):
        grouped[key].append(idx)
    keys = np.array(sorted(grouped))
    np.random.default_rng(args.seed).shuffle(keys)

    records, spectra, used_scaffolds = [], [], set()
    for key in keys:
        if len(records) >= args.n:
            break
        row_ids = grouped[key]
        sub = train.iloc[row_ids]
        first = sub.iloc[0]
        truth_row = key_to_row[key]
        truth_smiles = str(pool.canonical_smiles.iloc[truth_row])
        scaffold = murcko_key(truth_smiles)
        if not scaffold or scaffold in used_scaffolds:
            continue
        neutral = float(first.precursor_mz) - ADDUCT[str(first.adduct)]
        target = neutral * (1.0 - PPM_OFFSET * 1e-6)
        lo, hi = window_indices(sorted_mass, target)
        cand_rows = mass_order[lo:hi]
        if not (args.min_candidates <= len(cand_rows) <= args.max_candidates):
            continue
        same_formula = cand_rows[
            pool.molecular_formula.iloc[cand_rows].astype(str).to_numpy() == str(first.molecular_formula)
        ]
        decoys = rank_hard_decoys(
            truth_smiles,
            pool.canonical_smiles.iloc[same_formula].astype(str).tolist(),
            pool.inchikey14.iloc[same_formula].astype(str).tolist(),
            key,
            args.decoys_per_query,
        )
        if len(decoys) < args.min_decoys:
            continue
        formula_keys = pool.inchikey14.iloc[same_formula].astype(str).tolist()
        scaffold_keys = []
        for idx in cand_rows:
            candidate_key = str(pool.inchikey14.iloc[idx])
            candidate_scaffold = pool_scaffold.get(candidate_key)
            if candidate_scaffold is None:
                candidate_scaffold = murcko_key(str(pool.canonical_smiles.iloc[idx]))
                pool_scaffold[candidate_key] = candidate_scaffold
            if candidate_scaffold == scaffold:
                scaffold_keys.append(candidate_key)
        masks = blind_key_sets(key, formula_keys, scaffold_keys)
        molecule_id = f"{key}_{args.seed}"
        for spectrum_number, source_idx in enumerate(row_ids[:args.max_spectra]):
            r = train.iloc[source_idx]
            ce = np.asarray(np.atleast_1d(r.collision_energy_ev), dtype=float)
            ce = ce[np.isfinite(ce)]
            spectra.append({
                "molecule_id": molecule_id,
                "spectrum_id": f"{molecule_id}_s{spectrum_number}",
                "ms2_mzs": list(np.asarray(r.ms2_mzs, dtype=np.float64)),
                "ms2_normalized_intensities": list(np.asarray(r.ms2_normalized_intensities, dtype=np.float64)),
                "base_peak_intensity": 1.0,
                "adduct": str(r.adduct),
                "ionization_mode": str(r.ionization_mode),
                "instrument_type": "timsTOF",
                "precursor_mz": float(r.precursor_mz),
                "collision_energy_ev": float(ce.mean()) if len(ce) else 50.0,
                "collision_energy_orig_units": "eV",
            })
        records.append({
            "tier": "HARD_ISOMER",
            "molecule_id": molecule_id,
            "key14": key,
            "smiles": truth_smiles,
            "formula": str(first.molecular_formula),
            "scaffold": scaffold,
            "n_spectra": min(len(row_ids), args.max_spectra),
            "n_window_candidates": int(len(cand_rows)),
            "n_formula_candidates": int(len(same_formula)),
            "catalog_membership": True,
            "window_recall_given_membership": True,
            "hard_decoys": [{"key14": k, "smiles": s, "tanimoto": sim} for k, s, sim in decoys],
            "blind_keys": masks,
        })
        used_scaffolds.add(scaffold)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(spectra).to_parquet(out / "queries.parquet", index=False)
    with (out / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    summary = {
        "n_molecules": len(records),
        "n_spectra": len(spectra),
        "seed": args.seed,
        "selection": {
            "catalogue_membership": "fixed true by selection; not an estimate of hidden-test membership",
            "mass_window": f"{HALF_WINDOW_PPM} ppm half-width, offset {PPM_OFFSET} ppm",
            "hard_decoys": "same-formula structures sorted by Morgan radius-2 Tanimoto",
            "library_masks": ["exact", "formula", "scaffold"],
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
