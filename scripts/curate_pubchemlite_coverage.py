"""Curate PubChemLite as a candidate-coverage source and audit it before integration.

Motivation
----------
The coverage-calibrated holdout (artifacts/np_holdout) showed the score is
coverage-bound, not ordering-bound: Recall@25 (0.462) already equals pool
coverage (0.472), and Recall@500 does not exceed it. Every molecule is either
already in the top 25 or entirely absent from the candidate universe. So the only
lever with headroom is enlarging that universe.

Source: PubChemLite for Exposomics + CCSbase, 2026-08-28
    https://doi.org/10.5281/zenodo.22143470
    file PubChemLite_CCSbase_20260828.csv, 224,829,130 bytes,
    md5 1dff8bab775b29b4fb5a51239c72a80c

The trade-off being measured
---------------------------
denpugovkin's analysis of this competition measured the trade directly: every
structure added inside a query's mass window is a new competitor for rank 1. An
unfiltered +361k PubChemLite tail scored 0.273 against a 0.258 baseline, a
curated annotation_count>=2 subset of 90,816 structures scored better per decoy,
and a further +567k tail scored 0.252, worse than doing nothing. Coverage is
therefore not free. This script quantifies both sides for our own pool:

    COVERAGE GAIN  how many natural-product structures would an expansion recover
    DECOY COST     extra candidates per query mass window
    NET WINDOW     the pool size actually presented to the ranker

Outputs a curated parquet plus a full audit under artifacts/coverage/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTDIR = ROOT / "artifacts/coverage"

SOURCE_CSV = Path(sys.argv[1] if len(sys.argv) > 1
                  else r"C:\Users\ak612\AppData\Local\Temp\opencode\PubChemLite_CCSbase_20260828.csv")
EXPECTED_MD5 = "1dff8bab775b29b4fb5a51239c72a80c"
SOURCE_DOI = "https://doi.org/10.5281/zenodo.22143470"

# denpugovkin's curation: annotation categories >= 2 keeps 90,816 of the
# unfiltered structures and cuts the median candidates per 10 ppm window from 30
# to 3.
MIN_ANNOTYPE_COUNT = 2
MIN_MASS = 100.0
MAX_MASS = 1300.0
WINDOW_PPM = 8.5
FALLBACK_PPM = 30.0
USE = ["FirstBlock", "SMILES", "InChIKey", "MolecularFormula",
       "MonoisotopicMass", "AnnoTypeCount", "Identifier"]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    digest = md5_of(SOURCE_CSV)
    if digest != EXPECTED_MD5:
        raise SystemExit(f"md5 mismatch: got {digest}, expected {EXPECTED_MD5}")
    print(f"[SOURCE] verified {SOURCE_CSV.name} md5={digest}", flush=True)

    raw = pd.read_csv(SOURCE_CSV, usecols=USE, low_memory=False)
    print(f"[SOURCE] {len(raw):,} rows ({time.time()-t0:.0f}s)", flush=True)

    audit = {"source": {
        "file": SOURCE_CSV.name,
        "doi": SOURCE_DOI,
        "md5": digest,
        "rows": int(len(raw)),
    }}

    df = raw.copy()
    df["mass"] = pd.to_numeric(df["MonoisotopicMass"], errors="coerce")
    df["anno"] = pd.to_numeric(df["AnnoTypeCount"], errors="coerce")

    before = len(df)
    steps = {}

    def stage(name, mask):
        nonlocal df
        kept = int(mask.sum())
        steps[name] = {"in": int(len(df)), "kept": kept, "dropped": int(len(df) - kept)}
        df = df[mask]

    finite = np.isfinite(df["mass"]) & np.isfinite(df["anno"])
    stage("dropped_non_numeric", finite)
    smi = df["SMILES"].astype(str)
    stage("dropped_multicomponent", ~smi.str.contains(".", regex=False))
    stage("dropped_missing_firstblock", df["FirstBlock"].astype(str).str.len() == 14)
    stage("dropped_below_annotype_min", df["anno"] >= MIN_ANNOTYPE_COUNT)
    stage("dropped_mass_out_of_range", (df["mass"] >= MIN_MASS) & (df["mass"] <= MAX_MASS))
    stage("dropped_duplicate_firstblock", ~df.duplicated(subset=["FirstBlock"], keep="first"))

    audit["curation"] = {
        "min_annotype_count": MIN_ANNOTYPE_COUNT,
        "mass_range": [MIN_MASS, MAX_MASS],
        "stages": steps,
        "final_rows": int(len(df)),
        "survived_pct": round(100.0 * len(df) / len(raw), 2),
    }
    print(f"[CURATED] {len(df):,} structures survive "
          f"({100.0*len(df)/len(raw):.1f}% of source)", flush=True)

    # ---------------------------------------------------------------- overlap
    pool = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet",
                           columns=["inchikey14", "exact_mass", "source"])
    pool_keys = set(pool["inchikey14"].astype(str))
    new_keys = set(df["FirstBlock"].astype(str))
    overlap = len(new_keys & pool_keys)
    audit["overlap_with_current_pool"] = {
        "current_pool_structures": int(len(pool_keys)),
        "curated_new_unique_keys": int(len(new_keys)),
        "already_present": int(overlap),
        "genuinely_new": int(len(new_keys - pool_keys)),
        "note": "The curated set was deduplicated against nothing; this quantifies how "
                "much of it is actually new to the candidate universe.",
    }
    print(f"[OVERLAP] {overlap:,} already in pool; {len(new_keys-pool_keys):,} genuinely new", flush=True)

    # ------------------------------------------------- coverage gain (audit)
    # Natural-product structures, measured against the non-TRAIN part of the pool,
    # which is what a Class-2/3 competition molecule would have to rely on.
    np_spec = pd.read_parquet(ROOT / "artifacts/np_holdout/np_holdout_queries.parquet") \
        if (ROOT / "artifacts/np_holdout/np_holdout_queries.parquet").exists() else None
    train_keys = set(pool.loc[pool["source"] == "TRAIN", "inchikey14"].astype(str))
    nontrain_keys = pool_keys - train_keys
    audit["coverage_gain"] = {}
    for name in ("masaryk", "enveda-np-examples"):
        path = ROOT / f"artifacts/coverage/{name}_keys.txt"
        keys = set(path.read_text().split()) if path.exists() else set()
        if not keys:
            continue
        g = {
            "structures": len(keys),
            "in_current_pool_any_source": len(keys & pool_keys),
            "in_non_train_pool_sources": len(keys & nontrain_keys),
            "recovered_by_pubchemlite": len(keys & new_keys),
            "recovered_and_absent_from_non_train_pool": len((keys & new_keys) - nontrain_keys),
        }
        audit["coverage_gain"][name] = g
        print(f"[GAIN] {name}: {g['structures']} structures; PubChemLite recovers "
              f"{g['recovered_by_pubchemlite']}, of which "
              f"{g['recovered_and_absent_from_non_train_pool']} were absent from non-TRAIN pool sources", flush=True)

    # ------------------------------------------------------- decoy cost
    masses = np.sort(df["mass"].to_numpy(dtype=np.float64))
    pool_mass = np.sort(pool["exact_mass"].to_numpy(dtype=np.float64))
    probe = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    from src.core.preprocessing_v3 import neutral_mass
    probe_m = []
    for _, r in probe.iterrows():
        m = neutral_mass(float(r["observed_precursor_mz"]), str(r["observed_adduct"]))
        if np.isfinite(m) and m > 0:
            probe_m.append(m)
    probe_m = np.array(sorted(set(np.round(probe_m, 6))))

    def count_in(arr, tol_ppm):
        lo = np.searchsorted(arr, probe_m * (1 - tol_ppm / 1e6), side="left")
        hi = np.searchsorted(arr, probe_m * (1 + tol_ppm / 1e6), side="right")
        return hi - lo

    base_w = count_in(pool_mass, WINDOW_PPM)
    new_w = count_in(masses, WINDOW_PPM)
    both_w = count_in(np.sort(np.concatenate([pool_mass, masses])), WINDOW_PPM)
    audit["decoy_cost"] = {
        "window_ppm": WINDOW_PPM,
        "probe_molecules": int(len(probe_m)),
        "current_pool_median_candidates": float(np.median(base_w)),
        "pubchemlite_curated_median_candidates": float(np.median(new_w)),
        "combined_median_candidates": float(np.median(both_w)),
        "combined_mean_candidates": float(np.mean(both_w)),
        "current_pool_mean_candidates": float(np.mean(base_w)),
        "median_multiplier": float(np.median(both_w) / max(np.median(base_w), 1e-9)),
        "extra_candidates_per_query_median": float(np.median(both_w - base_w)),
    }
    print(f"[DECOY] median candidates per {WINDOW_PPM}ppm window: "
          f"current {np.median(base_w):.0f} -> combined {np.median(both_w):.0f} "
          f"(+{np.median(both_w-base_w):.0f})", flush=True)

    # ------------------------------------------------------------- persist
    keep = df[["FirstBlock", "SMILES", "MolecularFormula", "mass"]].rename(
        columns={"FirstBlock": "inchikey14", "SMILES": "canonical_smiles",
                 "MolecularFormula": "molecular_formula", "mass": "exact_mass"})
    keep = keep.drop_duplicates(subset=["inchikey14"], keep="first")
    keep["source"] = "PUBCHEMLITE"
    keep = keep.sort_values("exact_mass", kind="mergesort").reset_index(drop=True)
    out_parquet = OUTDIR / "pubchemlite_curated.parquet"
    keep.to_parquet(out_parquet, index=False)
    audit["output"] = {
        "parquet": str(out_parquet.relative_to(ROOT)),
        "structures": int(len(keep)),
        "bytes": int(out_parquet.stat().st_size),
    }
    (OUTDIR / "pubchemlite_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\nWrote {out_parquet} ({out_parquet.stat().st_size/1e6:.1f} MB, {len(keep):,} rows)")
    print(f"Wrote {OUTDIR/'pubchemlite_audit.json'}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
