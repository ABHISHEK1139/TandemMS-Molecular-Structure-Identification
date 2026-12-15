"""Task 1 & 2(a) Diagnostic Audit: Local assets, candidate pool depth, coverage, and NP/popularity priors on frozen NP gate."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import numpy as np
import pandas as pd

WORKTREE = pathlib.Path(__file__).resolve().parents[1]
MAIN = pathlib.Path(os.environ.get("CASMI_MAIN_DIR", r"C:\Users\ak612\OneDrive\Desktop\kaggle\kaggle chemistry"))
ASSETS_ROOT = MAIN if (MAIN / "artifacts/mist_np_gate_20261212").exists() else WORKTREE

sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(MAIN))

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog("rdApp.*")


def mrr25_from_ranks(ranks):
    return float(np.mean([1.0 / r if 1 <= r <= 25 else 0.0 for r in ranks]))


def main():
    t0 = time.time()
    gate_dir = ASSETS_ROOT / "artifacts/mist_np_gate_20261212"
    rows = json.loads((gate_dir / "baseline_rows.json").read_text(encoding="utf-8"))["rows"]
    specs = json.loads((gate_dir / "primary_queries.json").read_text(encoding="utf-8"))["rows"]
    spec_by_key = {r["raw_key14"]: r["spectra"] for r in specs if r["included_in_primary_metrics"]}
    ov = json.loads((ASSETS_ROOT / "artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json").read_text(encoding="utf-8"))
    absent_212 = set(ov["canopus_all_source_no_overlap_official_keys"])

    # Load baseline_fast evidence
    ev = np.load(gate_dir / "baseline_fast/np_holdout_evidence.npz", allow_pickle=True)
    # Note: offsets has len 1827 (1826 rows? Let's check)
    print(f"Loaded {len(rows)} baseline_rows, {len(spec_by_key)} primary queries, ev offsets={len(ev['offsets'])}")

    # Load external candidate / prior tables
    pcl = pd.read_parquet(ASSETS_ROOT / "artifacts/coverage/pubchemlite_curated.parquet")
    np_tab = pd.read_parquet(ASSETS_ROOT / "artifacts/ref_datasets/dmitriigluzdov_np_table/natural_products.parquet")
    pop_tab = pd.read_csv(ASSETS_ROOT / "artifacts/ref_datasets/popularity/pool_popularity.csv")
    pool_npz = np.load(ASSETS_ROOT / "artifacts/cache/pool.npz", allow_pickle=True)

    print(f"pool.npz: {len(pool_npz['keys']):,} structs | sources={pd.Series(pool_npz['sources']).value_counts().to_dict()}")
    print(f"pcl: {len(pcl):,} structs | np_tab: {len(np_tab):,} structs (in_casmi_pool={int(np_tab['in_casmi_pool'].sum())}, not_in_pool={int((~np_tab['in_casmi_pool']).sum())})")
    print(f"pop_tab: {len(pop_tab):,} structs")

    # Build lookup dicts by key14 / scorer_key
    pop_by_k = {}
    for row in pop_tab.itertuples(index=False):
        pop_by_k[str(row.inchikey14)] = (
            float(row.log1p_substances), float(row.log1p_pubmed), float(row.log1p_patents),
            float(row.pop), int(row.np_coconut), int(row.np_lotus), int(row.np_npatlas)
        )

    np_by_k = {}
    for row in np_tab.itertuples(index=False):
        val = (
            1 if row.in_lotus else 0,
            1 if row.in_npatlas else 0,
            float(row.n_organisms) if pd.notna(row.n_organisms) else 0.0,
            float(row.n_references) if pd.notna(row.n_references) else 0.0,
            float(np.log1p(row.pubchem_substances)) if pd.notna(row.pubchem_substances) else 0.0,
            float(np.log1p(row.pubmed_articles)) if pd.notna(row.pubmed_articles) else 0.0,
            float(np.log1p(row.patents)) if pd.notna(row.patents) else 0.0,
            1 if row.in_casmi_pool else 0,
        )
        if row.scorer_key:
            np_by_k[str(row.scorer_key)] = val
        if row.ik14 and str(row.ik14) not in np_by_k:
            np_by_k[str(row.ik14)] = val

    # Check pcl & np_tab extra candidate window density on the 612 NP queries
    pcl_mass = pcl["exact_mass"].values.astype(np.float64)
    pcl_k14 = pcl["inchikey14"].values.astype(str)
    np_not_pool = np_tab[~np_tab["in_casmi_pool"]].copy()
    np_not_pool_valid = np_not_pool[np_not_pool["mono_mass"].notna() & (np_not_pool["scorer_key"] != "")].copy()
    np_mass = np_not_pool_valid["mono_mass"].values.astype(np.float64)
    np_k14 = np_not_pool_valid["scorer_key"].values.astype(str)
    np_raw_k14 = np_not_pool_valid["ik14"].values.astype(str)

    # Check pool coverage of DC absent truths and window sizes
    dc_rows = [r for r in rows if r["tier"] == "DC"]
    extra_pcl_counts, extra_np_counts = [], []
    pcl_rescued_absent, np_rescued_absent, union_rescued_absent = 0, 0, 0
    absent_total = 0

    for r in dc_rows:
        qk = r["mid"].rsplit("_", 1)[0]
        sps = spec_by_key[qk]
        # Compute neutral mass of first spectrum as in build_np_holdout_benchmark.py
        # Approximate using exact_mass of adduct or p_mz - proton for quick window check
        # Actually use src.core.preprocessing_v3.neutral_mass!
        from src.core.preprocessing_v3 import neutral_mass
        m0 = neutral_mass(float(sps[0]["precursor_mz"]), str(sps[0]["adduct"]))
        existing = set(r["ordered_official_keys"])
        d_pcl = np.abs(pcl_mass - m0) / m0 * 1e6
        c_pcl = set(pcl_k14[d_pcl <= 8.5]) - existing
        d_np = np.abs(np_mass - m0) / m0 * 1e6
        mask_np = d_np <= 8.5
        c_np = set(np_k14[mask_np]) - existing
        extra_pcl_counts.append(len(c_pcl))
        extra_np_counts.append(len(c_np))
        if r["baseline_rank"] < 1:
            absent_total += 1
            t = r["truth_official_key14"]
            rt = r["raw_truth_key14"]
            in_p = (t in c_pcl) or (rt in c_pcl)
            # Check full pcl keys in window (some pcl ik14 might differ from scorer_key by tautomer!)
            in_n = (t in c_np) or (rt in set(np_raw_k14[mask_np]))
            if in_p:
                pcl_rescued_absent += 1
            if in_n:
                np_rescued_absent += 1
            if in_p or in_n:
                union_rescued_absent += 1

    print(f"\n[DC External Window Audit (8.5 ppm around spec[0] m0)]")
    print(f"  PCL extra cands/query: mean={np.mean(extra_pcl_counts):.2f}, median={np.median(extra_pcl_counts):.1f}, max={np.max(extra_pcl_counts)}")
    print(f"  NP_not_in_pool extra cands/query: mean={np.mean(extra_np_counts):.2f}, median={np.median(extra_np_counts):.1f}, max={np.max(extra_np_counts)}")
    print(f"  DC absent truths (n={absent_total}): PCL_window_hit={pcl_rescued_absent}, NP_not_pool_window_hit={np_rescued_absent}, Union={union_rescued_absent}")

    # Check how often NP priors / popularity priors favor truth vs rank-1 decoy on D2 & DC R2-25!
    print("\n[Prior & Feature Separation on Base Top-25 (Truth at Rank 2-25 vs Rank-1 Decoy)]")
    for tier in ["DC", "D2"]:
        sub = [r for r in rows if r["tier"] == tier and 2 <= r["baseline_rank"] <= 25]
        for label, filt in [("all_R2-25", sub), ("canopus_absent_R2-25", [r for r in sub if r["truth_official_key14"] in absent_212])]:
            lotus_t, lotus_d = [], []
            npa_t, npa_d = [], []
            pop_t, pop_d = [], []
            sub_t, sub_d = [], []
            org_t, org_d = [], []
            for r in filt:
                tkey = r["truth_official_key14"]
                r1key = r["ordered_official_keys"][0]
                nt = np_by_k.get(tkey, (0,0,0,0,0,0,0,0))
                nd = np_by_k.get(r1key, (0,0,0,0,0,0,0,0))
                pt = pop_by_k.get(tkey, (0,0,0,0,0,0,0))
                pd_ = pop_by_k.get(r1key, (0,0,0,0,0,0,0))
                lotus_t.append(nt[0]); lotus_d.append(nd[0])
                npa_t.append(nt[1]); npa_d.append(nd[1])
                org_t.append(nt[2]); org_d.append(nd[2])
                pop_t.append(pt[3]); pop_d.append(pd_[3])
                sub_t.append(max(nt[4], pt[0])); sub_d.append(max(nd[4], pd_[0]))
            print(f"  {tier} {label} (n={len(filt)}):")
            print(f"    in_lotus:   truth={np.mean(lotus_t):.3f} vs rank1={np.mean(lotus_d):.3f}")
            print(f"    in_npatlas: truth={np.mean(npa_t):.3f} vs rank1={np.mean(npa_d):.3f}")
            print(f"    n_orgs:     truth={np.mean(org_t):.2f} vs rank1={np.mean(org_d):.2f}")
            print(f"    log_sub:    truth={np.mean(sub_t):.2f} vs rank1={np.mean(sub_d):.2f}")
            print(f"    pop_score:  truth={np.mean(pop_t):.2f} vs rank1={np.mean(pop_d):.2f}")

    # Check d_max bins across DC, D1, D2
    print("\n[Performance by d_max bin]")
    bins = [(-1.0, 0.30, "<0.30"), (0.30, 0.60, "0.30-0.60"), (0.60, 0.80, "0.60-0.80"), (0.80, 1.01, ">=0.80")]
    for tier in ["DC", "D1", "D2"]:
        sub = [r for r in rows if r["tier"] == tier]
        parts = []
        for lo, hi, nm in bins:
            b = [r for r in sub if lo <= r["d_max"] < hi]
            mrr = mrr25_from_ranks([r["baseline_rank"] for r in b]) if b else 0.0
            in25 = sum(1 for r in b if 1 <= r["baseline_rank"] <= 25)
            r1 = sum(1 for r in b if r["baseline_rank"] == 1)
            parts.append(f"{nm}: n={len(b)} R1={r1} in25={in25} MRR={mrr:.4f}")
        print(f"  {tier}: " + " | ".join(parts))

    # Check polarity / mist_supported split
    print("\n[Performance by all_positive / mist_supported]")
    for tier in ["DC", "D2"]:
        sub = [r for r in rows if r["tier"] == tier]
        for flag in [True, False]:
            b = [r for r in sub if r["all_positive"] == flag]
            mrr = mrr25_from_ranks([r["baseline_rank"] for r in b])
            r1 = sum(1 for r in b if r["baseline_rank"] == 1)
            in25 = sum(1 for r in b if 1 <= r["baseline_rank"] <= 25)
            print(f"  {tier} all_positive={flag}: n={len(b)} R1={r1} in25={in25} MRR={mrr:.4f}")

    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
