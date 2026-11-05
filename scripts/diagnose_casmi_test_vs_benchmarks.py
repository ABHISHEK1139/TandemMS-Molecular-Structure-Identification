"""Forensic Characterization of CASMI Visible Test vs. Benchmark Distributions.

Compares:
1. Clean-v4 (Layer A, N=450)
2. GNPS (Layer B, N=70)
3. CASMI Visible Test (test.parquet: 1,213 spectra, 400 molecules)

Metrics Analyzed (Strictly Label-Free on CASMI):
- Precursor mass & m/z distribution
- Candidate pool sizes (8.5 ppm & 30 ppm)
- Adduct & ionization mode distributions
- Peak counts & spectral complexity
- Collision energy distribution
- Direct spectral library match similarity distribution (Entropy sim >= 0.1, 0.5, 0.7, 0.85, 0.88)
- Shifted analog search similarity distribution
- Dual Shield trigger rate on CASMI test
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.core.preprocessing_v3 import neutral_mass
from scripts.benchmark_gbdt_meta_ranker import _clean_numba, entropy_sim_numba, search_shift_numba


def main():
    print("=" * 110)
    print("  CASMI 2026 FORENSIC BENCHMARK vs. VISIBLE TEST DISTRIBUTION AUDIT")
    print("  Analyzing Clean-v4 (N=450) vs Fresh GNPS (N=70) vs CASMI Visible Test (400 molecules / 1,213 spectra)")
    print("=" * 110, flush=True)

    t0 = time.time()
    # 1. Load Candidate Catalog & Reference Library
    print("[1/4] Loading Candidate Catalog & Unified Library...", flush=True)
    cands_df = pd.read_parquet(ROOT / "artifacts/v3_clean/candidate_union.parquet")
    cand_mass = cands_df["exact_mass"].values.astype(np.float64)
    cand_sources = cands_df["source"].values

    tbl_ref = pq.read_table(ROOT / "artifacts/v3_clean/clean_v4_reference_library.parquet")
    df_ref = tbl_ref.to_pandas()
    mzc = tbl_ref.column("peaks_mz").combine_chunks()
    itc = tbl_ref.column("peaks_intensity").combine_chunks()
    ref_off = mzc.offsets.to_numpy().astype(np.int64)
    ref_allmz = mzc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_allin = itc.values.to_numpy(zero_copy_only=False).astype(np.float32)
    ref_nms = df_ref["neutral_mass"].to_numpy(dtype=np.float64)
    ref_ces = df_ref["collision_energy"].to_numpy(dtype=np.float32)
    ref_iks = df_ref["inchikey14"].to_numpy(dtype=object)
    ref_order = np.argsort(ref_nms)
    sorted_ref_nms = ref_nms[ref_order]

    # Analog index
    n_peaks_arr = np.diff(ref_off)
    rep_dict = {}
    for i in range(len(ref_iks)):
        ik = ref_iks[i]
        if ik and (ik not in rep_dict or n_peaks_arr[i] > n_peaks_arr[rep_dict[ik]]):
            rep_dict[ik] = i
    rep_indices = np.array(sorted(rep_dict.values()), dtype=np.int64)
    rep_nms = ref_nms[rep_indices]
    rep_ces = ref_ces[rep_indices]
    print(f"Loaded {len(cands_df):,} candidates and {len(df_ref):,} reference spectra in {time.time()-t0:.1f}s.")

    # 2. Load Cohorts
    print("\n[2/4] Loading Cohort Metadata...", flush=True)
    # Clean-v4
    b_df = pd.read_parquet(ROOT / "artifacts/v3_clean/benchmark_v4_queries.parquet")
    # Fresh GNPS
    gnps_df = pd.read_parquet(ROOT / "artifacts/validation/layer_b_fresh_gnps_200.parquet")
    # CASMI Visible Test
    test_df = pd.read_parquet(ROOT / "dataset/test.parquet")

    # Group CASMI test by molecule_id
    test_df['nm'] = [neutral_mass(float(mz), str(ad)) for mz, ad in zip(test_df.precursor_mz, test_df.adduct)]
    mols = list(test_df.groupby('molecule_id'))

    print(f"  Clean-v4 queries:       {len(b_df):,}")
    print(f"  Fresh GNPS queries:     {len(gnps_df):,}")
    print(f"  CASMI test molecules:   {len(mols):,} ({len(test_df):,} spectra)")

    # 3. Precursor Mass & Candidate Pool Audit
    print("\n" + "=" * 80)
    print("  DIMENSION 1: PRECURSOR MASS & CANDIDATE POOL SIZES")
    print("=" * 80)

    def audit_candidate_pools(masses, name):
        p85 = []
        p30 = []
        zero_85 = 0
        zero_30 = 0
        for m in masses:
            if not np.isfinite(m) or m <= 0:
                continue
            diffs = np.abs(cand_mass - m) / m * 1e6
            c85 = np.sum(diffs <= 8.5)
            c30 = np.sum(diffs <= 30.0)
            p85.append(c85)
            p30.append(c30)
            if c85 == 0: zero_85 += 1
            if c30 == 0: zero_30 += 1
        p85 = np.array(p85)
        p30 = np.array(p30)
        print(f"[{name}] (N={len(p85)}):")
        print(f"  Precursor Mass Range:   {np.min(masses):.2f} - {np.max(masses):.2f} Da (Median: {np.median(masses):.2f} Da)")
        print(f"  Pool Size @ +-8.5 ppm:  Median = {np.median(p85):.0f}, Mean = {np.mean(p85):.1f}, 90th = {np.percentile(p85, 90):.0f}, Max = {np.max(p85):.0f}")
        print(f"  Zero Cands @ +-8.5 ppm: {zero_85}/{len(p85)} ({zero_85/len(p85)*100:.1f}%)")
        print(f"  Pool Size @ +-30 ppm:   Median = {np.median(p30):.0f}, Mean = {np.mean(p30):.1f}, 90th = {np.percentile(p30, 90):.0f}, Max = {np.max(p30):.0f}")
        print(f"  Zero Cands @ +-30 ppm:  {zero_30}/{len(p30)} ({zero_30/len(p30)*100:.1f}%)")
        return {"mass_median": float(np.median(masses)), "pool_85_median": float(np.median(p85)), "zero_85_pct": zero_85/len(p85)}

    clean_nms = [neutral_mass(float(r.observed_precursor_mz), str(r.observed_adduct)) for _, r in b_df.iterrows()]
    clean_nms = [m for m in clean_nms if np.isfinite(m) and m > 0]
    gnps_nms = list(gnps_df["exact_mass"].dropna().values)
    
    # CASMI test median mass per molecule
    casmi_nms = []
    for mid, sub in mols:
        nms = sub['nm'].dropna().values
        if len(nms):
            target = float(np.median(nms))
            # timsTOF calibration
            casmi_nms.append(target * (1.0 - 1.4 / 1e6))

    audit_candidate_pools(clean_nms, "Clean-v4 (Layer A)")
    print()
    audit_candidate_pools(gnps_nms, "Fresh GNPS (Layer B)")
    print()
    audit_candidate_pools(casmi_nms, "CASMI Visible Test (400 Molecules)")

    # 4. Direct Spectral Library Match Distribution & Dual Shield Triggers
    print("\n" + "=" * 80)
    print("  DIMENSION 2: DIRECT LIBRARY MATCH SIMILARITY & DUAL SHIELD AUDIT")
    print("=" * 80)

    def audit_direct_matches(queries_or_mols, dataset_type):
        max_sims = []
        sim_gte_10 = 0
        sim_gte_50 = 0
        sim_gte_70 = 0
        sim_gte_85 = 0  # Dual shield trigger threshold
        sim_gte_88 = 0

        t_start = time.time()
        for item in queries_or_mols:
            if dataset_type == "casmi_mol":
                mid, sub = item
                nms = sub['nm'].dropna().values
                if len(nms) == 0: continue
                m0 = float(np.median(nms)) * (1.0 - 1.4 / 1e6)
                specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]
            elif dataset_type == "clean":
                row = item
                m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
                specs = [(row["observed_ms2_mzs"], row["observed_ms2_intensities"])]
            elif dataset_type == "gnps":
                row = item
                m0 = float(row["exact_mass"])
                specs = [(row["peaks_mz"], row["peaks_intensity"])]

            tol_dir = m0 * 20.0 / 1e6
            lo_dir = int(np.searchsorted(sorted_ref_nms, m0 - tol_dir, side="left"))
            hi_dir = int(np.searchsorted(sorted_ref_nms, m0 + tol_dir, side="right"))
            dir_cands = ref_order[lo_dir:hi_dir]

            best_sim = 0.0
            if len(dir_cands):
                for q_mzs, q_ints in specs:
                    qm, qp = _clean_numba(np.asarray(q_mzs, dtype=np.float32), np.asarray(q_ints, dtype=np.float32), 0.002, 128)
                    if len(qm) == 0: continue
                    for r_idx in dir_cands:
                        a = ref_off[r_idx]; b = ref_off[r_idx + 1]
                        if b <= a: continue
                        rm, rp = _clean_numba(ref_allmz[a:b], ref_allin[a:b], 0.002, 128)
                        if len(rm) == 0: continue
                        sim = entropy_sim_numba(qm, qp, rm, rp, tol=0.015)
                        if sim > best_sim:
                            best_sim = float(sim)

            max_sims.append(best_sim)
            if best_sim >= 0.10: sim_gte_10 += 1
            if best_sim >= 0.50: sim_gte_50 += 1
            if best_sim >= 0.70: sim_gte_70 += 1
            if best_sim >= 0.85: sim_gte_85 += 1
            if best_sim >= 0.88: sim_gte_88 += 1

        n_q = len(max_sims)
        max_sims = np.array(max_sims)
        print(f"[{dataset_type.upper()}] (N={n_q}, audit took {time.time()-t_start:.1f}s):")
        print(f"  Direct Matches >= 0.10 (Any Signal):    {sim_gte_10}/{n_q} ({sim_gte_10/n_q*100:.1f}%)")
        print(f"  Direct Matches >= 0.50 (Moderate Match):{sim_gte_50}/{n_q} ({sim_gte_50/n_q*100:.1f}%)")
        print(f"  Direct Matches >= 0.70 (Strong Match):  {sim_gte_70}/{n_q} ({sim_gte_70/n_q*100:.1f}%)")
        print(f"  Direct Matches >= 0.85 (Shield Trigger):{sim_gte_85}/{n_q} ({sim_gte_85/n_q*100:.1f}%)")
        print(f"  Direct Matches >= 0.88 (Hard Lock):     {sim_gte_88}/{n_q} ({sim_gte_88/n_q*100:.1f}%)")
        print(f"  Distribution: 25%={np.percentile(max_sims, 25):.3f}, Median={np.median(max_sims):.3f}, 75%={np.percentile(max_sims, 75):.3f}, Max={np.max(max_sims):.3f}")
        return {
            "gte_10_pct": sim_gte_10 / n_q,
            "gte_70_pct": sim_gte_70 / n_q,
            "gte_85_pct": sim_gte_85 / n_q,
            "median": float(np.median(max_sims)),
        }

    clean_sample = [r for _, r in b_df.iterrows()]
    gnps_sample = [r for _, r in gnps_df.iterrows()]

    print("Auditing Clean-v4 (Layer A)...", flush=True)
    res_clean = audit_direct_matches(clean_sample, "clean")
    print()
    print("Auditing Fresh GNPS (Layer B)...", flush=True)
    res_gnps = audit_direct_matches(gnps_sample, "gnps")
    print()
    print("Auditing CASMI Visible Test (400 Molecules)...", flush=True)
    res_casmi = audit_direct_matches(mols, "casmi_mol")

    # 5. Shifted Analog Search Availability
    print("\n" + "=" * 80)
    print("  DIMENSION 3: SHIFTED ANALOG SEARCH AVAILABILITY")
    print("=" * 80)

    def audit_analog_availability(queries_or_mols, dataset_type):
        analog_counts = []
        top_analog_sims = []
        for item in queries_or_mols:
            if dataset_type == "casmi_mol":
                mid, sub = item
                nms = sub['nm'].dropna().values
                if len(nms) == 0: continue
                m0 = float(np.median(nms)) * (1.0 - 1.4 / 1e6)
                specs = [(r.ms2_mzs, r.ms2_normalized_intensities) for r in sub.itertuples()]
            elif dataset_type == "clean":
                row = item
                m0 = neutral_mass(float(row["observed_precursor_mz"]), str(row["observed_adduct"]))
                specs = [(row["observed_ms2_mzs"], row["observed_ms2_intensities"])]
            elif dataset_type == "gnps":
                row = item
                m0 = float(row["exact_mass"])
                specs = [(row["peaks_mz"], row["peaks_intensity"])]

            lo_rep = int(np.searchsorted(rep_nms, m0 - 200.0, side="left"))
            hi_rep = int(np.searchsorted(rep_nms, m0 + 200.0, side="right"))
            analog_cands = rep_indices[lo_rep:hi_rep]

            best_sim = 0.0
            n_qual = 0
            if len(analog_cands):
                shifts = (m0 - rep_nms[lo_rep:hi_rep]).astype(np.float32)
                for q_mzs, q_ints in specs:
                    qm, qp = _clean_numba(np.asarray(q_mzs, dtype=np.float32), np.asarray(q_ints, dtype=np.float32), 0.002, 128)
                    if len(qm) == 0: continue
                    sims = search_shift_numba(qm, qp, analog_cands, ref_off, ref_allmz, ref_allin, shifts, tol=0.015)
                    q_qual = np.where(sims >= 0.15)[0]
                    n_qual = max(n_qual, len(q_qual))
                    if len(q_qual):
                        best_sim = max(best_sim, float(np.max(sims[q_qual])))

            analog_counts.append(n_qual)
            top_analog_sims.append(best_sim)

        n_q = len(analog_counts)
        analog_counts = np.array(analog_counts)
        top_analog_sims = np.array(top_analog_sims)
        print(f"[{dataset_type.upper()}] (N={n_q}):")
        print(f"  Queries with >=1 Analog (sim>=0.15): {np.sum(analog_counts > 0)}/{n_q} ({np.sum(analog_counts > 0)/n_q*100:.1f}%)")
        print(f"  Queries with >=10 Analogs:           {np.sum(analog_counts >= 10)}/{n_q} ({np.sum(analog_counts >= 10)/n_q*100:.1f}%)")
        print(f"  Top Analog Sim (Median / 90th):      {np.median(top_analog_sims):.3f} / {np.percentile(top_analog_sims, 90):.3f}")
        print(f"  Analogs Available (Median / 90th):   {np.median(analog_counts):.0f} / {np.percentile(analog_counts, 90):.0f}")

    print("Auditing Clean-v4...", flush=True)
    audit_analog_availability(clean_sample[:100], "clean")
    print()
    print("Auditing Fresh GNPS...", flush=True)
    audit_analog_availability(gnps_sample, "gnps")
    print()
    print("Auditing CASMI Visible Test (100 sample)...", flush=True)
    audit_analog_availability(mols[:100], "casmi_mol")

    print("\n" + "=" * 110)
    print("  FORENSIC AUDIT COMPLETE.")
    print("=" * 110, flush=True)


if __name__ == "__main__":
    main()
