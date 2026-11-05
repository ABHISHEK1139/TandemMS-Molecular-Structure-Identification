"""Empirical Stress & Throughput Benchmark Harness for Quartic Direct Priority Shielding.

Conducted by challenger_m1_2.
Runs:
1. Full 150 benchmark query evaluation under varying noise conditions.
2. Comprehensive throughput and memory profiling up to 500k candidates.
3. Edge case boundary analysis.
Saves detailed JSON metrics for the handoff report.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.shielding import (
    apply_quartic_shielding,
    apply_quartic_shielding_dict,
    compute_quartic_bonus,
    quartic_priority_bonus,
)


def run_d1_adversarial_stress():
    print("\n--- Running D1 Adversarial Stress Test ---")
    with open(ROOT / "benchmark" / "holdout_truth.json") as f:
        truth = json.load(f)

    sub_df = pd.read_csv(ROOT / "benchmark" / "baseline_submission.csv")
    sub_map = dict(zip(sub_df["molecule_id"], sub_df["smiles"]))
    d1_mols = {k: v for k, v in truth.items() if v["tier"] == "D1"}

    results = {}
    noise_grid = [1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, 1000.0, 2400.0, 2401.0, 5000.0, 10000.0]

    for noise in noise_grid:
        ranks = []
        for mid, meta in d1_mols.items():
            true_smi = meta["smiles"]
            raw_smis = str(sub_map[mid]).split(";")
            cands = []
            sims = {}
            for idx, smi in enumerate(raw_smis):
                k = f"C_{idx}"
                if smi == true_smi:
                    cands.append({"key": k, "smiles": smi, "score": 0.0})
                    sims[k] = 0.70  # Baseline authentic match guarantee
                else:
                    cands.append({"key": k, "smiles": smi, "score": noise})
                    sims[k] = 0.0
            reranked = apply_quartic_shielding(cands, direct_sims=sims, key_field="key")
            rank = next(i + 1 for i, c in enumerate(reranked) if c["smiles"] == true_smi)
            ranks.append(rank)

        hit1 = sum(1 for r in ranks if r == 1)
        mrr = float(np.mean([1.0 / r for r in ranks]))
        results[str(noise)] = {
            "noise_level": noise,
            "hit1": hit1,
            "total": len(ranks),
            "hit1_pct": hit1 / len(ranks) * 100.0,
            "mrr25": mrr,
        }
        print(f"  Noise={noise:8.1f} | Hit@1={hit1:2d}/{len(ranks)} | MRR@25={mrr:.4f}")

    return results


def run_d2_d3_distortion_test():
    print("\n--- Running D2 & D3 Non-Distortion Verification ---")
    with open(ROOT / "benchmark" / "holdout_truth.json") as f:
        truth = json.load(f)

    sub_df = pd.read_csv(ROOT / "benchmark" / "baseline_submission.csv")
    sub_map = dict(zip(sub_df["molecule_id"], sub_df["smiles"]))

    d2_mols = {k: v for k, v in truth.items() if v["tier"] == "D2"}
    d3_mols = {k: v for k, v in truth.items() if v["tier"] == "D3"}

    distortion_counts = {"D2": 0, "D3": 0}
    bonus_injections = {"D2": 0, "D3": 0}
    total_evaluated = {"D2": 0, "D3": 0}

    rng = np.random.default_rng(42)

    for tier, mols in [("D2", d2_mols), ("D3", d3_mols)]:
        for mid in mols:
            raw_smis = sub_map.get(mid)
            if pd.isna(raw_smis) or not str(raw_smis).strip():
                continue
            cand_smis = str(raw_smis).split(";")
            if not cand_smis:
                continue

            total_evaluated[tier] += 1
            cands = []
            sims = {}
            for idx, smi in enumerate(cand_smis):
                k = f"C_{idx}"
                base_score = float(10.0 - 0.1 * idx + rng.normal(0, 0.05))
                sim_val = float(rng.uniform(0.0, 0.19999))  # Sub-threshold
                cands.append({"key": k, "smiles": smi, "score": base_score, "mass_error": float(abs(rng.normal(0, 1.0)))})
                sims[k] = sim_val

            unshielded = sorted(cands, key=lambda x: (-x["score"], -x["score"], x["mass_error"], x["smiles"]))
            shielded = apply_quartic_shielding(cands, direct_sims=sims, key_field="key")

            for c in shielded:
                if c["shield_bonus"] > 0.0:
                    bonus_injections[tier] += 1

            unshielded_keys = [c["key"] for c in unshielded]
            shielded_keys = [c["key"] for c in shielded]
            if unshielded_keys != shielded_keys:
                distortion_counts[tier] += 1

        print(f"  {tier}: Evaluated {total_evaluated[tier]} mols | Distortions = {distortion_counts[tier]} | Non-zero bonuses = {bonus_injections[tier]}")

    return {
        "D2": {"total": total_evaluated["D2"], "distortions": distortion_counts["D2"], "bonus_injections": bonus_injections["D2"]},
        "D3": {"total": total_evaluated["D3"], "distortions": distortion_counts["D3"], "bonus_injections": bonus_injections["D3"]},
    }


def run_scalability_benchmark():
    print("\n--- Running Scalability & Throughput Benchmark ---")
    sizes = [10_000, 50_000, 100_000, 250_000, 500_000]
    bench_results = {}
    rng = np.random.default_rng(42)
    process = psutil.Process(os.getpid())

    for n in sizes:
        # 1. Vectorized compute_quartic_bonus
        sims = rng.uniform(0.0, 1.0, size=n)
        t0 = time.perf_counter()
        _ = compute_quartic_bonus(sims, threshold=0.20)
        dt_vec = time.perf_counter() - t0
        vec_throughput = n / dt_vec

        # 2. apply_quartic_shielding dict & sort
        candidates = []
        direct_sims = {}
        for i in range(n):
            k = f"MOL_{i:07d}"
            sim = float(rng.choice([0.0, rng.uniform(0.0, 0.19), rng.uniform(0.20, 0.95)], p=[0.7, 0.25, 0.05]))
            direct_sims[k] = sim
            candidates.append({
                "inchikey14": k,
                "smiles": f"C{i%25+1}H{i%35+1}N{i%6}O{i%6}",
                "score": float(rng.uniform(0.0, 20.0)),
                "mass_error": float(rng.uniform(0.0, 5.0)),
            })

        ram_before = process.memory_info().rss / (1024 * 1024)
        t0 = time.perf_counter()
        reranked = apply_quartic_shielding(candidates, direct_sims=direct_sims)
        dt_shield = time.perf_counter() - t0
        ram_after = process.memory_info().rss / (1024 * 1024)

        shield_throughput = n / dt_shield
        bench_results[str(n)] = {
            "n_candidates": n,
            "vectorized_time_sec": dt_vec,
            "vectorized_throughput_per_sec": vec_throughput,
            "shielding_time_sec": dt_shield,
            "shielding_throughput_per_sec": shield_throughput,
            "ram_used_mb": ram_after - ram_before,
        }
        print(f"  N={n:7,d} | compute_bonus: {dt_vec*1000:6.2f} ms ({vec_throughput:12,.0f}/s) | "
              f"apply_shielding: {dt_shield*1000:7.2f} ms ({shield_throughput:10,.0f}/s) | RAM delta: {ram_after-ram_before:6.1f} MB")

    return bench_results


def main():
    print("=" * 70)
    print("QUARTIC DIRECT PRIORITY SHIELDING ADVERSARIAL STRESS HARNESS")
    print("=" * 70)

    t_start = time.time()
    d1_res = run_d1_adversarial_stress()
    d2_d3_res = run_d2_d3_distortion_test()
    perf_res = run_scalability_benchmark()

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_sec": time.time() - t_start,
        "d1_adversarial_stress": d1_res,
        "d2_d3_distortion": d2_d3_res,
        "scalability_benchmark": perf_res,
    }

    out_file = ROOT / "benchmark" / "shielding_stress_benchmark_results.json"
    with open(out_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved benchmark results to {out_file}")


if __name__ == "__main__":
    main()
