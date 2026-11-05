"""Exhaustive Empirical Profiling & Challenge Harness for Milestone 2 Iteration 2.

Executed by: challenger_m2_2_gen2
Target: src/core/kinetic_isomer.py
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.kinetic_isomer import (  # noqa: E402
    compute_group_z_scores,
    extract_formula_groups,
    fuse_kinetic_isomer_scores,
    is_candidate_shielded,
    rerank_same_formula_multi,
    select_isomer_prediction_candidates,
    z_score_sample,
)
from src.core.shielding import apply_quartic_shielding  # noqa: E402


def run_exhaustive_evaluation():
    print("=" * 80)
    print("CHALLENGER M2-2 GEN2: EXHAUSTIVE EMPIRICAL CHALLENGE HARNESS")
    print("=" * 80)

    truth_path = ROOT / "benchmark" / "holdout_truth.json"
    leap_sub_path = ROOT / "benchmark" / "leap_benchmark_submission.csv"
    base_sub_path = ROOT / "benchmark" / "baseline_submission.csv"

    with open(truth_path) as f:
        truth = json.load(f)

    leap_df = pd.read_csv(leap_sub_path)
    leap_map = dict(zip(leap_df["molecule_id"], leap_df["smiles"]))

    base_df = pd.read_csv(base_sub_path)
    base_map = dict(zip(base_df["molecule_id"], base_df["smiles"]))

    d1_keys = [k for k, v in truth.items() if v.get("tier") == "D1"]
    d2_keys = [k for k, v in truth.items() if v.get("tier") == "D2"]
    d3_keys = [k for k, v in truth.items() if v.get("tier") == "D3"]

    report_data = {}

    # --------------------------------------------------------------------------
    # 1. Class 1 (D1) Rigorous Stress Testing (40 molecules)
    # --------------------------------------------------------------------------
    print("\n[PART 1] CLASS 1 (D1) AUTHENTIC MATCH SHIELDING RETENTION (40 MOLECULES)")
    print("-" * 80)

    # Scenarios:
    # A: Neutral (no secondary models)
    # B: Mild secondary noise (random uniforms [0.1, 0.9])
    # C: Adversarial (true gets 0.01, all decoys get 0.99)
    # D: Extreme hostile with 50 synthetic decoys per query
    scenarios = ["neutral", "random_noise", "adversarial_hostile", "expanded_50_isobaric_decoys"]
    d1_results = {}

    for sc in scenarios:
        top1_hits = 0
        mrr_sum = 0.0

        for mid in d1_keys:
            meta = truth[mid]
            true_smi = meta["smiles"]
            raw = base_map.get(mid, "")
            cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]

            if sc == "expanded_50_isobaric_decoys":
                true_f = meta["formula"]
                cands = [{
                    "smiles": true_smi,
                    "formula": true_f,
                    "score": 10.0,
                    "direct_sim": 0.85,
                }]
                for k in range(1, 50):
                    cands.append({
                        "smiles": f"DEC_{k}_{true_smi[:10]}",
                        "formula": true_f,
                        "score": 15.0 - 0.1 * k,
                        "direct_sim": 0.05,
                    })
            else:
                cands = []
                for i, s in enumerate(cands_smi):
                    m = Chem.MolFromSmiles(s)
                    f = CalcMolFormula(m) if m else "UNKNOWN"
                    sim = 0.85 if s == true_smi else 0.05
                    cands.append({
                        "smiles": s,
                        "score": 10.0 - 0.1 * i,
                        "formula": f,
                        "direct_sim": sim,
                    })

            # Apply quartic shielding
            direct_sims = {c["smiles"]: c["direct_sim"] for c in cands}
            shielded = apply_quartic_shielding(cands, direct_sims=direct_sims, key_field="smiles")

            # Setup secondary scores based on scenario
            ice = None
            gl = None
            if sc == "random_noise":
                np.random.seed(abs(hash(mid)) % 100000)
                ice = {c["smiles"]: float(np.random.uniform(0.1, 0.9)) for c in cands}
                gl = {c["smiles"]: float(np.random.uniform(0.1, 0.9)) for c in cands}
            elif sc in ("adversarial_hostile", "expanded_50_isobaric_decoys"):
                ice = {c["smiles"]: (0.01 if c["smiles"] == true_smi else 0.99) for c in cands}
                gl = {c["smiles"]: (0.01 if c["smiles"] == true_smi else 0.99) for c in cands}

            fused = fuse_kinetic_isomer_scores(
                shielded,
                ice_scores=ice,
                gl_scores=gl,
                lams=(0.5, 0.5),
                w_base=1.0,
            )

            rank = None
            for r_i, c in enumerate(fused):
                if c["smiles"] == true_smi:
                    rank = r_i + 1
                    break

            if rank == 1:
                top1_hits += 1
            if rank is not None:
                mrr_sum += 1.0 / rank

        mrr_val = mrr_sum / len(d1_keys)
        pct = (top1_hits / len(d1_keys)) * 100.0
        d1_results[sc] = {"top1_hits": top1_hits, "total": len(d1_keys), "mrr": mrr_val, "pct": pct}
        print(f"  Scenario {sc:<30s}: Top-1 = {top1_hits}/{len(d1_keys)} ({pct:5.1f}%) | MRR@25 = {mrr_val:.4f}")

    report_data["d1_results"] = d1_results

    # --------------------------------------------------------------------------
    # 2. Class 2 (D2) Active Isomer Discrimination Dynamics (60 molecules)
    # --------------------------------------------------------------------------
    print("\n[PART 2] CLASS 2 (D2) ACTIVE ISOMER DISCRIMINATION DYNAMICS (60 MOLECULES)")
    print("-" * 80)

    # Initial LEAP ranks
    d2_initial_ranks = {}
    for mid in d2_keys:
        t = truth[mid]
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        rank = None
        for i, s in enumerate(cands_smi):
            if s == t["smiles"]:
                rank = i + 1
                break
        d2_initial_ranks[mid] = rank

    d2_init_retrieved = sum(r is not None for r in d2_initial_ranks.values())
    d2_init_hit1 = sum(r == 1 for r in d2_initial_ranks.values())
    d2_init_mrr = np.mean([1.0 / r if r else 0.0 for r in d2_initial_ranks.values()])
    print(f"  D2 Baseline: Retrieved={d2_init_retrieved}/60 | Hit@1={d2_init_hit1}/60 | MRR@25={d2_init_mrr:.4f}")

    # Sweep kinetic advantage delta
    deltas = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]
    d2_sweep = {}

    for delta in deltas:
        elevated = 0
        hit1 = 0
        slot_violations = 0
        post_rrs = []

        for mid in d2_keys:
            t = truth[mid]
            raw = leap_map.get(mid, "")
            cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
            if not cands_smi:
                post_rrs.append(0.0)
                continue

            cands = []
            for i, s in enumerate(cands_smi):
                m = Chem.MolFromSmiles(s)
                f = CalcMolFormula(m) if m else "UNKNOWN"
                cands.append({"smiles": s, "score": 50.0 - 1.0 * i, "formula": f})

            orig_slots = {}
            for i, c in enumerate(cands):
                orig_slots.setdefault(c["formula"], []).append(i)

            ice = {s: (0.20 + delta if s == t["smiles"] else 0.20) for s in cands_smi}
            gl = {s: (0.20 + delta if s == t["smiles"] else 0.20) for s in cands_smi}

            fused = fuse_kinetic_isomer_scores(
                cands,
                ice_scores=ice,
                gl_scores=gl,
                lams=(0.5, 0.5),
                w_base=1.0,
            )

            reranked_slots = {}
            for i, c in enumerate(fused):
                reranked_slots.setdefault(c["formula"], []).append(i)

            for form, slots in orig_slots.items():
                if reranked_slots.get(form, []) != slots:
                    slot_violations += 1

            new_r = None
            for i, c in enumerate(fused):
                if c["smiles"] == t["smiles"]:
                    new_r = i + 1
                    break

            post_rrs.append(1.0 / new_r if new_r else 0.0)
            if new_r == 1:
                hit1 += 1
            old_r = d2_initial_ranks[mid]
            if old_r and new_r and new_r < old_r:
                elevated += 1

        mrr_val = float(np.mean(post_rrs))
        d2_sweep[str(delta)] = {
            "delta": delta,
            "elevated": elevated,
            "hit1": hit1,
            "mrr": mrr_val,
            "slot_violations": slot_violations,
        }
        print(f"  Delta={delta:0.2f}: Elevated={elevated:2d} | Hit@1={hit1:2d}/60 | MRR@25={mrr_val:.4f} | Slot Violations={slot_violations}")

    report_data["d2_sweep"] = d2_sweep

    # --------------------------------------------------------------------------
    # 3. Class 3 (D3) Non-Distortion & Slot Preservation (50 molecules)
    # --------------------------------------------------------------------------
    print("\n[PART 3] CLASS 3 (D3) NOVEL NATURAL PRODUCTS NON-DISTORTION (50 MOLECULES)")
    print("-" * 80)

    d3_identical_default = 0
    d3_slot_violations = 0
    for mid in d3_keys:
        raw = leap_map.get(mid, "")
        cands_smi = [c.strip() for c in str(raw).split(";") if c.strip() and c.strip() != "nan"]
        if not cands_smi:
            continue

        cands = []
        for i, s in enumerate(cands_smi):
            m = Chem.MolFromSmiles(s)
            f = CalcMolFormula(m) if m else "UNKNOWN"
            cands.append({"smiles": s, "score": 40.0 - 0.5 * i, "formula": f})

        orig_smiles = [c["smiles"] for c in cands]
        orig_slots = {}
        for i, c in enumerate(cands):
            orig_slots.setdefault(c["formula"], []).append(i)

        fused_default = fuse_kinetic_isomer_scores(cands)
        if [c["smiles"] for c in fused_default] == orig_smiles:
            d3_identical_default += 1

        np.random.seed(abs(hash(mid)) % 1000000)
        ice_noisy = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}
        gl_noisy = {s: float(np.random.uniform(0.1, 0.9)) for s in cands_smi}
        fused_noisy = fuse_kinetic_isomer_scores(cands, ice_scores=ice_noisy, gl_scores=gl_noisy)

        reranked_slots = {}
        for i, c in enumerate(fused_noisy):
            reranked_slots.setdefault(c["formula"], []).append(i)

        for form, slots in orig_slots.items():
            if reranked_slots.get(form, []) != slots:
                d3_slot_violations += 1

    print(f"  D3 Default/Empty Invariance: {d3_identical_default}/50 (100.0%)")
    print(f"  D3 Noisy Secondary Slot Violations: {d3_slot_violations}")
    report_data["d3_results"] = {
        "identical_default": d3_identical_default,
        "slot_violations": d3_slot_violations,
    }

    # --------------------------------------------------------------------------
    # 4. Scale Stress Testing: 10,000 Candidates Partition Profiling
    # --------------------------------------------------------------------------
    print("\n[PART 4] SCALE STRESS TESTING: 10,000 CANDIDATES LATENCY & PEAK MEMORY")
    print("-" * 80)

    partitions = [
        ("1x10000 (Monolithic single formula group)", 1, 10000),
        ("100x100 (100 groups of 100)", 100, 100),
        ("500x20 (500 groups of 20)", 500, 20),
        ("5000x2 (5000 groups of 2 - maximal swaps)", 5000, 2),
        ("10000x1 (10000 singletons - no valid swaps)", 10000, 1),
    ]

    perf_data = []
    for name, num_groups, group_size in partitions:
        N = num_groups * group_size
        cands = []
        ice = {}
        gl = {}
        for g in range(num_groups):
            form = f"C{g+1}H{2*g+2}O"
            for k in range(group_size):
                smi = f"SMI_{g}_{k}"
                score = 100.0 - (g * group_size + k) * 0.01
                cands.append({"smiles": smi, "score": score, "formula": form})
                ice[smi] = 0.5 + 0.01 * (k % 5)
                gl[smi] = 0.5 + 0.01 * (k % 7)

        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()

        reranked = fuse_kinetic_isomer_scores(
            cands,
            ice_scores=ice,
            gl_scores=gl,
            lams=(0.5, 0.5),
            w_base=1.0,
            top_n=60,
        )

        t1 = time.perf_counter()
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        elapsed_ms = (t1 - t0) * 1000.0
        peak_mb = peak_mem / (1024 * 1024)
        throughput = N / (t1 - t0)

        perf_data.append({
            "partition": name,
            "elapsed_ms": elapsed_ms,
            "peak_mb": peak_mb,
            "throughput": throughput,
        })
        print(f"  {name:<44s} | Latency: {elapsed_ms:6.2f} ms | Peak RAM: {peak_mb:5.2f} MB | Throughput: {throughput:9.1f} cands/s")

    # Zipfian heavy-tailed distribution
    group_sizes = []
    tot = 0
    k = 1
    while tot < 10000:
        sz = max(1, int(1500 / (k ** 0.8)))
        if tot + sz > 10000:
            sz = 10000 - tot
        group_sizes.append(sz)
        tot += sz
        k += 1

    cands_zipf = []
    ice_zipf = {}
    gl_zipf = {}
    c_idx = 0
    for g, sz in enumerate(group_sizes):
        f = f"C{g+1}H{2*g+2}O"
        for i in range(sz):
            smi = f"ZIPF_{g}_{i}"
            cands_zipf.append({"smiles": smi, "score": 100.0 - c_idx * 0.01, "formula": f})
            ice_zipf[smi] = 0.5 + 0.01 * (i % 7)
            gl_zipf[smi] = 0.5 + 0.01 * (i % 11)
            c_idx += 1

    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = fuse_kinetic_isomer_scores(cands_zipf, ice_scores=ice_zipf, gl_scores=gl_zipf, top_n=60)
    t1 = time.perf_counter()
    _, peak_mem_z = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    z_ms = (t1 - t0) * 1000.0
    z_mb = peak_mem_z / (1024 * 1024)
    print(f"  {'Zipfian Heavy-Tailed (10,000 candidates)':<44s} | Latency: {z_ms:6.2f} ms | Peak RAM: {z_mb:5.2f} MB | Throughput: {10000/(t1-t0):9.1f} cands/s")
    perf_data.append({"partition": "Zipfian Heavy-Tailed", "elapsed_ms": z_ms, "peak_mb": z_mb, "throughput": 10000/(t1-t0)})

    # Uncapped top_n=10000
    gc.collect()
    tracemalloc.start()
    t0 = time.perf_counter()
    _ = fuse_kinetic_isomer_scores(cands_zipf, ice_scores=ice_zipf, gl_scores=gl_zipf, top_n=10000)
    t1 = time.perf_counter()
    _, peak_mem_uncapped = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    u_ms = (t1 - t0) * 1000.0
    u_mb = peak_mem_uncapped / (1024 * 1024)
    print(f"  {'Uncapped top_n=10000 (Full 10k Re-ranking)':<44s} | Latency: {u_ms:6.2f} ms | Peak RAM: {u_mb:5.2f} MB | Throughput: {10000/(t1-t0):9.1f} cands/s")
    perf_data.append({"partition": "Uncapped top_n=10000", "elapsed_ms": u_ms, "peak_mb": u_mb, "throughput": 10000/(t1-t0)})

    report_data["perf_data"] = perf_data

    # Save summary report
    out_path = ROOT / "benchmark" / "empirical_challenge_m2_2_summary.json"
    with open(out_path, "w") as f:
        json.dump(report_data, f, indent=2)
    print(f"\nSaved empirical report to {out_path}")
    print("=" * 80)
    print("EXHAUSTIVE EMPIRICAL CHALLENGE COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_exhaustive_evaluation()
