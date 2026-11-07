"""Simulate and benchmark Blueprint 1 (Substructure-Gated Neutral Loss Channel) on timstoof_disjoint_v1."""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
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
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from scripts.evaluate_disjoint_benchmark import evaluate_submission, to_key14
from scripts.validate_historical_sign_reproduction import build_candidate_predictions
from src.core.config import ARTIFACTS_DIR

BENCHMARK_DIR = ARTIFACTS_DIR / "benchmarks" / "timstoof_disjoint_v1"

# Curated catalog of diagnostic natural product neutral losses
DIAGNOSTIC_LOSSES = [
    {"name": "hexose", "dm": 162.0528, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "deoxyhexose", "dm": 146.0579, "smarts": "[C;R1]1[O;R1][C;R1]([CH3])[C;R1][C;R1][C;R1]1", "w": 1.00},
    {"name": "pentose", "dm": 132.0423, "smarts": "[OX2][C;R1]1[O;R1][C;R1][C;R1][C;R1]1", "w": 0.90},
    {"name": "glucuronide", "dm": 176.0321, "smarts": "[C;R1]1[O;R1][C;R1](C(=O)[OH])[C;R1][C;R1][C;R1]1", "w": 1.10},
    {"name": "acetyl", "dm": 42.0106, "smarts": "[OX2,NX3]C(=O)[CH3]", "w": 0.70},
    {"name": "co2", "dm": 43.9898, "smarts": "C(=O)[OH]", "w": 0.60},
    {"name": "water", "dm": 18.0106, "smarts": "[CX4][OH]", "w": 0.40},
    {"name": "methoxy", "dm": 32.0262, "smarts": "[OX2][CH3]", "w": 0.50},
    {"name": "co", "dm": 27.9949, "smarts": "C(=O)", "w": 0.40},
]

def precompile_patterns():
    patterns = {}
    for d in DIAGNOSTIC_LOSSES:
        patt = Chem.MolFromSmarts(d["smarts"])
        if patt is not None:
            patterns[d["name"]] = patt
    return patterns

def compute_neutral_loss_scores(query_rows, candidate_smiles, patterns, mol_cache):
    """
    Computes continuous, substructure-gated neutral loss scores.
    """
    # 1. Extract observed neutral losses from query spectra
    observed_losses = []
    for r in query_rows:
        prec_mz = float(r.precursor_mz)
        q_mzs = np.asarray(r.ms2_mzs, dtype=np.float32)
        q_ints = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        for mz, inten in zip(q_mzs, q_ints):
            if mz < prec_mz - 5.0 and inten > 0.01:
                dm = prec_mz - mz
                observed_losses.append((dm, inten))
                
    if not observed_losses:
        return np.zeros(len(candidate_smiles), dtype=np.float32)

    # 2. Score each candidate
    raw_scores = []
    for s in candidate_smiles:
        if s not in mol_cache:
            try:
                mol_cache[s] = Chem.MolFromSmiles(s)
            except Exception:
                mol_cache[s] = None
        mol = mol_cache[s]
        if mol is None:
            raw_scores.append(0.0)
            continue

        cand_score = 0.0
        for d in DIAGNOSTIC_LOSSES:
            patt = patterns.get(d["name"])
            if patt is None or not mol.HasSubstructMatch(patt):
                continue

            # Find best matching observed loss peak within 10 ppm
            best_match = 0.0
            theo_dm = d["dm"]
            for dm_obs, inten in observed_losses:
                ppm_err = abs(dm_obs - theo_dm) / theo_dm * 1e6
                if ppm_err <= 10.0:
                    quality = np.sqrt(inten) * np.exp(-0.5 * (ppm_err / 4.0) ** 2)
                    if quality > best_match:
                        best_match = quality
            cand_score += d["w"] * best_match
        raw_scores.append(cand_score)

    raw_scores = np.array(raw_scores, dtype=np.float32)
    std_s = float(np.std(raw_scores))
    if std_s > 1e-5:
        z_scores = (raw_scores - float(np.mean(raw_scores))) / std_s
    else:
        z_scores = np.zeros_like(raw_scores)
    return z_scores


def main():
    print("=" * 80)
    print("  SIMULATION: BLUEPRINT 1 SUBSTRUCTURE-GATED NEUTRAL LOSS CHANNEL")
    print("=" * 80)

    # 1. Load benchmark data
    gt_df = pd.read_parquet(BENCHMARK_DIR / "ground_truth.parquet")
    q_df = pd.read_parquet(BENCHMARK_DIR / "queries.parquet")
    pool_df = pd.read_parquet(
        BENCHMARK_DIR / "candidate_pool_universe.parquet",
        columns=['canonical_smiles', 'inchikey14', 'exact_mass']
    )

    variants = build_candidate_predictions(gt_df, pool_df)
    base_df = variants['baseline']
    base_metrics = evaluate_submission(gt_df, base_df)

    print(f"\n[Baseline v55 (0.478 SOTA Base)]")
    print(f"  Overall MRR@25:       {base_metrics['overall_mrr25']:.4f}")
    print(f"  Class-1 Control MRR:  {base_metrics['cohort_class1_mrr25']:.4f}")
    print(f"  Class-2 Disjoint MRR: {base_metrics['cohort_class2_mrr25']:.4f}")

    # Group queries by molecule_id
    q_grouped = collections.defaultdict(list)
    for row in q_df.itertuples():
        q_grouped[row.molecule_id].append(row)

    patterns = precompile_patterns()
    print(f"\nCompiled {len(patterns)} diagnostic SMARTS patterns.")

    mol_cache = {}
    nl_scores_by_mid = {}

    print("[Scoring benchmark candidates with Neutral Loss Channel]...", flush=True)
    t0 = time.time()
    for row_idx, r in gt_df.iterrows():
        mid = r["molecule_id"]
        rows = q_grouped.get(mid)
        if not rows:
            continue
        base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
        cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]
        if not cand_smis:
            continue
        z_nl = compute_neutral_loss_scores(rows, cand_smis, patterns, mol_cache)
        nl_scores_by_mid[mid] = z_nl

    print(f"Computed NL scores for {len(nl_scores_by_mid)} queries in {time.time()-t0:.2f}s.")

    # Sweep lambda_nl
    print("\n" + "=" * 80)
    print(f"{'Lambda_NL':<10} | {'Overall MRR@25':<16} | {'Delta':<10} | {'Class-1 MRR':<14} | {'Class-2 MRR':<14} | {'Rescues (->1)':<14} | {'Damage (1->)'}")
    print("-" * 80)

    for lam in [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.15, 0.20, 0.30]:
        new_preds = []
        for row_idx, r in gt_df.iterrows():
            mid = r["molecule_id"]
            base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
            cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]

            if mid not in nl_scores_by_mid or len(cand_smis) <= 1:
                new_preds.append({"molecule_id": mid, "smiles": base_smis_str})
                continue

            z_nl = nl_scores_by_mid[mid]
            base_scores = np.array([1.0 / (idx + 1) for idx in range(len(cand_smis))], dtype=np.float32)

            # RRF base + bounded NL score
            std_b = float(np.std(base_scores))
            z_b = (base_scores - float(np.mean(base_scores))) / std_b if std_b > 1e-6 else np.zeros_like(base_scores)

            fused = z_b + lam * z_nl

            # Sovereign Match Shield: Protect Rank 1 (pin index 0)
            rel_order = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            reordered_smis = [cand_smis[k] for k in rel_order]
            new_preds.append({"molecule_id": mid, "smiles": ";".join(reordered_smis)})

        v_df = pd.DataFrame(new_preds)
        m = evaluate_submission(gt_df, v_df, baseline_df=base_df)
        delta = m["overall_mrr25"] - base_metrics["overall_mrr25"]
        r_breakdown = m.get("rank_breakdown", {})
        rescues_to_1 = sum(r_breakdown.get(f"{from_r}->1", 0) for from_r in range(2, 26))
        damages_from_1 = sum(r_breakdown.get(f"1->{to_r}", 0) for to_r in range(2, 26))

        print(
            f"{lam:<10.2f} | {m['overall_mrr25']:<16.4f} | {delta:<+10.4f} | "
            f"{m['cohort_class1_mrr25']:<14.4f} | {m['cohort_class2_mrr25']:<14.4f} | "
            f"{rescues_to_1:<14d} | {damages_from_1:d}"
        )


if __name__ == "__main__":
    main()
