"""Evaluate Candidate Rankings or Submissions on the Blinded Disjoint timsTOF Benchmark.

Decouples:
1. Stage 1: Catalog-Membership Coverage (C_cat)
2. Stage 2: Mass-Window Retrieval Recall (R_ret | in catalog)
3. Stage 3: In-Pool Candidate Ordering (MRR_ord | retrieved)

Exact Factorization:
Overall MRR@25 = C_cat * R_ret * MRR_ord.

Tracks Class-1 Control vs Class-2 Disjoint cohorts and Rank Movement Diagnostics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')
_TAUT = rdMolStandardize.TautomerEnumerator()
_TAUT.SetMaxTautomers(50)


@lru_cache(maxsize=100000)
def to_key14(smiles: str) -> str:
    """Canonicalize tautomer and extract InChIKey14 (first 14 chars of InChIKey)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return ""
    try:
        m = Chem.MolFromSmiles(smiles.strip())
        if m is None:
            return ""
        try:
            m = _TAUT.Canonicalize(m)
        except Exception:
            pass
        ik = Chem.MolToInchiKey(m)
        return ik[:14] if len(ik) >= 14 else ""
    except Exception:
        return ""


def evaluate_submission(
    ground_truth: pd.DataFrame,
    submission_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None
) -> dict:
    """Compute decoupled 3-stage metrics, cohort metrics, and rank movements."""
    # Ensure ground_truth has required columns
    required_gt = ['molecule_id', 'inchikey14', 'cohort', 'in_catalog', 'retrieved_in_window']
    for col in required_gt:
        if col not in ground_truth.columns:
            raise ValueError(f"ground_truth.parquet missing required column: '{col}'")

    # Map submission molecule_id to candidate SMILES list
    pred_map = dict(zip(submission_df['molecule_id'].astype(str), submission_df['smiles'].astype(str)))

    base_map = None
    if baseline_df is not None:
        base_map = dict(zip(baseline_df['molecule_id'].astype(str), baseline_df['smiles'].astype(str)))

    total_molecules = len(ground_truth)
    reciprocal_ranks = []
    ranks = []
    base_ranks = []

    c1_rr = []
    c2_rr = []

    retrieved_ranks = []

    for _, row in ground_truth.iterrows():
        mid = str(row['molecule_id'])
        tk = str(row['inchikey14'])
        cohort = str(row['cohort'])
        in_cat = bool(row['in_catalog'])
        retrieved = bool(row['retrieved_in_window'])

        # Ground truth rank in submission
        pred_smiles = pred_map.get(mid, "")
        cand_list = [s.strip() for s in pred_smiles.split(';') if s.strip()][:25]

        if not in_cat or not retrieved:
            rk = -1
        else:
            rk = -1
            for rank_idx, s in enumerate(cand_list, 1):
                if to_key14(s) == tk:
                    rk = rank_idx
                    break

        ranks.append(rk)
        rr = 1.0 / rk if (1 <= rk <= 25) else 0.0
        reciprocal_ranks.append(rr)

        if cohort == 'Class1_Control':
            c1_rr.append(rr)
        else:
            c2_rr.append(rr)

        if in_cat and retrieved:
            retrieved_ranks.append(rk)

        # Baseline rank if available
        if base_map is not None:
            if not in_cat or not retrieved:
                b_rk = -1
            else:
                base_smiles = base_map.get(mid, "")
                base_cands = [s.strip() for s in base_smiles.split(';') if s.strip()][:25]
                b_rk = -1
                for rank_idx, s in enumerate(base_cands, 1):
                    if to_key14(s) == tk:
                        b_rk = rank_idx
                        break
            base_ranks.append(b_rk)

    # 1. Three-Stage Orthogonal Factorization
    n_cat = sum(1 for _, r in ground_truth.iterrows() if r['in_catalog'])
    c_cat = n_cat / total_molecules

    n_ret = sum(1 for _, r in ground_truth.iterrows() if r['in_catalog'] and r['retrieved_in_window'])
    r_ret = n_ret / n_cat if n_cat > 0 else 0.0

    ret_rr = [1.0 / rk if (1 <= rk <= 25) else 0.0 for rk in retrieved_ranks]
    mrr_ord = float(np.mean(ret_rr)) if ret_rr else 0.0

    overall_mrr25 = float(np.mean(reciprocal_ranks))

    # 2. Accuracies
    r1_acc = float(np.mean([1 if r == 1 else 0 for r in ranks]))
    r5_acc = float(np.mean([1 if (1 <= r <= 5) else 0 for r in ranks]))
    r25_acc = float(np.mean([1 if (1 <= r <= 25) else 0 for r in ranks]))

    # 3. Cohorts
    c1_mrr = float(np.mean(c1_rr)) if c1_rr else 0.0
    c2_mrr = float(np.mean(c2_rr)) if c2_rr else 0.0

    # 4. Movements vs Baseline
    movements = {
        'rank1_damages': 0,
        'rescues_2to1': 0,
        'rescues_3to1': 0,
        'ranks_2to25_swaps': 0,
        'delta_mrr25': 0.0
    }

    if base_ranks:
        base_rr = [1.0 / rk if (1 <= rk <= 25) else 0.0 for rk in base_ranks]
        base_mrr25 = float(np.mean(base_rr))
        movements['delta_mrr25'] = float(overall_mrr25 - base_mrr25)

        for b_rk, s_rk in zip(base_ranks, ranks):
            if b_rk == 1 and (s_rk != 1):
                movements['rank1_damages'] += 1
            if b_rk == 2 and s_rk == 1:
                movements['rescues_2to1'] += 1
            if b_rk == 3 and s_rk == 1:
                movements['rescues_3to1'] += 1
            if (2 <= b_rk <= 25) and (2 <= s_rk <= 25) and (b_rk != s_rk):
                movements['ranks_2to25_swaps'] += 1

    results = {
        'overall_mrr25': round(overall_mrr25, 4),
        'cohort_class1_mrr25': round(c1_mrr, 4),
        'cohort_class2_mrr25': round(c2_mrr, 4),
        'stage1_catalog_coverage': round(c_cat, 4),
        'stage2_retrieval_recall_given_catalog': round(r_ret, 4),
        'stage3_in_pool_mrr_given_retrieved': round(mrr_ord, 4),
        'rank1_accuracy': round(r1_acc, 4),
        'rank5_accuracy': round(r5_acc, 4),
        'rank25_accuracy': round(r25_acc, 4),
        'rank_movements': movements
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate submission on timstoof_disjoint_v1 benchmark.")
    parser.add_argument('--benchmark', type=str, default="artifacts/benchmarks/timstoof_disjoint_v1",
                        help="Path to benchmark directory")
    parser.add_argument('--submission', type=str, required=True,
                        help="Path to submission.csv")
    parser.add_argument('--baseline', type=str, default=None,
                        help="Optional path to baseline submission.csv")
    parser.add_argument('--out', type=str, default=None,
                        help="Optional path to write metrics JSON")
    args = parser.parse_args()

    bench_dir = Path(args.benchmark)
    gt_path = bench_dir / "ground_truth.parquet"
    if not gt_path.exists():
        raise FileNotFoundError(f"ground_truth.parquet not found in {bench_dir}")

    gt_df = pd.read_parquet(gt_path)
    sub_df = pd.read_csv(args.submission)

    base_df = None
    if args.baseline:
        base_df = pd.read_csv(args.baseline)

    metrics = evaluate_submission(gt_df, sub_df, base_df)

    formatted_json = json.dumps(metrics, indent=2)
    print(formatted_json)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, 'w', encoding='utf-8') as f:
            f.write(formatted_json + '\n')
        print(f"\nSaved evaluation metrics to {out_p}")


if __name__ == '__main__':
    main()
