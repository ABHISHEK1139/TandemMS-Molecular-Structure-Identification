"""Test Blueprint 4: Top-12 Same-Formula Pairwise Diagnostic Tournament on timstoof_disjoint_v1."""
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

def get_simple_fragments(mol):
    """Generate in-silico single bond cleavage fragments with mass."""
    if mol is None:
        return []
    frags = []
    # Neutral molecule mass
    mw = rdMolDescriptors.CalcExactMolWt(mol)
    frags.append(mw)
    
    # Simple single cuts
    for bond in mol.GetBonds():
        if bond.IsInRing():
            continue
        try:
            broken = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
            pieces = Chem.GetMolFrags(broken, asMols=True)
            for p in pieces:
                if p.GetNumAtoms() >= 2:
                    frags.append(rdMolDescriptors.CalcExactMolWt(p))
        except Exception:
            pass
    return sorted(list(set(round(m, 3) for m in frags)))

def match_peaks_to_frags(observed_peaks, frag_masses, tol_ppm=15.0):
    """Compute score of observed peaks matching fragment masses."""
    score = 0.0
    for mz_obs, inten in observed_peaks:
        # Check if mz matches any fragment ion ([M+H]+ -> mz = frag + 1.007276)
        # or neutral fragment loss: prec - mz = frag
        for fm in frag_masses:
            # direct ion match
            err_ion = abs(mz_obs - (fm + 1.007276)) / (fm + 1.007276) * 1e6
            if err_ion <= tol_ppm:
                score += np.sqrt(inten) * np.exp(-0.5 * (err_ion / 5.0)**2)
                break
    return score

def main():
    print("=" * 80)
    print("  SIMULATION: BLUEPRINT 4 TOP-12 SAME-FORMULA PAIRWISE TOURNAMENT")
    print("=" * 80)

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

    q_grouped = collections.defaultdict(list)
    for row in q_df.itertuples():
        q_grouped[row.molecule_id].append(row)

    mol_cache = {}
    frag_cache = {}

    print("\n[Running Tournament on Same-Formula Clusters]...", flush=True)
    t0 = time.time()

    for margin_thresh in [0.02, 0.05, 0.08, 0.12, 0.20]:
        new_preds = []
        clusters_rescored = 0
        swaps_done = 0

        for row_idx, r in gt_df.iterrows():
            mid = r["molecule_id"]
            rows = q_grouped.get(mid)
            base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
            cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]

            if not rows or len(cand_smis) <= 2:
                new_preds.append({"molecule_id": mid, "smiles": base_smis_str})
                continue

            # Extract observed peaks
            observed_peaks = []
            for q_r in rows:
                q_mzs = np.asarray(q_r.ms2_mzs, dtype=np.float32)
                q_ints = np.asarray(q_r.ms2_normalized_intensities, dtype=np.float32)
                for mz, inten in zip(q_mzs, q_ints):
                    if inten > 0.02:
                        observed_peaks.append((mz, inten))

            # Group candidates in top 12 by formula
            top_n = min(12, len(cand_smis))
            formula_groups = collections.defaultdict(list)

            for idx in range(top_n):
                s = cand_smis[idx]
                if s not in mol_cache:
                    try:
                        mol_cache[s] = Chem.MolFromSmiles(s)
                    except Exception:
                        mol_cache[s] = None
                mol = mol_cache[s]
                formula = rdMolDescriptors.CalcMolFormula(mol) if mol else f"UNK_{idx}"
                formula_groups[formula].append(idx)

            reordered = list(cand_smis)

            # Evaluate each formula group with >= 2 candidates
            for formula, indices in formula_groups.items():
                if len(indices) < 2 or formula.startswith("UNK"):
                    continue
                # Do NOT touch rank 0 if Class-1 / protected
                slots = [idx for idx in indices if idx > 0]  # strictly ranks 2-12
                if len(slots) < 2:
                    continue

                clusters_rescored += 1
                # Tournament among slots
                scores = []
                for slot in slots:
                    s = cand_smis[slot]
                    if s not in frag_cache:
                        frag_cache[s] = get_simple_fragments(mol_cache[s])
                    frags = frag_cache[s]
                    sc = match_peaks_to_frags(observed_peaks, frags)
                    scores.append(sc)

                # Rank by score
                ranked_order = sorted(range(len(slots)), key=lambda k: -scores[k])
                sorted_slots = [slots[k] for k in ranked_order]
                if sorted_slots != slots:
                    swaps_done += 1
                    for orig_slot, new_s_idx in zip(slots, sorted_slots):
                        reordered[orig_slot] = cand_smis[new_s_idx]

            new_preds.append({"molecule_id": mid, "smiles": ";".join(reordered)})

        v_df = pd.DataFrame(new_preds)
        m = evaluate_submission(gt_df, v_df, baseline_df=base_df)
        delta = m["overall_mrr25"] - base_metrics["overall_mrr25"]
        print(f"Margin {margin_thresh:.2f} | MRR@25: {m['overall_mrr25']:.4f} (Delta: {delta:+.4f}) | Swaps: {swaps_done} in {clusters_rescored} clusters")

    print(f"\nExecution finished in {time.time()-t0:.2f}s.")

if __name__ == "__main__":
    main()
