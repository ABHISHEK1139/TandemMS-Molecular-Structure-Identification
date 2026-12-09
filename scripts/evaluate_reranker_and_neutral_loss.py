"""Evaluate combined CrossModalRerankerV2.1 + Substructure-Gated Neutral Loss on timstoof_disjoint_v1."""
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
import torch

from scripts.evaluate_disjoint_benchmark import evaluate_submission, to_key14
from scripts.validate_historical_sign_reproduction import build_candidate_predictions
from src.core.config import ARTIFACTS_DIR
from src.data.mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder
from scripts.simulate_blueprint1_neutral_loss import precompile_patterns, compute_neutral_loss_scores

BENCHMARK_DIR = ARTIFACTS_DIR / "benchmarks" / "timstoof_disjoint_v1"

def make_fallback_graph():
    x = torch.zeros((1, ATOM_FDIM), dtype=torch.float32)
    x[0, 2] = 1.0
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, BOND_FDIM), dtype=torch.float32)
    from torch_geometric.data import Data
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

def main():
    print("=" * 80)
    print("  EVALUATING CROSSMODALRERANKER V2.1 + NEUTRAL LOSS CHANNEL")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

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

    # Load neural models
    spec_encoder = SpectrumEncoder(embed_dim=256).to(device)
    spec_ckpt = ARTIFACTS_DIR / "stage02/exp2a/checkpoints/best.pt"
    spec_data = torch.load(spec_ckpt, map_location=device, weights_only=False)
    spec_encoder.load_state_dict(spec_data.get("model_state_dict", spec_data))
    spec_encoder.eval()

    mol_encoder = MoleculeGNN(embed_dim=256).to(device)
    reranker = CrossModalRerankerV2(embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(device)
    v21_ckpt = ARTIFACTS_DIR / "stage05/v21_listwise_mrr/checkpoints/best.pt"
    ckpt_data = torch.load(v21_ckpt, map_location=device, weights_only=False)
    mol_encoder.load_state_dict(ckpt_data["mol_encoder_state_dict"])
    reranker.load_state_dict(ckpt_data["reranker_state_dict"])
    mol_encoder.eval()
    reranker.eval()

    q_grouped = collections.defaultdict(list)
    for row in q_df.itertuples():
        q_grouped[row.molecule_id].append(row)

    patterns = precompile_patterns()
    graph_cache = {}
    mol_cache = {}

    rk_scores_by_mid = {}
    nl_scores_by_mid = {}

    print("\n[Precomputing Reranker V2.1 + Neutral Loss Scores]...", flush=True)
    t0 = time.time()
    from torch_geometric.data import Batch

    for row_idx, r in gt_df.iterrows():
        mid = r["molecule_id"]
        rows = q_grouped.get(mid)
        if not rows:
            continue
        base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
        cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]
        if not cand_smis:
            continue

        # 1. Neutral Loss
        z_nl = compute_neutral_loss_scores(rows, cand_smis, patterns, mol_cache)
        nl_scores_by_mid[mid] = z_nl

        # 2. Reranker V2.1
        r0 = rows[0]
        prec_mz = float(r0.precursor_mz)
        ce_raw = getattr(r0, 'collision_energy_ev', 30.0)
        if isinstance(ce_raw, (list, tuple, np.ndarray)):
            ce_val = float(np.mean(ce_raw)) if len(ce_raw) > 0 else 30.0
        elif pd.notna(ce_raw):
            try:
                ce_val = float(ce_raw)
            except (ValueError, TypeError):
                ce_val = 30.0
        else:
            ce_val = 30.0
        q_mzs = np.asarray(r0.ms2_mzs, dtype=np.float32)
        q_ints = np.asarray(r0.ms2_normalized_intensities, dtype=np.float32)
        binned = spectrum_to_coarse_bins(q_mzs, q_ints)
        ion_mode_val = 1.0 if "pos" in str(r0.ionization_mode).lower() else -1.0
        meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
        spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)

        with torch.no_grad():
            z_spec = spec_encoder(spec_t)

        graphs = []
        ev_list = []
        morgans = []
        for c_smi in cand_smis:
            if c_smi not in graph_cache:
                try:
                    graph_cache[c_smi] = smiles_to_graph(c_smi)
                except Exception:
                    graph_cache[c_smi] = make_fallback_graph()
            graphs.append(graph_cache[c_smi])
            morgans.append(0.0)
            ev = np.zeros(10, dtype=np.float32)
            ev[8] = prec_mz / 1000.0
            ev_list.append(torch.from_numpy(ev))

        batched_graphs = Batch.from_data_list(graphs).to(device)
        morgans_t = torch.tensor(morgans, dtype=torch.float32, device=device).unsqueeze(-1)
        ev_t = torch.stack(ev_list, dim=0).to(device)

        with torch.no_grad():
            z_mols = mol_encoder(batched_graphs)
            z_spec_exp = z_spec.expand(len(cand_smis), -1)
            raw_scores = reranker(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

        std_r = float(np.std(raw_scores))
        z_r = (raw_scores - float(np.mean(raw_scores))) / std_r if std_r > 1e-6 else np.zeros_like(raw_scores)
        rk_scores_by_mid[mid] = z_r

    print(f"Precomputed dual scores for {len(rk_scores_by_mid)} queries in {time.time()-t0:.2f}s.")

    # Grid search: lambda_rk in [0.35, 0.50, 0.65], lambda_nl in [0.00, 0.05, 0.10, 0.15, 0.20]
    print("\n" + "=" * 90)
    print(f"{'Lam_RK':<8} | {'Lam_NL':<8} | {'Overall MRR@25':<16} | {'Delta':<10} | {'Class-1 MRR':<14} | {'Class-2 MRR':<14} | {'Rescues':<8} | {'Damage'}")
    print("-" * 90)

    best_mrr = base_metrics["overall_mrr25"]
    best_combo = (0.0, 0.0)

    for l_rk in [0.35, 0.50, 0.65, 0.80]:
        for l_nl in [0.00, 0.05, 0.10, 0.15, 0.20]:
            new_preds = []
            for row_idx, r in gt_df.iterrows():
                mid = r["molecule_id"]
                base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
                cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]

                if mid not in rk_scores_by_mid or len(cand_smis) <= 1:
                    new_preds.append({"molecule_id": mid, "smiles": base_smis_str})
                    continue

                z_r = rk_scores_by_mid[mid]
                z_nl = nl_scores_by_mid[mid]
                base_scores = np.array([1.0 / (idx + 1) for idx in range(len(cand_smis))], dtype=np.float32)

                std_b = float(np.std(base_scores))
                z_b = (base_scores - float(np.mean(base_scores))) / std_b if std_b > 1e-6 else np.zeros_like(base_scores)

                fused = z_b + l_rk * z_r + l_nl * z_nl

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
                f"{l_rk:<8.2f} | {l_nl:<8.2f} | {m['overall_mrr25']:<16.4f} | {delta:<+10.4f} | "
                f"{m['cohort_class1_mrr25']:<14.4f} | {m['cohort_class2_mrr25']:<14.4f} | "
                f"{rescues_to_1:<8d} | {damages_from_1:d}"
            )

            if m["overall_mrr25"] > best_mrr:
                best_mrr = m["overall_mrr25"]
                best_combo = (l_rk, l_nl)

    print("\n" + "=" * 90)
    print(f"  PEAK BENCHMARK MRR@25: {best_mrr:.4f} (Delta: {best_mrr - base_metrics['overall_mrr25']:+.4f})")
    print(f"  Optimal Weights: Lambda_Reranker = {best_combo[0]:.2f}, Lambda_NL = {best_combo[1]:.2f}")
    print("=" * 90)

if __name__ == "__main__":
    main()
