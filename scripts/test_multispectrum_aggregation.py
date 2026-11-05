"""Test multi-spectrum evidence aggregation for CrossModalRerankerV2.1 on timstoof_disjoint_v1."""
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
import torch

from scripts.evaluate_disjoint_benchmark import evaluate_submission
from scripts.validate_historical_sign_reproduction import build_candidate_predictions
from src.core.config import ARTIFACTS_DIR
from src.data.mol_graph import ATOM_FDIM, BOND_FDIM, smiles_to_graph
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder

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
    print("  TESTING MULTI-SPECTRUM AGGREGATION ON TIMSTOOF_DISJOINT_V1")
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

    print(f"Loaded {len(gt_df)} ground truth queries and {len(q_df)} spectra across molecules.")
    spectra_counts = [len(rows) for rows in q_grouped.values()]
    print(f"Spectra per molecule: min={min(spectra_counts)}, mean={np.mean(spectra_counts):.2f}, max={max(spectra_counts)}")

    graph_cache = {}

    # Define aggregation strategies:
    # 'first': only rows[0]
    # 'mean_embed': mean of z_spec across all rows of the molecule
    # 'mean_score': score candidates against each spectrum and average the scores
    strategies = ['first', 'mean_embed', 'mean_score']
    results = {}

    for strat in strategies:
        t0 = time.time()
        new_preds = []

        for row_idx, r in gt_df.iterrows():
            mid = r["molecule_id"]
            rows = q_grouped.get(mid)
            base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
            cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]

            if not rows or not cand_smis:
                new_preds.append({"molecule_id": mid, "smiles": base_smis_str})
                continue

            # Precompute candidate graphs
            graphs = []
            ev_list = []
            prec_mz = float(rows[0].precursor_mz)

            for c_smi in cand_smis:
                if c_smi not in graph_cache:
                    try:
                        graph_cache[c_smi] = smiles_to_graph(c_smi)
                    except Exception:
                        graph_cache[c_smi] = make_fallback_graph()
                graphs.append(graph_cache[c_smi])
                ev = np.zeros(10, dtype=np.float32)
                ev[8] = prec_mz / 1000.0
                ev_list.append(torch.from_numpy(ev))

            from torch_geometric.data import Batch
            batched_graphs = Batch.from_data_list(graphs).to(device)
            morgans_t = torch.zeros(len(cand_smis), 1, device=device)
            ev_t = torch.stack(ev_list, dim=0).to(device)

            with torch.no_grad():
                z_mols = mol_encoder(batched_graphs)

                if strat == 'first':
                    r0 = rows[0]
                    ce_val = float(r0.collision_energy_ev) if np.isfinite(r0.collision_energy_ev) else 30.0
                    binned = spectrum_to_coarse_bins(np.asarray(r0.ms2_mzs, dtype=np.float32), np.asarray(r0.ms2_normalized_intensities, dtype=np.float32))
                    ion_mode_val = 1.0 if "pos" in str(r0.ionization_mode).lower() else -1.0
                    meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
                    spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)
                    z_spec = spec_encoder(spec_t)
                    z_spec_exp = z_spec.expand(len(cand_smis), -1)
                    scores = reranker(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

                elif strat == 'mean_embed':
                    z_specs = []
                    for r0 in rows:
                        ce_val = float(r0.collision_energy_ev) if np.isfinite(r0.collision_energy_ev) else 30.0
                        binned = spectrum_to_coarse_bins(np.asarray(r0.ms2_mzs, dtype=np.float32), np.asarray(r0.ms2_normalized_intensities, dtype=np.float32))
                        ion_mode_val = 1.0 if "pos" in str(r0.ionization_mode).lower() else -1.0
                        meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
                        spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)
                        z_specs.append(spec_encoder(spec_t))
                    z_spec_mean = torch.stack(z_specs).mean(dim=0)
                    z_spec_mean = torch.nn.functional.normalize(z_spec_mean, p=2, dim=-1)
                    z_spec_exp = z_spec_mean.expand(len(cand_smis), -1)
                    scores = reranker(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()

                elif strat == 'mean_score':
                    all_scores = []
                    for r0 in rows:
                        ce_val = float(r0.collision_energy_ev) if np.isfinite(r0.collision_energy_ev) else 30.0
                        binned = spectrum_to_coarse_bins(np.asarray(r0.ms2_mzs, dtype=np.float32), np.asarray(r0.ms2_normalized_intensities, dtype=np.float32))
                        ion_mode_val = 1.0 if "pos" in str(r0.ionization_mode).lower() else -1.0
                        meta = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
                        spec_t = torch.from_numpy(np.concatenate([binned, meta])).unsqueeze(0).to(device)
                        z_spec = spec_encoder(spec_t)
                        z_spec_exp = z_spec.expand(len(cand_smis), -1)
                        s_vec = reranker(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()
                        all_scores.append(s_vec)
                    scores = np.mean(all_scores, axis=0)

            # Standardize & fuse with lambda = 0.50
            base_scores = np.array([1.0 / (idx + 1) for idx in range(len(cand_smis))], dtype=np.float32)
            std_b = float(np.std(base_scores))
            std_r = float(np.std(scores))
            z_b = (base_scores - float(np.mean(base_scores))) / std_b if std_b > 1e-6 else np.zeros_like(base_scores)
            z_r = (scores - float(np.mean(scores))) / std_r if std_r > 1e-6 else np.zeros_like(scores)

            fused = z_b + 0.50 * z_r
            rel_order = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            reordered_smis = [cand_smis[k] for k in rel_order]
            new_preds.append({"molecule_id": mid, "smiles": ";".join(reordered_smis)})

        v_df = pd.DataFrame(new_preds)
        m = evaluate_submission(gt_df, v_df, baseline_df=base_df)
        delta = m["overall_mrr25"] - base_metrics["overall_mrr25"]
        results[strat] = m

        print(f"Strategy: {strat:<12} | MRR@25: {m['overall_mrr25']:.4f} ({delta:+.4f}) | "
              f"Class-1: {m['cohort_class1_mrr25']:.4f} | Class-2: {m['cohort_class2_mrr25']:.4f} | Elapsed: {time.time()-t0:.1f}s")

    print("\n" + "=" * 80)
    print("  MULTI-SPECTRUM AGGREGATION COMPARISON COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
