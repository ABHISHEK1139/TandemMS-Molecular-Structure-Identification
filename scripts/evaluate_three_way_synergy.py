"""Evaluate 3-way synergy: CrossModalRerankerV2.1 + Substructure Neutral Loss + Top-12 Same-Formula Tournament."""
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
from scripts.simulate_blueprint4_tournament import get_simple_fragments, match_peaks_to_frags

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
    print("  SIMULATION: THREE-WAY FRONTIER SYNERGY ON TIMSTOOF_DISJOINT_V1")
    print("  (Reranker V2.1 + Substructure Neutral Loss + Same-Formula Tournament)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    frag_cache = {}

    rk_scores_by_mid = {}
    nl_scores_by_mid = {}

    from torch_geometric.data import Batch

    print("\n[Precomputing features]...", flush=True)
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

        r0 = rows[0]
        prec_mz = float(r0.precursor_mz)
        ce_val = float(r0.collision_energy_ev) if np.isfinite(r0.collision_energy_ev) else 30.0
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

    print(f"Precomputed features in {time.time()-t0:.2f}s.")

    # Sweep tournament weight w_tourn on top of Reranker + NL
    print("\n" + "=" * 95)
    print(f"{'Lam_RK':<8} | {'Lam_NL':<8} | {'Tourn_W':<8} | {'Overall MRR@25':<16} | {'Delta':<10} | {'Class-1 MRR':<14} | {'Class-2 MRR':<14}")
    print("-" * 95)

    l_rk = 0.50
    l_nl = 0.15

    for w_tourn in [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]:
        new_preds = []
        for row_idx, r in gt_df.iterrows():
            mid = r["molecule_id"]
            rows = q_grouped.get(mid)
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

            # Apply Tournament on top 12
            if w_tourn > 0.0 and rows:
                observed_peaks = []
                for q_r in rows:
                    q_mzs = np.asarray(q_r.ms2_mzs, dtype=np.float32)
                    q_ints = np.asarray(q_r.ms2_normalized_intensities, dtype=np.float32)
                    for mz, inten in zip(q_mzs, q_ints):
                        if inten > 0.02:
                            observed_peaks.append((mz, inten))

                top_n = min(12, len(cand_smis))
                tourn_scores = np.zeros(len(cand_smis), dtype=np.float32)
                for idx in range(1, top_n):  # strictly ranks 2-12
                    s = cand_smis[idx]
                    if s not in mol_cache:
                        try:
                            mol_cache[s] = Chem.MolFromSmiles(s)
                        except Exception:
                            mol_cache[s] = None
                    if s not in frag_cache:
                        frag_cache[s] = get_simple_fragments(mol_cache[s])
                    frags = frag_cache[s]
                    tourn_scores[idx] = match_peaks_to_frags(observed_peaks, frags)

                std_t = float(np.std(tourn_scores[1:top_n])) if top_n > 2 else 0.0
                if std_t > 1e-5:
                    z_t = (tourn_scores - float(np.mean(tourn_scores[1:top_n]))) / std_t
                else:
                    z_t = np.zeros_like(tourn_scores)

                fused = fused + w_tourn * z_t

            # Pin rank 1 (Sovereign Match Shield)
            rel_order = [0] + list(1 + np.argsort(-fused[1:], kind="mergesort"))
            reordered_smis = [cand_smis[k] for k in rel_order]
            new_preds.append({"molecule_id": mid, "smiles": ";".join(reordered_smis)})

        v_df = pd.DataFrame(new_preds)
        m = evaluate_submission(gt_df, v_df, baseline_df=base_df)
        delta = m["overall_mrr25"] - base_metrics["overall_mrr25"]
        print(f"{l_rk:<8.2f} | {l_nl:<8.2f} | {w_tourn:<8.2f} | {m['overall_mrr25']:<16.4f} | {delta:<+10.4f} | {m['cohort_class1_mrr25']:<14.4f} | {m['cohort_class2_mrr25']:<14.4f}")

    print("=" * 95)

if __name__ == "__main__":
    main()
