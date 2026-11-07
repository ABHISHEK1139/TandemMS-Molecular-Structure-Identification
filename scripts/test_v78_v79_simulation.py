"""Test exact V78 and V79 scoring mechanisms on timstoof_disjoint_v1 benchmark."""
import collections
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from torch_geometric.data import Batch, Data

from scripts.evaluate_disjoint_benchmark import evaluate_submission
from scripts.validate_historical_sign_reproduction import build_candidate_predictions
from src.core.config import ARTIFACTS_DIR
from src.data.spectrum_dataset import spectrum_to_coarse_bins
from src.models.molecule_encoder import MoleculeGNN
from src.models.reranker_v2 import CrossModalRerankerV2
from src.models.spectrum_encoder import SpectrumEncoder
from scripts.simulate_blueprint1_neutral_loss import precompile_patterns, compute_neutral_loss_scores
from scripts.simulate_blueprint4_tournament import get_simple_fragments, match_peaks_to_frags

BENCHMARK_DIR = ARTIFACTS_DIR / "benchmarks" / "timstoof_disjoint_v1"

def make_fallback_graph():
    x = torch.zeros((1, 41), dtype=torch.float32)
    x[0, 2] = 1.0
    return Data(x=x, edge_index=torch.empty((2, 0), dtype=torch.long), edge_attr=torch.empty((0, 10), dtype=torch.float32))

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running simulation on device: {device}")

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

    # Load bundle
    bundle_path = ARTIFACTS_DIR / "datasets" / "casmi26-reranker-v21" / "reranker_v21_bundle.pt"
    bundle = torch.load(bundle_path, map_location=device, weights_only=False)

    spec_encoder = SpectrumEncoder(embed_dim=256).to(device)
    spec_encoder.load_state_dict(bundle['spec_encoder_state_dict'])
    spec_encoder.eval()

    mol_encoder = MoleculeGNN(embed_dim=256).to(device)
    mol_encoder.load_state_dict(bundle['mol_encoder_state_dict'])
    mol_encoder.eval()

    reranker = CrossModalRerankerV2(embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(device)
    reranker.load_state_dict(bundle['reranker_state_dict'])
    reranker.eval()

    q_grouped = collections.defaultdict(list)
    for row in q_df.itertuples():
        q_grouped[row.molecule_id].append(row)

    from src.data.mol_graph import smiles_to_graph
    patterns = precompile_patterns()
    graph_cache = {}
    mol_cache = {}
    frag_cache = {}

    rk_scores_by_mid = {}
    nl_scores_by_mid = {}
    frag_scores_by_mid = {}

    print("Precomputing neural, neutral loss, and fragment scores...", flush=True)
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

        # 1. Neutral loss
        z_nl = compute_neutral_loss_scores(rows, cand_smis, patterns, mol_cache)
        nl_scores_by_mid[str(mid)] = dict(zip(cand_smis, z_nl))

        # 2. Reranker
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
        rk_scores_by_mid[str(mid)] = dict(zip(cand_smis, z_r))

        # 3. Frag score on ranks 2-12
        observed_peaks = []
        for q_r in rows:
            qm = np.asarray(q_r.ms2_mzs, dtype=np.float32)
            qi = np.asarray(q_r.ms2_normalized_intensities, dtype=np.float32)
            for mz_val, inten in zip(qm, qi):
                if inten > 0.02:
                    observed_peaks.append((mz_val, inten))

        top_n = min(12, len(cand_smis))
        raw_frag = np.zeros(len(cand_smis), dtype=np.float32)
        for idx in range(1, top_n):
            s = cand_smis[idx]
            if s not in mol_cache:
                try:
                    mol_cache[s] = Chem.MolFromSmiles(s)
                except Exception:
                    mol_cache[s] = None
            if s not in frag_cache:
                frag_cache[s] = get_simple_fragments(mol_cache[s])
            frags = frag_cache[s]
            raw_frag[idx] = match_peaks_to_frags(observed_peaks, frags)

        std_f = float(np.std(raw_frag[1:top_n])) if top_n > 2 else 0.0
        z_f = (raw_frag - float(np.mean(raw_frag[1:top_n]))) / std_f if std_f > 1e-5 else np.zeros_like(raw_frag)
        frag_scores_by_mid[str(mid)] = dict(zip(cand_smis, z_f))

    print(f"Precomputed features in {time.time()-t0:.2f}s.")

    # Sweep settings
    test_configs = [
        ("V78 (Pure Reranker V2.1)", 0.50, 0.00, 0.00),
        ("V78b (Reranker V2.1 lam=0.35)", 0.35, 0.00, 0.00),
        ("V79 (Three-Way Synergy 0.50/0.15/0.15)", 0.50, 0.15, 0.15),
        ("V79b (Three-Way Synergy 0.35/0.10/0.10)", 0.35, 0.10, 0.10),
    ]

    print("\n" + "=" * 105)
    print(f"{'Config':<40} | {'Overall MRR':<14} | {'Delta':<10} | {'Class-1':<10} | {'Class-2':<10} | {'Damage (1->)'}")
    print("-" * 105)

    for name, w_rk, w_nl, w_frag in test_configs:
        new_preds = []
        for row_idx, r in gt_df.iterrows():
            mid = r["molecule_id"]
            mid_str = str(mid)
            base_smis_str = base_df[base_df["molecule_id"] == mid]["smiles"].iloc[0]
            cand_smis = [s.strip() for s in base_smis_str.split(";") if s.strip()]

            if len(cand_smis) <= 1:
                new_preds.append({"molecule_id": mid, "smiles": base_smis_str})
                continue

            leader = cand_smis[0]
            rest = cand_smis[1:]

            rk_map = rk_scores_by_mid.get(mid_str, {})
            nl_map = nl_scores_by_mid.get(mid_str, {})
            frag_map = frag_scores_by_mid.get(mid_str, {})

            base_scores = np.array([1.0 / (idx + 1) for idx in range(len(cand_smis))], dtype=np.float32)
            std_b = float(np.std(base_scores))
            z_b = (base_scores - float(np.mean(base_scores))) / std_b if std_b > 1e-6 else np.zeros_like(base_scores)
            z_b_map = dict(zip(cand_smis, z_b))

            def score_cand(s):
                b_val = float(z_b_map.get(s, 0.0))
                rk_val = float(rk_map.get(s, 0.0))
                nl_val = float(nl_map.get(s, 0.0))
                frag_val = float(frag_map.get(s, 0.0))
                return b_val + w_rk * rk_val + w_nl * nl_val + w_frag * frag_val

            rest_sorted = sorted(rest, key=score_cand, reverse=True)
            final_smis = [leader] + rest_sorted
            new_preds.append({"molecule_id": mid, "smiles": ";".join(final_smis)})

        pred_df = pd.DataFrame(new_preds)
        m = evaluate_submission(gt_df, pred_df, baseline_df=base_df)
        delta = m['overall_mrr25'] - base_metrics['overall_mrr25']
        r_breakdown = m.get("rank_breakdown", {})
        damages = sum(r_breakdown.get(f"1->{to_r}", 0) for to_r in range(2, 26))
        print(f"{name:<40} | {m['overall_mrr25']:<14.4f} | {delta:<+10.4f} | {m['cohort_class1_mrr25']:<10.4f} | {m['cohort_class2_mrr25']:<10.4f} | {damages}")

    print("=" * 105)

if __name__ == "__main__":
    main()
