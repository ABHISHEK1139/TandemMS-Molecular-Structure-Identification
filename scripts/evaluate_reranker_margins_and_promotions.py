"""Evaluate CrossModalRerankerV2.1 margins and leader promotion policies on the 400 test molecules."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parent.parent

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev}")

    # 1. Load bundle
    bundle_path = ROOT / "artifacts/datasets/casmi26-reranker-v21/reranker_v21_bundle.pt"
    bundle = torch.load(bundle_path, map_location=dev, weights_only=False)

    # 2. Extract models from v78 notebook
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v78_kernel/casmi26-v78.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    c15 = "".join(nb["cells"][15]["source"])
    ns = {}
    exec(c15[:c15.find("def _compute_reranker_scores")], ns)

    se = ns["_SpecEnc"](embed_dim=256).to(dev)
    se.load_state_dict(bundle["spec_encoder_state_dict"])
    se.eval()

    me = ns["_MolGNN"](embed_dim=256).to(dev)
    me.load_state_dict(bundle["mol_encoder_state_dict"])
    me.eval()

    rk = ns["_Reranker"](embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(dev)
    rk.load_state_dict(bundle["reranker_state_dict"])
    rk.eval()

    # 3. Load candidates
    sub_df = pd.read_csv(ROOT / "kaggle_submission_kernel/submission.csv")
    candidates_by_mid = {str(mid): [s.strip() for s in cs.split(";") if s.strip()] for mid, cs in zip(sub_df.molecule_id, sub_df.smiles)}

    # 4. Compute reranker scores for all 400 test molecules
    test_df = pd.read_parquet(ROOT / "dataset/test.parquet")
    grouped = test_df.groupby("molecule_id", sort=False)
    graph_cache = {}
    rk_scores = {}

    with torch.no_grad():
        for mid, g in grouped:
            mid_str = str(mid)
            cand_smis = candidates_by_mid.get(mid_str, [])
            if not cand_smis:
                continue

            r0 = g.iloc[0]
            prec_mz = float(r0.precursor_mz)

            ce_raw = r0.collision_energy_ev
            if isinstance(ce_raw, (list, np.ndarray)):
                ce_val = float(ce_raw[0]) if len(ce_raw) > 0 else 30.0
            elif pd.notna(ce_raw):
                try:
                    ce_val = float(ce_raw)
                except Exception:
                    ce_val = 30.0
            else:
                ce_val = 30.0

            q_mzs = np.asarray(r0.ms2_mzs, dtype=np.float32)
            q_ints = np.asarray(r0.ms2_normalized_intensities, dtype=np.float32)

            binned = np.zeros(1480, dtype=np.float32)
            for mz_v, int_v in zip(q_mzs, q_ints):
                idx = int(round(mz_v))
                if 0 <= idx < 1480:
                    if int_v > binned[idx]:
                        binned[idx] = int_v

            ion_mode_val = 1.0 if "pos" in str(getattr(r0, "ionization_mode", "positive")).lower() else -1.0
            meta_vec = np.array([prec_mz / 1000.0, ion_mode_val, ce_val / 100.0], dtype=np.float32)
            spec_t = torch.from_numpy(np.concatenate([binned, meta_vec])).unsqueeze(0).to(dev)
            z_spec = se(spec_t)

            graphs, ev_list = [], []
            for s in cand_smis:
                if s not in graph_cache:
                    graph_cache[s] = ns["_fast_smiles_to_graph"](s)
                graphs.append(graph_cache[s])
                ev = np.zeros(10, dtype=np.float32)
                ev[8] = prec_mz / 1000.0
                ev_list.append(torch.from_numpy(ev))

            x_list, ei_list, ea_list, b_list = [], [], [], []
            total_nodes = 0
            for c_idx, gr in enumerate(graphs):
                n_nodes = gr.x.size(0)
                x_list.append(gr.x)
                if gr.edge_index.size(1) > 0:
                    ei_list.append(gr.edge_index + total_nodes)
                    ea_list.append(gr.edge_attr)
                b_list.append(torch.full((n_nodes,), c_idx, dtype=torch.long))
                total_nodes += n_nodes

            bx = torch.cat(x_list, dim=0).to(dev)
            bei = torch.cat(ei_list, dim=1).to(dev) if ei_list else torch.empty((2, 0), dtype=torch.long, device=dev)
            bea = torch.cat(ea_list, dim=0).to(dev) if ea_list else torch.empty((0, 10), dtype=torch.float32, device=dev)
            bb = torch.cat(b_list, dim=0).to(dev)

            z_mols = me(bx, bei, bea, bb)
            z_spec_exp = z_spec.expand(len(cand_smis), -1)
            morgans_t = torch.zeros(len(cand_smis), 1, device=dev)
            ev_t = torch.stack(ev_list, dim=0).to(dev)

            raw_scores = rk(z_spec_exp, z_mols, morgans_t, ev_t).cpu().numpy()
            std_s = float(np.std(raw_scores))
            z_s = (raw_scores - float(np.mean(raw_scores))) / std_s if std_s > 1e-6 else np.zeros_like(raw_scores)
            rk_scores[mid_str] = dict(zip(cand_smis, z_s))

    print(f"Reranker scores ready for {len(rk_scores)} molecules.")

    # 5. Analyze margin and promotion opportunities
    # For each molecule: compare rk_score of rank 1 vs rank 2
    margins_2_vs_1 = []
    promotions_at_threshold = {}
    for threshold in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
        promotions_at_threshold[threshold] = 0

    for mid, cand_map in rk_scores.items():
        cands = list(cand_map.keys())
        if len(cands) < 2:
            continue
        s1 = cand_map[cands[0]]  # Rank 1 score
        s2 = cand_map[cands[1]]  # Rank 2 score
        margin = s2 - s1
        margins_2_vs_1.append(margin)
        for t in promotions_at_threshold:
            if margin >= t:
                promotions_at_threshold[t] += 1

    margins_2_vs_1 = np.array(margins_2_vs_1)
    print("Rank 2 vs Rank 1 Reranker Margin distribution:")
    print(f"  Mean: {np.mean(margins_2_vs_1):.3f}, Median: {np.median(margins_2_vs_1):.3f}, Std: {np.std(margins_2_vs_1):.3f}")
    print(f"  Min: {np.min(margins_2_vs_1):.3f}, Max: {np.max(margins_2_vs_1):.3f}")
    print("Promotions (Rank 2 > Rank 1) across 400 molecules:")
    for t, count in promotions_at_threshold.items():
        print(f"  Threshold >= {t:3.1f} std: {count:3d} molecules ({count/400*100:4.1f}%)")

if __name__ == "__main__":
    main()
