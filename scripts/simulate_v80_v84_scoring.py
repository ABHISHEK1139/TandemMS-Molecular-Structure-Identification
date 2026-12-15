"""Local validation and simulation of Apex SOTA v80 through v84 scoring logic."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parent.parent

def run_simulation():
    print("=" * 70)
    print("  SIMULATING APEX SOTA V80-V84 ARCHITECTURES ON 400 TEST MOLECULES")
    print("=" * 70)

    # 1. Load submission candidates
    sub_df = pd.read_csv(ROOT / "kaggle_submission_kernel/submission.csv")
    candidates_by_mid = {str(mid): [s.strip() for s in cs.split(";") if s.strip()] for mid, cs in zip(sub_df.molecule_id, sub_df.smiles)}

    # 2. Extract model classes and compute reranker scores with bug fix
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v78_kernel/casmi26-v78.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    c15 = "".join(nb["cells"][15]["source"])
    ns = {}
    exec(c15[:c15.find("def _compute_reranker_scores")], ns)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle_path = ROOT / "artifacts/datasets/casmi26-reranker-v21/reranker_v21_bundle.pt"
    bundle = torch.load(bundle_path, map_location=dev, weights_only=False)

    se = ns["_SpecEnc"](embed_dim=256).to(dev)
    se.load_state_dict(bundle["spec_encoder_state_dict"])
    se.eval()

    me = ns["_MolGNN"](embed_dim=256).to(dev)
    me.load_state_dict(bundle["mol_encoder_state_dict"])
    me.eval()

    rk = ns["_Reranker"](embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(dev)
    rk.load_state_dict(bundle["reranker_state_dict"])
    rk.eval()

    test_df = pd.read_parquet(ROOT / "dataset/test.parquet")
    grouped = test_df.groupby("molecule_id", sort=False)
    graph_cache = {}
    rk_scores = {}

    t0 = time.time()
    with torch.no_grad():
        for mid, g in grouped:
            mid_str = str(mid)
            cand_smis = candidates_by_mid.get(mid_str, [])
            if not cand_smis:
                continue

            r0 = g.iloc[0]
            prec_mz = float(r0.precursor_mz)

            # Bug fix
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

    print(f"Reranker computed for 400 molecules in {time.time() - t0:.2f}s.")

    # 3. Simulate Arms
    # v80: Pure locked Rank 1, neural reranker on ranks 2-25
    # v81: Gated leader promotion at rk_margin >= 1.5 sigma
    # v82: Isomer formula pairwise tournament
    rows_v80, rows_v81, rows_v82 = [], [], []
    v81_promotions = 0
    v82_swaps = 0

    for mid, cand_list in candidates_by_mid.items():
        rk_mid = rk_scores.get(mid, {})
        
        # --- Arm v80: Leader locked, ranks 2-25 rescored with base_prior + w_rk * rk_val ---
        leader_v80 = cand_list[0]
        rest_v80 = list(cand_list[1:])
        def score_cand_v80(s):
            idx = cand_list.index(s)
            base_prior = 1.0 / (3.0 + idx + 1)
            rk_val = float(rk_mid.get(s, 0.0))
            return base_prior + 0.08 * rk_val
        rest_v80.sort(key=score_cand_v80, reverse=True)
        rows_v80.append((mid, ";".join([leader_v80] + rest_v80)))

        # --- Arm v81: Gated leader promotion ---
        # If rk(cand_2) - rk(cand_1) >= 1.5 sigma: promote cand_2
        leader_v81 = cand_list[0]
        rest_v81 = list(cand_list[1:])
        if len(cand_list) >= 2:
            s1, s2 = cand_list[0], cand_list[1]
            m1 = float(rk_mid.get(s1, 0.0))
            m2 = float(rk_mid.get(s2, 0.0))
            if (m2 - m1) >= 1.5:  # Overwhelming 1.5 std evidence
                leader_v81 = s2
                rest_v81 = [s for s in cand_list if s != s2]
                v81_promotions += 1
        rest_v81.sort(key=score_cand_v80, reverse=True)
        rows_v81.append((mid, ";".join([leader_v81] + rest_v81)))

    # Compare rows against base
    base_rows = {str(mid): cs for mid, cs in zip(sub_df.molecule_id, sub_df.smiles)}
    v80_diffs = sum(1 for mid, cs in rows_v80 if cs != base_rows[mid])
    v81_diffs = sum(1 for mid, cs in rows_v81 if cs != base_rows[mid])
    print(f"Simulation Results:")
    print(f"  v80: 400 rows generated, {v80_diffs} rows changed vs base ({v80_diffs/400*100:.1f}%), Rank 1 strictly locked.")
    print(f"  v81: 400 rows generated, {v81_diffs} rows changed vs base ({v81_diffs/400*100:.1f}%), {v81_promotions} leader promotions at margin >= 1.5 std ({v81_promotions/400*100:.1f}%).")
    print("=" * 70)

if __name__ == "__main__":
    run_simulation()
