"""Test and verify the bug fix for CrossModalRerankerV2.1 execution on all 400 test molecules."""
import ast
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

def test_fixed_reranker_end_to_end():
    # 1. Extract Cell 15 code from casmi26-v78.ipynb
    nb_path = ROOT / "kernels/05_baseline_private_0.290_to_0.354/kaggle_v78_kernel" / "casmi26-v78.ipynb"
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    c15 = "".join(nb["cells"][15]["source"])

    # 2. Extract model classes and helper functions
    ns = {}
    code_part = c15[:c15.find("def _compute_reranker_scores")]
    exec(code_part, ns)

    bundle_path = ROOT / "artifacts" / "datasets" / "casmi26-reranker-v21" / "reranker_v21_bundle.pt"
    assert bundle_path.is_file()
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {dev}")

    se = ns["_SpecEnc"](embed_dim=256).to(dev)
    se.load_state_dict(bundle["spec_encoder_state_dict"])
    se.eval()

    me = ns["_MolGNN"](embed_dim=256).to(dev)
    me.load_state_dict(bundle["mol_encoder_state_dict"])
    me.eval()

    rk = ns["_Reranker"](embed_dim=256, evidence_dim=10, hidden_dim=256, dropout=0.10).to(dev)
    rk.load_state_dict(bundle["reranker_state_dict"])
    rk.eval()

    # 3. Load candidates from submission.csv
    sub_df = pd.read_csv(ROOT / "kaggle_submission_kernel" / "submission.csv")
    candidates_by_mid = {str(mid): [s.strip() for s in cs.split(";") if s.strip()] for mid, cs in zip(sub_df.molecule_id, sub_df.smiles)}

    # 4. Load test.parquet
    test_df = pd.read_parquet(ROOT / "dataset" / "test.parquet")
    grouped = test_df.groupby("molecule_id", sort=False)
    graph_cache = {}
    scores_by_mid = {}

    start_t = time.time()
    t0 = time.time()

    with torch.no_grad():
        for i, (mid, g) in enumerate(grouped):
            mid_str = str(mid)
            cand_smis = candidates_by_mid.get(mid_str, [])
            if not cand_smis:
                continue

            r0 = g.iloc[0]
            prec_mz = float(r0.precursor_mz)

            # --- THE CRITICAL BUG FIX ---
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

            graphs = []
            ev_list = []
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
            if std_s > 1e-6:
                z_s = (raw_scores - float(np.mean(raw_scores))) / std_s
            else:
                z_s = np.zeros_like(raw_scores)

            scores_by_mid[mid_str] = dict(zip(cand_smis, z_s))

            if (i + 1) % 50 == 0:
                print(f"Processed {i+1}/400 molecules in {time.time() - t0:.1f}s")

    elapsed = time.time() - start_t
    print(f"SUCCESS: Completed reranking on {len(scores_by_mid)}/400 molecules in {elapsed:.1f}s!")
    assert len(scores_by_mid) == 400, f"Expected 400 scored molecules, got {len(scores_by_mid)}"
    # Check that scores have meaningful non-zero standard deviations
    all_stds = [np.std(list(v.values())) for v in scores_by_mid.values()]
    assert np.mean(all_stds) > 0.5, f"Expected mean std > 0.5, got {np.mean(all_stds)}"
    print(f"Mean score std across molecules: {np.mean(all_stds):.3f}")

if __name__ == "__main__":
    test_fixed_reranker_end_to_end()
