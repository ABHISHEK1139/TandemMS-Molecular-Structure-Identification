import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path('c:/Users/ak612/OneDrive/Desktop/kaggle chemistry')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# We will load the output of train_and_evaluate_c0_jestr.py and my audit_bcd_results
# Oh wait, train_and_evaluate_c0_jestr.py didn't save its query_eval_data to disk!
# Let me just run train_and_evaluate_c0_jestr.py but replace C0 with CFM1.1

script_content = open(ROOT / "scripts/train_and_evaluate_c0_jestr.py", "r").read()

# Replace C0 logic with C-FM1.1 logic
replacement = """
            # Inject C-FM1.1 here
            q_idx_cfm = q_id_map.get(str(q["query_id"]))
            if q_idx_cfm is not None:
                q_emb = q_embs[q_idx_cfm]
                with torch.no_grad():
                    q_t = torch.tensor(q_emb, dtype=torch.float32).to(DEVICE).unsqueeze(0)
                    z_s = F.normalize(model.spec_proj(q_t), p=2, dim=-1).cpu().numpy()[0]
                pool_cfm_indices = [c_ik_map.get(str(ik), -1) for ik in pool_iks]
                s_cfm1 = np.zeros(n_cands, dtype=np.float32) - 999.0
                for i_loc, c_idx_cfm in enumerate(pool_cfm_indices):
                    if c_idx_cfm >= 0:
                        s_cfm1[i_loc] = np.dot(c_proj[c_idx_cfm], z_s)
            else:
                s_cfm1 = np.zeros(n_cands, dtype=np.float32) - 999.0
            
            s_c0_raw = s_cfm1
            z_c0 = s_cfm1
"""

script_content = script_content.replace(
    '            z_spec_q = z_c0_s[q_idx]\n            z_pool_mols = _z(c0_mol_proj(c0_mol_encoder(p_graphs)))\n            s_c0_raw = z_pool_mols @ z_spec_q\n            z_c0 = _z(s_c0_raw)',
    replacement
)

prefix = """
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scripts.c_fm1_evaluate import MSAlign
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
q_embs = np.load(ROOT / 'artifacts/fm1/q_embs.npy')
q_ids = np.load(ROOT / 'artifacts/fm1/q_ids.npy', allow_pickle=True)
c_embs = np.load(ROOT / 'artifacts/fm1/c_embs.npy')
c_iks_fm = np.load(ROOT / 'artifacts/fm1/c_iks.npy', allow_pickle=True)
q_id_map = {str(qid): i for i, qid in enumerate(q_ids)}
c_ik_map = {str(ik): i for i, ik in enumerate(c_iks_fm)}
model = MSAlign().to(DEVICE)
model.load_state_dict(torch.load(ROOT / 'artifacts/fm1/fm1_b_weights.pt', map_location=DEVICE))
model.eval()
c_embs_tensor = torch.tensor(c_embs, dtype=torch.float32).to(DEVICE)
with torch.no_grad():
    c_proj = F.normalize(model.mol_proj(c_embs_tensor), p=2, dim=-1).cpu().numpy()
"""

# Find def evaluate_c0 and put the prefix before it
script_content = script_content.replace('def evaluate_c0', prefix + '\ndef evaluate_c0')

# Also rename the print outputs
script_content = script_content.replace('Pure C0 JESTR Compatibility', 'C-FM1.1 Standalone')
script_content = script_content.replace('p_C0_pure', 'p_cfm1')
script_content = script_content.replace('sc_pure_c0', 'sc_cfm1')

# Add Audit C and D dumping
dump_code = """
    print("\\n--- AUDIT C: Layer C Metrics ---")
    layer_c_data = [d for d in query_eval_data if d["layer"] == "Layer C"]
    print(f"Total Layer C Queries: {len(layer_c_data)}")
    
    # Calculate exact ranks for V20 and C-FM1
    v20_ranks = []
    cfm1_ranks = []
    
    for d in layer_c_data:
        tp = d["true_pos"]
        q_idx = d["query_idx"]
        sc_v20 = p_V20[q_idx]
        sc_cfm1 = p_cfm1[q_idx]
        
        if tp < 0:
            v20_ranks.append(9999)
            cfm1_ranks.append(9999)
        else:
            v20_ranks.append(int(np.sum(sc_v20 > sc_v20[tp])) + 1)
            cfm1_ranks.append(int(np.sum(sc_cfm1 > sc_cfm1[tp])) + 1)
            
    v20_mrr = np.mean([1.0/r if r <= 5000 else 0 for r in v20_ranks])
    cfm1_mrr = np.mean([1.0/r if r <= 5000 else 0 for r in cfm1_ranks])
    
    print(f"V20 MRR: {v20_mrr:.4f} | C-FM1.1 MRR: {cfm1_mrr:.4f}")
    print(f"V20 Hit@1: {np.mean([1 for r in v20_ranks if r == 1]):.4f} | C-FM1.1 Hit@1: {np.mean([1 for r in cfm1_ranks if r == 1]):.4f}")
    print(f"V20 Hit@5: {np.mean([1 for r in v20_ranks if r <= 5]):.4f} | C-FM1.1 Hit@5: {np.mean([1 for r in cfm1_ranks if r <= 5]):.4f}")
    print(f"V20 Hit@25: {np.mean([1 for r in v20_ranks if r <= 25]):.4f} | C-FM1.1 Hit@25: {np.mean([1 for r in cfm1_ranks if r <= 25]):.4f}")
    
    rank1_preserved = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 1 and r_c == 1)
    rank2_to_1 = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 2 and r_c == 1)
    rank25_to_top25 = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 25 and r_c <= 25)
    rank_degradation = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_c > r_v)
    
    print(f"Rank 1 Preserved (Both Rank 1): {rank1_preserved}")
    print(f"Rank 2 -> Rank 1 (Rescued): {rank2_to_1}")
    print(f"Rank >25 -> Top 25: {rank25_to_top25}")
    print(f"Rank Degradation (C-FM1 < V20): {rank_degradation}")
    
    print("\\n--- AUDIT D: Complementarity ---")
    # For all V20 errors
    v20_wrong = sum(1 for r in v20_ranks if r > 1 and r < 9999)
    v20_wrong_cfm1_correct = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 1 and r_c == 1)
    both_wrong = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v > 1 and r_c > 1 and r_v < 9999)
    v20_correct_cfm1_damages = sum(1 for r_v, r_c in zip(v20_ranks, cfm1_ranks) if r_v == 1 and r_c > 1)
    
    print(f"V20 wrong -> C-FM1 correct (Rescues): {v20_wrong_cfm1_correct}")
    print(f"V20 wrong -> both wrong (Failures): {both_wrong}")
    print(f"V20 correct -> C-FM1 damages (Cost): {v20_correct_cfm1_damages}")
    
    print(f"Net Rescue = {v20_wrong_cfm1_correct - v20_correct_cfm1_damages}")
    
    # Let's save a summary parquet for specific diagnosis
    diag_records = []
    for d in query_eval_data:
        tp = d["true_pos"]
        q_idx = d["query_idx"]
        if tp < 0: continue
        r_v = int(np.sum(p_V20[q_idx] > p_V20[q_idx][tp])) + 1
        r_c = int(np.sum(p_cfm1[q_idx] > p_cfm1[q_idx][tp])) + 1
        diag_records.append({
            "query_id": d["query_id"], "layer": d["layer"], "dataset": d["dataset"],
            "v20_rank": r_v, "cfm1_rank": r_c,
            "is_fpnet_35": d["is_fpnet_35"], "is_metfrag_64": d["is_metfrag_64"]
        })
    pd.DataFrame(diag_records).to_parquet(ROOT / "artifacts/fm1/audit_cd_detailed.parquet")
    
"""

script_content = script_content.replace('print("=" * 135 + "\\n")', 'print("=" * 135 + "\\n")' + dump_code)
# skip main execution
script_content = script_content.replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    evaluate_c0(None, None, None, None, None)\n    sys.exit(0)')

with open(ROOT / "scripts/c_fm1_1_audit_d.py", "w") as f:
    f.write(script_content)
