import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# 1. Load Cell 10 and Cell 15 from v67
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v67_kernel/casmi26-v67-5gate-leader-promotion.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Cell 10 execution
c10_src = ''.join(nb['cells'][10]['source'])
loc = {}
exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + c10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
exec(exec_code, loc)

decision = loc['_post']
d_loc = {}
exec(decision, d_loc)
decision = d_loc['decision']

# Cell 15 execution
c15_src = ''.join(nb['cells'][15]['source'])
c15_loc = {
    'ROOT': Path("."),
    'INPUT': Path("."),
    'SAMPLE_IDS': ['m_promoted']
}
exec(c15_src.split('# ---- run')[0], c15_loc)
pxm_merge = c15_loc['pxm_merge']

# Define test candidates
c1 = 'CC(O)C(=O)O'   # Lactic acid
c2 = 'OCCC(=O)O'   # 3-HP (same formula C3H6O3)
# valid SMILES for the remaining
c_rest = ['C' * i for i in range(1, 24)]
control = [c1, c2] + c_rest

listed = pd.DataFrame({
    'smiles': control,
    'neural_ok': [True] * len(control),
    'processed': [True] * len(control),
    'neural_score': [0.1] * len(control),
    'library_max': [0.0] * len(control),
})
listed.loc[listed['smiles'] == c2, 'neural_score'] = 0.95
listed.loc[listed['smiles'] == control[2], 'neural_score'] = 0.80
listed.loc[listed['smiles'] == c1, 'neural_score'] = 0.40

class MockFrag:
    BASELINE_CFG = {}
    def score_molecule(self, spec, cands, cfg=None, cache=None):
        res = []
        for s in cands:
            if s == c1:
                res.append(0.20)
            elif s == c2:
                res.append(0.35)
            else:
                res.append(0.10)
        return res

query = pd.DataFrame({
    'ms2_mzs': [[100.0, 150.0, 200.0, 250.0, 300.0]],
    'ms2_normalized_intensities': [[1.0, 0.8, 0.6, 0.4, 0.2]],
    'collision_energy_ev': [30.0],
    'adduct': ['[M+H]+'],
    'ionization_mode': ['positive']
})
query = pd.concat([query, query], ignore_index=True)

# Step 1: Cell 10 runs decision()
cache = {}
res_c10, diag = decision('m_promoted', control, listed, None, query, {}, MockFrag(), cache, allow_tail=False, allow_top=True)
print("Cell 10 decision:")
print("  top1_changed:", diag.get('top1_changed'))
print("  res_c10[0]:", res_c10[0])

# Step 2: Frames passed to Cell 15 pxm_merge
physical_df = pd.DataFrame({'molecule_id': ['m_promoted'], 'smiles': [';'.join(res_c10)]})
v2_df = pd.DataFrame({'molecule_id': ['m_promoted'], 'smiles': [';'.join(control)]})
custom_df = pd.DataFrame({'molecule_id': ['m_promoted'], 'smiles': [';'.join(control)]})

merged_tuples, counts = pxm_merge(physical_df, v2_df, custom_df,
                                  lib_hits=set(),
                                  lib_max_by_mid={'m_promoted': 0.0})

print("Cell 15 pxm_merge:")
print("  leader_moves:", counts['leader_moves'])
print("  moved_ids:", counts['moved_ids'])
final_c15_leader = merged_tuples[0][1][0]
print("  Final Rank 1 in Cell 15:", final_c15_leader)

assert counts['leader_moves'] == 1, "Leader move must be registered in Cell 15!"
assert final_c15_leader == c2, "c2 must remain at Rank 1 in Cell 15!"
assert 'm_promoted' in counts['moved_ids']

print("\nEND-TO-END 5-GATE CELL 10 -> CELL 15 PIPELINE VERIFICATION PASSED!")
