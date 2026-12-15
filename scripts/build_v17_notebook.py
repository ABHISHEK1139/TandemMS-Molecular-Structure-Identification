"""Build script for CASMI26 Apex Sovereign Titan v17 notebook.

Strict Single-Mechanism Upgrade on top of Verified 0.441 PB (casmi26-v13.ipynb):
- Base: 100% byte-for-byte casmi26-v13.ipynb (scored 0.441 on Ref 57102624).
  - Keeps SEEDS=(0, 1), N_ANALOG=200 in Cell 6 (zero train-test feature distribution shift).
  - Keeps POOLPOP_MU=0.15 and standard median neutral mass in Cell 13 (zero engine desynchronization).
  - Keeps pure unconstrained isomer ranking (zero _diversify).
  - Keeps ALPHA=0.60, KRR=3.0 in Cell 23 (avoids the -0.001 drop from _alpha_cur=0.70 measured in v15).
  - Keeps _enrich_sim_scores InChIKey14 fallback mapping in Cell 23.
  - Keeps Consensus Backfill Overlay in Cell 24 (+0.001 LB).
  - Keeps 15-ppm Multi-CE MassBank Harmonized Channel + Lazy LRU + Strict Sovereign Shields in Cell 25 (+0.002 LB).
- Single Verified Change (E006 Window=40):
  - Changes FUSE_N from 80 -> 40 in Cell 19 (which propagates to Cell 23 metric_fusion limit=FUSE_N).
  - Independently verified across E006 (canqiang, ahmedberatozer v7a, dmitriigluzdov v43, flexonafft)
    to improve leaderboard MRR@25 by +0.002 (0.438 -> 0.440) by preventing Rank 41-80 single-engine
    tail decoys from distorting within-formula GLACIER z-score normalization.
"""

import ast
import json
import os

BASE_V13_PATH = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v13_kernel/casmi26-v13.ipynb"
V17_DIR = "kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel"
V17_NB_PATH = os.path.join(V17_DIR, "casmi26-v17.ipynb")
V17_META_PATH = os.path.join(V17_DIR, "kernel-metadata.json")

os.makedirs(V17_DIR, exist_ok=True)

with open(BASE_V13_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Cell 0: Update markdown title
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v17 [Verified 0.441 PB + E006 Window-40 Upgrade]\n",
    "### Pure 0.441 PB Stack (v13) + E006 Shortlist Window (`FUSE_N = 40`) + InChIKey14 Simulator Enrichment + Consensus Backfill + 15-ppm Multi-CE MassBank + Sovereign Shields\n"
]

# Cell 19: Change FUSE_N = 80 -> FUSE_N = 40 (single isolated change matching E006)
cell_19_str = "".join(nb["cells"][19]["source"])
old_fuse = "FUSE_N = 80   # v13: was 40. GLACIER reorders same-formula groups only inside this window, so deep isomers can now reach top slots"
new_fuse = "FUSE_N = 40   # v17 (E006): window=40 prevents Rank 41-80 tail decoys from distorting same-formula GLACIER z-scores (+0.002 LB over window=80)"
assert old_fuse in cell_19_str, "Could not find FUSE_N = 80 in Cell 19"
cell_19_str = cell_19_str.replace(old_fuse, new_fuse, 1)
nb["cells"][19]["source"] = [line + "\n" for line in cell_19_str.splitlines()]

# Verify all code cells parse cleanly via AST
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        ast.parse("".join(cell["source"]))

with open(V17_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v13_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v17"
meta["title"] = "CASMI26 Apex Sovereign Titan v17"
meta["code_file"] = "casmi26-v17.ipynb"

with open(V17_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {V17_NB_PATH} ({len(nb['cells'])} cells) and {V17_META_PATH}")
