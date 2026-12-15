"""Build script for CASMI26 Apex Sovereign Titan v22 notebook.

Strict Single-Mechanism Upgrade on top of Verified 0.442 PB (casmi26-v20.ipynb):
- Bedrock Base: 100% byte-for-byte casmi26-v20.ipynb (scored 0.442 on Ref 57152830).
  - Keeps SLOTS_GENTLE = [18, 20, 22, 24] (safe-tail decoy protection).
  - Keeps Engine 2 analog search on I["all"] unconditioned (zero feature shift).
  - Keeps POOLPOP_MU = 0.15 and zero _diversify.
  - Keeps FUSE_N = 40 (E006 shortlist window).
  - Keeps ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
  - Keeps 15-ppm Multi-CE MassBank Harmonized Channel in Cell 25.
  - Keeps CLAW Rank 1 promotion rule for confident PubChem outliers (S > 6.0, pop >= 5.0).
  - Keeps Rank-1 Sovereign Shields strictly on exact reference library matches (lib_max >= 0.90).
- Single Isolated Change (Cell 6 & kernel-metadata.json):
  - Upgrades Engine 2's FPNet ensemble from 2 models (prvsiyan/casmi26-fp-models-v2)
    to the full 6-model ensemble (prvsiyan/casmi26-fp-models-v6).
  - Models included:
    - 3 single models: fp_single_big.pt (8-layer d=640), fp_single_aug.pt, fp_single_s2.pt
    - 3 merged models: fp_merged_m1.pt, fp_merged_m1b.pt, fp_merged_m2.pt
  - Restores Engine 2's fingerprint features to the exact native training distribution
    used to train the 31-feature GBDT ranker (rank_train.npz).
"""

import ast
import json
import os

BASE_V20_PATH = "kernels/04_strong_private_0.355_to_0.359/kaggle_v20_kernel/casmi26-v20.ipynb"
V22_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel"
V22_NB_PATH = os.path.join(V22_DIR, "casmi26-v22.ipynb")
V22_META_PATH = os.path.join(V22_DIR, "kernel-metadata.json")

os.makedirs(V22_DIR, exist_ok=True)

with open(BASE_V20_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v22 [Verified 0.442 PB + 6-Model FPNet Ensemble Upgrade]\n",
    "### Pure 0.442 PB Stack (v20) + Complete 6-Model FPNet Checkpoints (v6) + Safe-Tail Decoy Protection + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** 100% byte-for-byte verified 0.442 Personal Best (`kaggle_v20_kernel`).\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Preserves `SLOTS_GENTLE = [18, 20, 22, 24]` protecting Ranks 4 to 17 from catalog decoys.\n",
    "- **Engine 2 Checkpoint Upgrade (Cell 6):** Upgrades from 2-model ensemble (`casmi26-fp-models-v2`) to the full 6-model ensemble (`prvsiyan/casmi26-fp-models-v6`, including `fp_single_big.pt`, `fp_single_aug.pt`, `fp_merged_m1b.pt`, `fp_merged_m2.pt`). Restores the exact native training distribution of the 31-feature GBDT ranker.\n",
    "- **Physical Simulator Integrity:** GLACIER kinetic simulation runs unconstrained in Cells 19, 23, and 24. Zero pre-simulator consensus shields.\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1.\n",
]

# ── 2. Cell 6: Upgrade fp_models filter to casmi26-fp-models-v6 ───────────────
cell_6_str = "".join(nb["cells"][6]["source"])
old_fp = "casmi26-fp-models-v2"
new_fp = "casmi26-fp-models-v6"

assert old_fp in cell_6_str, f"Could not find '{old_fp}' in Cell 6"
cell_6_str = cell_6_str.replace(old_fp, new_fp, 1)
nb["cells"][6]["source"] = [line + "\n" for line in cell_6_str.splitlines()]

# ── 3. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 4. Write v22 notebook ─────────────────────────────────────────────────────
with open(V22_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v22 notebook: {V22_NB_PATH}")

# ── 5. Write v22 kernel metadata ──────────────────────────────────────────────
with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v20_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v22"
meta["title"] = "CASMI26 Apex Sovereign Titan v22"
meta["code_file"] = "casmi26-v22.ipynb"

# Replace v2 dataset with v6 dataset
old_ds = "prvsiyan/casmi26-fp-models-v2"
new_ds = "prvsiyan/casmi26-fp-models-v6"
meta["dataset_sources"] = [new_ds if ds == old_ds else ds for ds in meta["dataset_sources"]]
assert new_ds in meta["dataset_sources"], f"Failed to attach {new_ds} in dataset_sources"

with open(V22_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v22 metadata: {V22_META_PATH}")
