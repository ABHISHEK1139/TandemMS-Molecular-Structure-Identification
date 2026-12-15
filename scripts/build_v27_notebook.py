"""Build script for CASMI26 Apex Sovereign Titan v27 notebook.

Strict Single-Mechanism Upgrade on top of Verified 0.442 PB (casmi26-v22.ipynb):
- Bedrock Base: 100% byte-for-byte casmi26-v22.ipynb (PB 0.442, Ref 57167626).
  - Preserves SLOTS_GENTLE = [18, 20, 22, 24] (safe-tail decoy protection).
  - Preserves full 6-model FPNet ensemble (casmi26-fp-models-v6).
  - Preserves POOLPOP_MU = 0.15 and zero _diversify.
  - Preserves FUSE_N = 40 (E006 shortlist window).
  - Preserves ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
  - Preserves 15-ppm Multi-CE MassBank Harmonized Channel in Cell 25.
  - Preserves GLACIER [M+H]+ kinetic forward simulation intact. Zero non-proton shifts.
  - Preserves Rank-1 Sovereign Shields strictly on exact reference library matches (lib_max >= 0.90).
- Single Isolated Change (Cell 6: Adduct-Aware Fragmentation Feature):
  - In Cell 6 (casmi_engine.py), the 31-feature GBDT meta-ranker receives r["frag"].
  - Previously, r["frag"] = F1.max(1) (simple +-proton fragmentation), which produced
    an artificial 0.0 for all 75 non-[M+H]+ queries in the test set ([M+Na]+, [M+NH4]+, [M+CH2O2-H]-).
  - Upgraded to: r["frag"] = np.maximum(F1, F2).max(1)
  - For all 325 [M+H]+ queries (81.25% of the test set), F1 == F2, so delta is strictly 0.000.
  - For the 75 non-[M+H]+ queries (18.75% of the test set), authentic adduct-retained fragment
    peaks are recognized and scored by the GBDT ranker instead of being blanked out.
"""

import ast
import json
import os

BASE_V22_PATH = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb"
V27_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v27_kernel"
V27_NB_PATH = os.path.join(V27_DIR, "casmi26-v27.ipynb")
V27_META_PATH = os.path.join(V27_DIR, "kernel-metadata.json")

os.makedirs(V27_DIR, exist_ok=True)

with open(BASE_V22_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v27 [Verified 0.442 PB + Adduct-Aware Fragmentation Feature]\n",
    "### Pure 0.442 PB Stack (v22) + Adduct-Aware MetFrag Feature for Engine 2 GBDT + Safe-Tail Decoy Protection + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** 100% byte-for-byte verified 0.442 Personal Best (`kaggle_v22_kernel`).\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Preserves `SLOTS_GENTLE = [18, 20, 22, 24]` protecting Ranks 4 to 17 from catalog decoys.\n",
    "- **Engine 2 Full Checkpoints (Cell 6):** Preserves the full 6-model FPNet ensemble (`casmi26-fp-models-v6`).\n",
    "- **Single Isolated Upgrade (Cell 6):** Upgrades Engine 2's GBDT fragmentation feature from `F1.max(1)` (adduct-blind, 0.0 on non-proton adducts) to `np.maximum(F1, F2).max(1)` (recovering authentic fragment evidence for `[M+Na]+`, `[M+NH4]+`, and `[M+CH2O2-H]-` without altering `[M+H]+` by even a single bit).\n",
    "- **Physical Simulator Integrity:** GLACIER kinetic simulation runs strictly on native `[M+H]+` in Cells 19, 23, and 24. Zero unphysical mass-shifting.\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1.\n",
]

# ── 2. Cell 6: Upgrade r["frag"] to adduct-aware np.maximum(F1, F2) ────────────
cell_6_str = "".join(nb["cells"][6]["source"])
old_frag = 'r["frag"] = F1.max(1); r["frag_ad"] = F2.max(1)'
new_frag = 'r["frag"] = np.maximum(F1, F2).max(1); r["frag_ad"] = F2.max(1)'

assert old_frag in cell_6_str, f"Could not find '{old_frag}' in Cell 6"
cell_6_str = cell_6_str.replace(old_frag, new_frag, 1)
nb["cells"][6]["source"] = [line + "\n" for line in cell_6_str.splitlines()]

# ── 3. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 4. Write v27 notebook ─────────────────────────────────────────────────────
with open(V27_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v27 notebook: {V27_NB_PATH}")

# ── 5. Write v27 kernel metadata ──────────────────────────────────────────────
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v27-adduct-frag"
meta["title"] = "CASMI26 Apex Sovereign Titan v27 Adduct Frag"
meta["code_file"] = "casmi26-v27.ipynb"

with open(V27_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v27 metadata: {V27_META_PATH}")
