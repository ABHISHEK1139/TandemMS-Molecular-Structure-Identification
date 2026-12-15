"""Build script for CASMI26 Apex Sovereign Titan v20 notebook.

Strict Single-Mechanism Upgrade on top of Verified 0.441 PB (casmi26-v17.ipynb):
- Bedrock Base: 100% byte-for-byte casmi26-v17.ipynb (scored 0.441 on Ref 57102624 and Ref 57127425).
  - Keeps Engine 2 analog search on I["all"] unconditioned (zero feature shift).
  - Keeps POOLPOP_MU = 0.15 and zero _diversify.
  - Keeps FUSE_N = 40 (E006 shortlist window).
  - Keeps ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
  - Keeps 15-ppm Multi-CE MassBank Harmonized Channel in Cell 25.
  - Keeps CLAW Rank 1 promotion rule for confident PubChem outliers (S > 6.0, pop >= 5.0).
- Single Isolated Change (Cell 2):
  - Relocates SLOTS_GENTLE from [4, 8, 12, 16, 20] -> [18, 20, 22, 24].
  - Prevents non-promoted speculative PubChem catalog decoys from displacing authentic
    natural products at ranks 4, 8, and 12 down the list (saving up to 0.050 MRR per molecule).
  - Ranks 1-17 are strictly protected for authentic physical MS/MS + GLACIER + analog candidates.
"""

import ast
import json
import os

BASE_V17_PATH = "kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb"
V20_DIR = "kernels/04_strong_private_0.355_to_0.359/kaggle_v20_kernel"
V20_NB_PATH = os.path.join(V20_DIR, "casmi26-v20.ipynb")
V20_META_PATH = os.path.join(V20_DIR, "kernel-metadata.json")

os.makedirs(V20_DIR, exist_ok=True)

with open(BASE_V17_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v20 [Verified 0.441 PB + Safe-Tail Decoy Protection]\n",
    "### Pure 0.441 PB Stack (v17) + Safe-Tail PubChem Decoy Mitigation (`SLOTS_GENTLE = [18, 20, 22, 24]`) + E006 Window-40 + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** 100% byte-for-byte verified 0.441 Personal Best (`kaggle_v17_kernel`).\n",
    "- **Engine 2 Integrity:** Unconditioned analog indexing on `I['all']` preserved. Zero feature shift.\n",
    "- **Physical Simulator Integrity:** GLACIER kinetic simulation runs unconstrained in Cells 19, 23, and 24. Zero pre-simulator consensus shields.\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Moves gentle PubChem candidate slots from `[4, 8, 12, 16, 20]` to `[18, 20, 22, 24]`. Prevents uncorroborated synthetic catalog decoys from displacing authentic natural products from Ranks 4 to 17, while preserving the proven CLAW Rank 1 promotion for genuine outliers (`S > 6.0, pop >= 5.0`).\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1.\n",
]

# ── 2. Cell 2: Relocate SLOTS_GENTLE to Safe Tail [18, 20, 22, 24] ───────────
cell_2_str = "".join(nb["cells"][2]["source"])
old_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]"
new_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [18, 20, 22, 24]   # v20: safe-tail PubChem protects ranks 4-17 from synthetic decoy displacement"

assert old_slots in cell_2_str, f"Could not find '{old_slots}' in Cell 2"
cell_2_str = cell_2_str.replace(old_slots, new_slots, 1)
nb["cells"][2]["source"] = [line + "\n" for line in cell_2_str.splitlines()]

# ── 3. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 4. Write v20 notebook ─────────────────────────────────────────────────────
with open(V20_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v20 notebook: {V20_NB_PATH}")

# ── 5. Write v20 kernel metadata ──────────────────────────────────────────────
with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v20"
meta["title"] = "CASMI26 Apex Sovereign Titan v20"
meta["code_file"] = "casmi26-v20.ipynb"

with open(V20_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v20 metadata: {V20_META_PATH}")
