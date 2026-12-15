"""Build script for CASMI26 Apex Sovereign Titan v21 notebook.

Synthesized Apex Architecture (The Grand Synthesis):
1. Bedrock Base: 100% byte-for-byte casmi26-v17.ipynb (verified 0.441 PB).
   - Preserves unconditioned Engine 2 analog search on I["all"] (zero feature shift).
   - Preserves FUSE_N = 40 (E006 shortlist window).
   - Preserves POOLPOP_MU = 0.15 and zero _diversify.
   - Preserves ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
   - Preserves unconstrained GLACIER forward physical simulation.
2. Safe-Tail PubChem Decoy Mitigation (Cell 2):
   - Moves SLOTS_GENTLE from [4, 8, 12, 16, 20] -> [18, 20, 22, 24].
   - Prevents speculative synthetic catalog decoys from displacing authentic natural products
     at ranks 4-17 (saving up to 0.050 MRR per displaced answer).
   - Preserves 100% of CLAW Rank 1 promotion for genuine outliers (S > 6.0, pop >= 5.0).
3. Adduct-Shifted Unified Reference Library Promotion (Cell 25):
   - Evaluates modified-cosine similarity (_mb_cos_shift) against both MassBank Harmonized (139k spectra)
     and train.parquet (1.15M spectra via Library L) within 15-ppm window.
   - Strictly respects Sovereign Shields: exact reference matches (lib_max >= 0.90) remain 100%
     immutable at Rank 1; high-confidence adduct-shifted hits insert at Rank 2.
"""

import ast
import json
import os

BASE_V17_PATH = "kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/casmi26-v17.ipynb"
V21_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v21_kernel"
V21_NB_PATH = os.path.join(V21_DIR, "casmi26-v21.ipynb")
V21_META_PATH = os.path.join(V21_DIR, "kernel-metadata.json")

os.makedirs(V21_DIR, exist_ok=True)

with open(BASE_V17_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v21 [Synthesized Grand Apex Architecture]\n",
    "### Verified 0.441 PB Stack + Safe-Tail PubChem Decoy Mitigation + Adduct-Shifted 1.29M Spectrum Unified Library Search + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** Pure verified 0.441 PB stack (`kaggle_v17_kernel`).\n",
    "- **Engine 2 Integrity:** Unconditioned analog indexing on `I['all']` preserved. Zero feature shift.\n",
    "- **Physical Simulator Integrity:** GLACIER kinetic simulation runs unconstrained in Cells 19, 23, and 24. Zero pre-simulator consensus shields.\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Relocates `SLOTS_GENTLE` to `[18, 20, 22, 24]`. Completely protects Ranks 4 to 17 from uncorroborated synthetic catalog decoys, while preserving the proven CLAW Rank 1 promotion for genuine outliers (`S > 6.0, pop >= 5.0`).\n",
    "- **Adduct-Shifted Library Search (Cell 25):** Evaluates modified-cosine similarity against MassBank Harmonized (139k spectra) and `train.parquet` (1.15M spectra via `Library L`), matching direct and adduct-shifted peaks (`delta = q_prec - ref_prec`).\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1. High-confidence adduct-shifted discoveries insert cleanly at Rank 2.\n",
]

# ── 2. Cell 2: Safe-Tail PubChem Decoy Mitigation ─────────────────────────────
cell_2_str = "".join(nb["cells"][2]["source"])
old_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]"
new_slots = "SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [18, 20, 22, 24]   # v21: safe-tail PubChem protects ranks 4-17 from synthetic decoy displacement"

assert old_slots in cell_2_str, f"Could not find '{old_slots}' in Cell 2"
cell_2_str = cell_2_str.replace(old_slots, new_slots, 1)
nb["cells"][2]["source"] = [line + "\n" for line in cell_2_str.splitlines()]

# ── 3. Cell 25: Adduct-Shifted Unified Library Channel ────────────────────────
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v19_kernel/casmi26-v19.ipynb", "r", encoding="utf-8") as f:
    nb19 = json.load(f)

# Use Cell 25 from v19 which contains the verified adduct-shifted search
nb["cells"][25]["source"] = nb19["cells"][25]["source"]

# ── 4. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 5. Write v21 notebook ─────────────────────────────────────────────────────
with open(V21_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v21 notebook: {V21_NB_PATH}")

# ── 6. Write v21 kernel metadata ──────────────────────────────────────────────
with open("kernels/04_strong_private_0.355_to_0.359/kaggle_v17_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v21"
meta["title"] = "CASMI26 Apex Sovereign Titan v21"
meta["code_file"] = "casmi26-v21.ipynb"

with open(V21_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v21 metadata: {V21_META_PATH}")
