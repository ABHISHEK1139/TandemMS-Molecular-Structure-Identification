"""Build script for CASMI26 Apex Sovereign Titan v24 notebook.

Strict Single-Mechanism Upgrade: E007 GLACIER [M+Na]+ Proton-Frame Normalization.
- Bedrock Base: 100% byte-for-byte casmi26-v22.ipynb (6-model FPNet ensemble + v20 safe-tail).
  - Keeps SLOTS_GENTLE = [18, 20, 22, 24] (safe-tail decoy protection).
  - Keeps 6-model FPNet ensemble (prvsiyan/casmi26-fp-models-v6).
  - Keeps Engine 2 analog search on I["all"] unconditioned (zero feature shift).
  - Keeps POOLPOP_MU = 0.15 and zero _diversify.
  - Keeps FUSE_N = 40 (E006 shortlist window).
  - Keeps ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
  - Keeps Rank-1 Sovereign Shields strictly on exact reference library matches (lib_max >= 0.90).
- Single Isolated Change (Cell 15):
  - In Cell 15 (GLACIER input preparation):
    Extends GLACIER cross-attention forward simulation to test molecules that lack [M+H]+
    spectra but possess [M+Na]+ spectra, shifting them into the proton frame (-21.98194 Da).
    Molecules with [M+H]+ remain 100% byte-for-byte identical.
"""

import ast
import json
import os

BASE_NB_PATH = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb"
V24_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v24_kernel"
V24_NB_PATH = os.path.join(V24_DIR, "casmi26-v24.ipynb")
V24_META_PATH = os.path.join(V24_DIR, "kernel-metadata.json")

os.makedirs(V24_DIR, exist_ok=True)

with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v24 [E007 GLACIER Na-Adduct Normalization]\n",
    "### Pure 0.442 PB Stack + 6-Model FPNet (v6) + E007 GLACIER [M+Na]+ Proton-Frame Normalization + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** 100% byte-for-byte casmi26-v22.ipynb (6-model FPNet ensemble + v20 safe-tail PB).\n",
    "- **E007 GLACIER Extension (Cell 15):** GLACIER forward simulation requires [M+H]+. Molecules whose only covered spectra are [M+Na]+ receive zero GLACIER simulation under standard pipelines. E007 normalizes [M+Na]+ spectra into the proton frame (-21.98194 Da), extending learned physical cross-attention forward simulation to sodiated natural products.\n",
    "- **Fail-Open Isolation Guarantee:** Molecules possessing [M+H]+ spectra are 100% byte-for-byte identical. Normalization is strictly applied only to molecules lacking [M+H]+.\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Preserves `SLOTS_GENTLE = [18, 20, 22, 24]` protecting Ranks 4 to 17 from catalog decoys.\n",
    "- **Engine 2 Ensemble (Cell 6):** Preserves complete 6-model ensemble (`prvsiyan/casmi26-fp-models-v6`).\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1.\n",
]

# ── 2. Cell 15: Extend GLACIER to [M+Na]+ via proton frame ────────────────────
cell_15_str = "".join(nb["cells"][15]["source"])

old_gl_items = (
    "    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)\n"
    "    gl_items = [it for it in gl_items if it['spectra']]\n"
    "    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))"
)

new_gl_items = (
    "    # v24 (E007): GLACIER on [M+H]+ and [M+Na]+ normalized to proton frame\n"
    "    SHIFT_NA = -21.98194  # mass(H+) - mass(Na+)\n"
    "    gl_items = []\n"
    "    n_h, n_na = 0, 0\n"
    "    for it in items:\n"
    "        sp_h = [s for s in it['spectra'] if s.get('adduct') == '[M+H]+']\n"
    "        if sp_h:\n"
    "            gl_items.append(dict(it, spectra=sp_h))\n"
    "            n_h += 1\n"
    "        else:\n"
    "            # Fallback to [M+Na]+ mapped to proton frame ONLY if no [M+H]+ spectrum exists\n"
    "            sp_na = []\n"
    "            for s in it['spectra']:\n"
    "                if s.get('adduct') == '[M+Na]+':\n"
    "                    mzs = [float(m) + SHIFT_NA for m in s.get('mz', []) if (float(m) + SHIFT_NA) >= 40.0]\n"
    "                    its = [float(y) for m, y in zip(s.get('mz', []), s.get('it', [])) if (float(m) + SHIFT_NA) >= 40.0]\n"
    "                    if len(mzs) >= 8:\n"
    "                        sp_na.append(dict(s, mz=mzs, it=its, prec=float(s['prec']) + SHIFT_NA, adduct='[M+H]+'))\n"
    "            if sp_na:\n"
    "                gl_items.append(dict(it, spectra=sp_na))\n"
    "                n_na += 1\n"
    "    print(f'[E007] GLACIER items: {len(gl_items)} (proton {n_h}, sodiated-normalized {n_na}) of {len(items)}')"
)

assert old_gl_items in cell_15_str, "Could not find old_gl_items in Cell 15"
cell_15_str = cell_15_str.replace(old_gl_items, new_gl_items, 1)

nb["cells"][15]["source"] = [line + "\n" for line in cell_15_str.splitlines()]

# ── 3. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 4. Write v24 notebook ─────────────────────────────────────────────────────
with open(V24_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v24 notebook: {V24_NB_PATH}")

# ── 5. Write v24 kernel metadata ──────────────────────────────────────────────
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v24"
meta["title"] = "CASMI26 Apex Sovereign Titan v24"
meta["code_file"] = "casmi26-v24.ipynb"

with open(V24_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v24 metadata: {V24_META_PATH}")
