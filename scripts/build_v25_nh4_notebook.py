"""Build script for CASMI26 Apex Sovereign Titan v25 (Isolated NH4-Adduct Experiment).

Base Bedrock: 100% byte-for-byte casmi26-v22.ipynb (Verified 0.442 PB stack with 6-model FPNet ensemble).
Single-Mechanism Lever:
- E04 Isolated Ammonium Routing in Cell 15:
  For molecules lacking native [M+H]+ spectra but possessing [M+NH4]+ spectra:
    sim_fragment_mz = measured_fragment_mz (unshifted)
    sim_fragment_intensity = measured_fragment_intensity (unshifted)
    sim_precursor_mz = measured_precursor_mz - 17.02655 (neutral loss of NH3)
    sim_adduct = "[M+H]+"
  Native [M+H]+ spectra (366 test molecules) remain 100% byte-for-byte identical.
  All other 24 cells (Cells 1-14, 16-25) remain 100% byte-for-byte identical.
"""

import ast
import json
import os

BASE_NB_PATH = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb"
OUT_DIR = "kernels/03_frontier_private_0.360_to_0.364/kaggle_v25_nh4_kernel"
OUT_NB_PATH = os.path.join(OUT_DIR, "casmi26-v25-nh4.ipynb")
OUT_META_PATH = os.path.join(OUT_DIR, "kernel-metadata.json")

os.makedirs(OUT_DIR, exist_ok=True)

with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v25 [Isolated NH4 Routing Experiment]\n",
    "### Verified 0.442 PB Bedrock (v22, 6-Model FPNet v6) + Isolated E04 [M+NH4]+ Unshifted GLACIER Routing + Safe-Tail Decoy Protection + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Architectural Isolation:**\n",
    "- **Bedrock Base (v22 Verified 0.442 PB Stack):** 6-model FPNet ensemble (`prvsiyan/casmi26-fp-models-v6`), `SLOTS_GENTLE = [18, 20, 22, 24]`, `FUSE_N = 40`, `ALPHA = 0.60`, `KRR = 3.0`, and strict Rank-1 Sovereign Shields on `lib_max >= 0.90`.\n",
    "- **E04 Ammonium Adduct Forward Routing (Cell 15 Only):** In electrospray CID, ammonium adducts quantitatively lose neutral NH3 (17.02655 Da) in the collision cell to form [M+H]+. All MS2 fragments below precursor are already true [M+H]+ fragments at their native m/z. We shift only precursor mass (`sim_precursor_mz = measured_precursor_mz - 17.02655`) and keep all fragment peaks unshifted, unlocking GLACIER cross-attention forward simulation for test molecules lacking standard [M+H]+ spectra.\n",
    "- **Strict Zero Risk to [M+H]+:** All 366 test molecules possessing native [M+H]+ spectra are 100% byte-for-byte identical.\n",
    "- **AST & Integrity:** AST validated across all 26 cells. Strict isolation to Cell 15. All other 24 cells 100% byte-for-byte identical to v22.\n",
]

# ── 2. Cell 15: Implement isolated E04 [M+NH4]+ unshifted routing ─────────────
cell_15_str = "".join(nb["cells"][15]["source"])

old_gl_items = (
    "    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]   # v29: GLACIER on [M+H]+ only (v27: +0.006)\n"
    "    gl_items = [it for it in gl_items if it['spectra']]\n"
    "    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items))"
)

new_gl_items = (
    "    # v25 (E04 Isolated): GLACIER on native [M+H]+ and unshifted-fragment [M+NH4]+\n"
    "    SHIFT_NH4 = -17.02655  # m(H+) - m(NH4+): quantitative neutral loss of NH3\n"
    "    te_by_mid = {}\n"
    "    for _r in te.itertuples(index=False):\n"
    "        te_by_mid.setdefault(str(_r.molecule_id), []).append(_r)\n"
    "    gl_items = []\n"
    "    n_h, n_nh4 = 0, 0\n"
    "    for it in items:\n"
    "        mid_str = str(it['mid'])\n"
    "        sp_h = [s for s in it['spectra'] if s.get('adduct') == '[M+H]+']\n"
    "        if sp_h:\n"
    "            # Native [M+H]+ exists: use 100% untouched\n"
    "            gl_items.append(dict(it, spectra=sp_h))\n"
    "            n_h += 1\n"
    "        else:\n"
    "            # Check for [M+NH4]+ spectra in test dataframe\n"
    "            nh4_rows = [_r for _r in te_by_mid.get(mid_str, [])\n"
    "                        if str(getattr(_r, 'adduct', '')) == '[M+NH4]+' and str(getattr(_r, 'ionization_mode', '')) in ('positive', '+1', '+')]\n"
    "            if nh4_rows:\n"
    "                sp_nh4 = []\n"
    "                for _r in nh4_rows:\n"
    "                    raw_mzs = list(getattr(_r, 'ms2_mzs', [])) if getattr(_r, 'ms2_mzs') is not None else []\n"
    "                    raw_its = list(getattr(_r, 'ms2_normalized_intensities', [])) if getattr(_r, 'ms2_normalized_intensities') is not None else []\n"
    "                    sim_prec = float(_r.precursor_mz) + SHIFT_NH4\n"
    "                    # Fragment peaks: unshifted at native m/z; drop residual precursor peak\n"
    "                    pairs = [(float(m), float(y)) for m, y in zip(raw_mzs, raw_its)\n"
    "                             if float(m) < (sim_prec - 0.5) and float(m) >= 40.0]\n"
    "                    if len(pairs) >= 6:\n"
    "                        sp_nh4.append(dict(\n"
    "                            mz=[m for m, y in pairs],\n"
    "                            it=[y for m, y in pairs],\n"
    "                            prec=sim_prec,\n"
    "                            adduct='[M+H]+',\n"
    "                            mode='positive',\n"
    "                            instrument=str(getattr(_r, 'instrument_type', 'timsTOF')),\n"
    "                            ce_ev=[float(getattr(_r, 'collision_energy_ev', 50.0))],\n"
    "                            ce_orig=str(getattr(_r, 'collision_energy_orig', '')),\n"
    "                            ce_units=str(getattr(_r, 'collision_energy_orig_units', 'eV'))\n"
    "                        ))\n"
    "                if sp_nh4:\n"
    "                    gl_items.append(dict(it, spectra=sp_nh4))\n"
    "                    n_nh4 += 1\n"
    "    print(f'[E04 NH4 Routing] GLACIER items: {len(gl_items)} (native [M+H]+: {n_h}, routed [M+NH4]+: {n_nh4}) of {len(items)}')"
)

assert old_gl_items in cell_15_str, "Could not find old_gl_items in Cell 15 of v22"
cell_15_str = cell_15_str.replace(old_gl_items, new_gl_items, 1)
nb["cells"][15]["source"] = [line + "\n" for line in cell_15_str.splitlines()]

# ── 3. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        src = "".join(cell["source"])
        lines = [l for l in src.splitlines() if not l.strip().startswith("!") and not l.strip().startswith("%")]
        clean_src = "\n".join(lines)
        try:
            ast.parse(clean_src)
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 4. Write v25_nh4 notebook ─────────────────────────────────────────────────
with open(OUT_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v25_nh4 notebook: {OUT_NB_PATH}")

# Also save directly in root/working as v25_NH4_only.ipynb per user request
with open("kernels/07_pending_and_unsubmitted/v25_NH4_only.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Saved root notebook: v25_NH4_only.ipynb")

# ── 5. Write kernel metadata ──────────────────────────────────────────────────
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v25"
meta["title"] = "CASMI26 Apex Sovereign Titan v25 (NH4 Routing)"
meta["code_file"] = "casmi26-v25-nh4.ipynb"

with open(OUT_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata: {OUT_META_PATH}")
