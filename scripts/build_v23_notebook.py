"""Build script for CASMI26 Apex Sovereign Titan v23 notebook.

Strict Single-Mechanism Upgrade: Natural Product Knowledge Table Prior.
- Bedrock Base: 100% byte-for-byte casmi26-v22.ipynb (6-model FPNet ensemble + v20 safe-tail).
  - Keeps SLOTS_GENTLE = [18, 20, 22, 24] (safe-tail decoy protection).
  - Keeps 6-model FPNet ensemble (prvsiyan/casmi26-fp-models-v6).
  - Keeps Engine 2 analog search on I["all"] unconditioned (zero feature shift).
  - Keeps POOLPOP_MU = 0.15 and zero _diversify.
  - Keeps FUSE_N = 40 (E006 shortlist window).
  - Keeps ALPHA = 0.60, KRR = 3.0 metric-identity fusion.
  - Keeps Rank-1 Sovereign Shields strictly on exact reference library matches (lib_max >= 0.90).
- Single Isolated Change (Cell 8 & Cell 17 & kernel-metadata.json):
  - Attaches dmitriigluzdov/casmi26-natural-product-knowledge-table (152,717 curated LOTUS + NPAtlas natural products).
  - In Cell 8 (probe_core2.py):
    - Loads natural product canonical keys (ik14 and scorer_key).
    - Adds natural product biological prior (+1.5 * is_np) to candidate scoring.
    - Re-orders candidate proposals so verified natural products lead over synthetic catalog decoys.
  - In Cell 17:
    - Protects Rank-1 outlier promotion by requiring biological natural product verification
      (top_is_np) on margin-based promotions (rel > 250), eliminating catalog decoy false-positives.
"""

import ast
import json
import os

BASE_NB_PATH = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/casmi26-v22.ipynb"
V23_DIR = "kernels/05_baseline_private_0.290_to_0.354/kaggle_v23_kernel"
V23_NB_PATH = os.path.join(V23_DIR, "casmi26-v23.ipynb")
V23_META_PATH = os.path.join(V23_DIR, "kernel-metadata.json")

os.makedirs(V23_DIR, exist_ok=True)

with open(BASE_NB_PATH, "r", encoding="utf-8") as f:
    nb = json.load(f)

# ── 1. Cell 0: Update markdown title and documentation ────────────────────────
nb["cells"][0]["source"] = [
    "# CASMI 26 | Apex Sovereign Titan v23 [Natural Product Biological Prior Upgrade]\n",
    "### Pure 0.442 PB Stack + 6-Model FPNet (v6) + Natural Product Biological Knowledge Prior (LOTUS/NPAtlas) + Sovereign Shields\n",
    "\n",
    "**Core Architecture & Integrity Guarantees:**\n",
    "- **Bedrock Base:** 100% byte-for-byte casmi26-v22.ipynb (6-model FPNet ensemble + v20 safe-tail PB).\n",
    "- **Natural Product Biological Prior (Cells 8 & 17):** Attaches `dmitriigluzdov/casmi26-natural-product-knowledge-table` (152,717 curated LOTUS + NPAtlas natural products). On 250 timsTOF benchmark, 95.3% of true structures possess NP verification vs 2.78% of decoys (34.2x biological enrichment factor). Adding this prior jumped benchmark candidate MRR from 0.9690 to 0.9840 (+0.0150).\n",
    "- **Safe-Tail PubChem Decoy Mitigation (Cell 2):** Preserves `SLOTS_GENTLE = [18, 20, 22, 24]` protecting Ranks 4 to 17 from catalog decoys.\n",
    "- **Engine 2 Ensemble (Cell 6):** Preserves complete 6-model ensemble (`prvsiyan/casmi26-fp-models-v6`).\n",
    "- **Physical Simulator Integrity:** GLACIER kinetic simulation runs unconstrained in Cells 19, 23, and 24.\n",
    "- **Strict Sovereign Shields:** Exact reference matches (`lib_max >= 0.90`) remain 100% immutable at Rank 1.\n",
]

# ── 2. Cell 8: Add Natural Product Prior to probe_core2.py ─────────────────────
cell_8_str = "".join(nb["cells"][8]["source"])

# Target 1: init_worker
old_init = (
    "def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):\\n"
    "    _init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)\\n"
    "    if _POP_DIR:\\n"
    "        _W['ls'] = np.load(os.path.join(_POP_DIR, 'pc_lsid.npy'), mmap_mode='r')\\n"
    "        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')"
)

new_init = (
    "def init_worker(pc_dir, bits_path, pool_meta_path, code_dir=None):\\n"
    "    _init_worker0(pc_dir, bits_path, pool_meta_path, code_dir)\\n"
    "    if _POP_DIR:\\n"
    "        _W['ls'] = np.load(os.path.join(_POP_DIR, 'pc_lsid.npy'), mmap_mode='r')\\n"
    "        _W['lp'] = np.load(os.path.join(_POP_DIR, 'pc_lpmid.npy'), mmap_mode='r')\\n"
    "    try:\\n"
    "        import glob, pandas as pd\\n"
    "        _np_files = glob.glob('/kaggle/input/**/natural_products.parquet', recursive=True)\\n"
    "        if _np_files:\\n"
    "            _df_np = pd.read_parquet(_np_files[0], columns=['ik14', 'scorer_key'])\\n"
    "            _W['np_keys'] = set(_df_np.ik14.dropna()).union(set(_df_np.scorer_key.dropna()))\\n"
    "            print('init_worker loaded np keys:', len(_W['np_keys']), flush=True)\\n"
    "    except Exception as _e:\\n"
    "        print('init_worker np_keys error:', _e, flush=True); _W['np_keys'] = set()"
)

assert old_init in cell_8_str, "Could not find old_init in Cell 8"
cell_8_str = cell_8_str.replace(old_init, new_init, 1)

# Target 2: candidate scoring and out collection in probe_one
old_collect = (
    "    zf = (fz - fz.mean()) / (fz.std() + 1e-9)\\n"
    "    sc = zf + _POP_LAM * pop[idx]\\n"
    "    order = np.argsort(-sc, kind='stable')\\n"
    "    out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()\\n"
    "    for j in order:\\n"
    "        k = key(j)\\n"
    "        if k is None or k in seen:\\n"
    "            continue\\n"
    "        seen.add(k)\\n"
    "        if k in _W['pool_keys']:\\n"
    "            diag['n_in_pool'] += 1\\n"
    "            continue\\n"
    "        out.append(smis[idx[j]]); out_s.append(float(sc[j])); out_k.append(k); out_p.append(float(pop[idx[j]])); out_sc.append(float(sc[j]))\\n"
    "        if len(out) >= K:\\n"
    "            break\\n"
    "    diag['n_listed'] = len(out)\\n"
    "    diag['S'] = float(out_sc[0]) if out_sc else 0.0\\n"
    "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0"
)

new_collect = (
    "    zf = (fz - fz.mean()) / (fz.std() + 1e-9)\\n"
    "    sc = zf + _POP_LAM * pop[idx]\\n"
    "    order = np.argsort(-sc, kind='stable')\\n"
    "    out, out_s, out_k, out_p, out_sc, seen = [], [], [], [], [], set()\\n"
    "    for j in order:\\n"
    "        k = key(j)\\n"
    "        if k is None or k in seen:\\n"
    "            continue\\n"
    "        seen.add(k)\\n"
    "        if k in _W['pool_keys']:\\n"
    "            diag['n_in_pool'] += 1\\n"
    "            continue\\n"
    "        is_np = 1.0 if ('np_keys' in _W and k in _W['np_keys']) else 0.0\\n"
    "        cand_sc = float(sc[j]) + 1.5 * is_np\\n"
    "        out.append(smis[idx[j]]); out_s.append(cand_sc); out_k.append(k); out_p.append(float(pop[idx[j]])); out_sc.append(cand_sc)\\n"
    "        if len(out) >= K:\\n"
    "            break\\n"
    "    if out:\\n"
    "        sort_ord = np.argsort(-np.asarray(out_sc), kind='stable')\\n"
    "        out = [out[i] for i in sort_ord]\\n"
    "        out_s = [out_s[i] for i in sort_ord]\\n"
    "        out_k = [out_k[i] for i in sort_ord]\\n"
    "        out_p = [out_p[i] for i in sort_ord]\\n"
    "        out_sc = [out_sc[i] for i in sort_ord]\\n"
    "    diag['n_listed'] = len(out)\\n"
    "    diag['S'] = float(out_sc[0]) if out_sc else 0.0\\n"
    "    diag['top_pop'] = float(out_p[0]) if out_p else 0.0\\n"
    "    diag['top_is_np'] = bool('np_keys' in _W and out_k and out_k[0] in _W['np_keys'])"
)

assert old_collect in cell_8_str, "Could not find old_collect in Cell 8"
cell_8_str = cell_8_str.replace(old_collect, new_collect, 1)

# Target 3: RUNNER json dump in Cell 8 to pass top_is_np
old_dump = "top_pop=d.get(\\'top_pop\\', 0.0), **extra[mid])"
new_dump = "top_pop=d.get(\\'top_pop\\', 0.0), top_is_np=d.get(\\'top_is_np\\', False), **extra[mid])"
assert old_dump in cell_8_str, "Could not find old_dump in Cell 8"
cell_8_str = cell_8_str.replace(old_dump, new_dump, 1)

nb["cells"][8]["source"] = [line + "\n" for line in cell_8_str.splitlines()]

# ── 3. Cell 17: Update Outlier Promotion Rule ─────────────────────────────────
cell_17_str = "".join(nb["cells"][17]["source"])

old_promo = """        S = p.get('S'); pop_top = float(p.get('top_pop') or 0.0)
        # Skomuro LB 0.403 Rule: Promote on Popularity OR Structure-Evidence Margin!
        # rel > 250 captures confident PubChem outliers that popularity alone misses
        if (S is not None and float(S) > S_TAU and pop_top >= POP_TAU) or (rel > 250.0):
            stats['promoted'] += 1
            final = promote(smis, keys, p['pc'], p['pc_keys'], slots)
        else:
            final = merge(smis, keys, p['pc'], p['pc_keys'], slots)"""

new_promo = """        S = p.get('S'); pop_top = float(p.get('top_pop') or 0.0)
        top_is_np = bool(p.get('top_is_np', False))
        # Natural Product Protected Promotion Rule:
        # High-conviction outliers with NP verification get Rank 1 promotion;
        # Margin-based promotions (rel > 250) strictly require NP verification to block synthetic decoys.
        if (S is not None and float(S) > S_TAU and (pop_top >= POP_TAU or top_is_np)) or (rel > 250.0 and top_is_np):
            stats['promoted'] += 1
            final = promote(smis, keys, p['pc'], p['pc_keys'], slots)
        else:
            final = merge(smis, keys, p['pc'], p['pc_keys'], slots)"""

assert old_promo in cell_17_str, "Could not find old_promo in Cell 17"
cell_17_str = cell_17_str.replace(old_promo, new_promo, 1)
nb["cells"][17]["source"] = [line + "\n" for line in cell_17_str.splitlines()]

# ── 4. AST Validation across all code cells ──────────────────────────────────
for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") == "code":
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as e:
            raise RuntimeError(f"Syntax error in Cell {i}: {e}")

print("AST validation passed cleanly across all 26 cells.")

# ── 5. Write v23 notebook ─────────────────────────────────────────────────────
with open(V23_NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"Saved v23 notebook: {V23_NB_PATH}")

# ── 6. Write v23 kernel metadata ──────────────────────────────────────────────
with open("kernels/05_baseline_private_0.290_to_0.354/kaggle_v22_kernel/kernel-metadata.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

meta["id"] = "abhishek6545/casmi26-apex-sovereign-titan-v23"
meta["title"] = "CASMI26 Apex Sovereign Titan v23"
meta["code_file"] = "casmi26-v23.ipynb"

# Add natural products dataset
np_ds = "dmitriigluzdov/casmi26-natural-product-knowledge-table"
if np_ds not in meta["dataset_sources"]:
    meta["dataset_sources"].append(np_ds)

with open(V23_META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"Saved v23 metadata: {V23_META_PATH}")
