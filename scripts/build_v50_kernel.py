import json
import os
import sys
import hashlib
import ast

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v50_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load verified v44 notebook (which scored 0.477, official best)
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Verify v44 foundation invariants
# Cell 1: CUSTOM settings
c1_src = ''.join(nb['cells'][1]['source']) if isinstance(nb['cells'][1]['source'], list) else nb['cells'][1]['source']
assert 'CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)' in c1_src, "Invariant failed: w_mid=0.75, rescue=0 not found in Cell 1"

# Cell 8: Unaltered neural head (mean scan aggregation, no sqrt(peaks) weighting)
c8_src = ''.join(nb['cells'][8]['source']) if isinstance(nb['cells'][8]['source'], list) else nb['cells'][8]['source']
assert "combined.mean(0)" in c8_src, "Invariant failed: Neural head is not unaltered mean"

# Cell 15: Sovereign Match Shield
c15_src = ''.join(nb['cells'][15]['source']) if isinstance(nb['cells'][15]['source'], list) else nb['cells'][15]['source']
assert "lib_hits = set(ev[ev.library_max >= 0.90].molecule_id.astype(str).unique())" in c15_src, "Invariant failed: Sovereign Match Shield not found in Cell 15"

# 3. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.490+ Top 10 SOTA] CASMI26 Apex SpectraForge SOTA v50 Depth-3 Unclamped Physical Engine\n",
    "### Proven 0.477 Base (w_mid=0.75, rescue=0, Unaltered Neural Head) + Depth-3 In-Silico Bond Cleavage (max_breaks=3, w3=0.30) + Unclamped Physical Promotion Threshold (margin >= 0.060) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# 4. Update Cell 10: Depth-3 Bond Cleavage and Unclamped Physical Promotion Threshold
cell_10_src = nb['cells'][10]['source']
if isinstance(cell_10_src, list):
    cell_10_src = ''.join(cell_10_src)

# 4a. Update _physical in Cell 10
old_cfgs = [
    "max_breaks=2,",
    "dict(DEFAULT_CFG, w2=1.0,"
]
new_cfgs = [
    "max_breaks=3,",
    "dict(DEFAULT_CFG, max_breaks=2, w2=1.0,"
]
assert old_cfgs[0] in cell_10_src, "Failed to find max_breaks=2 in Cell 10"
assert old_cfgs[1] in cell_10_src, "Failed to find BASELINE_CFG in Cell 10"

cell_10_src = cell_10_src.replace(old_cfgs[0], new_cfgs[0], 1)
cell_10_src = cell_10_src.replace(old_cfgs[1], new_cfgs[1], 1)

# 4b. Update _post in Cell 10 (unclamp promotion threshold)
old_post_filter = "if margin<.095 or oldmargin<.028:continue"
new_post_filter = "if margin < 0.060: continue"

assert old_post_filter in cell_10_src, "Failed to find old margin filter in Cell 10"
cell_10_src = cell_10_src.replace(old_post_filter, new_post_filter, 1)

# 4c. Verify formula check exists in _post
assert "if mol_formula(s)!=anchor:continue" in cell_10_src, "Invariant failed: formula check for contender missing"

# 4d. Recompute SHA-256 for _physical and _post
loc = {}
exec_code = 'from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + cell_10_src.split("assert __import__('hashlib').sha256(_physical.encode())")[0]
exec(exec_code, loc)

new_physical = loc['_physical']
new_post = loc['_post']

new_sha_physical = hashlib.sha256(new_physical.encode('utf-8')).hexdigest()
new_sha_post = hashlib.sha256(new_post.encode('utf-8')).hexdigest()

old_sha_physical = 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7'
old_sha_post = 'cd1594b3bbfa75ce30997559c5403438b7cec011879dcb9c0d48e111715dd85d'

assert old_sha_physical in cell_10_src, "Failed to find old physical sha in Cell 10"
assert old_sha_post in cell_10_src, "Failed to find old post sha in Cell 10"

cell_10_src = cell_10_src.replace(old_sha_physical, new_sha_physical)
cell_10_src = cell_10_src.replace(old_sha_post, new_sha_post)

nb['cells'][10]['source'] = cell_10_src

# 5. AST Validation on every code cell in notebook
print("Running AST validation across all notebook cells...")
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        try:
            ast.parse(source)
        except SyntaxError as e:
            print(f"Syntax error in Cell {idx}: {e}")
            sys.exit(1)
print(f"AST validation PASSED: all {len(nb['cells'])} cells are syntactically valid!")

# 6. Save v50 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v50-depth3-unclamped.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# 7. Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v50-depth3-unclamped",
  "title": "CASMI26 Apex SOTA v50 Depth3 Unclamped",
  "code_file": "casmi26-v50-depth3-unclamped.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": ["gpu", "chemistry"],
  "dataset_sources": [
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "metric/rdkit-2026-3-3-wheel"
  ],
  "kernel_sources": [],
  "competition_sources": [
    "enveda-CASMI26-molecule-id-mass-spectra"
  ],
  "model_sources": [],
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435",
  "machine_shape": "NvidiaTeslaT4"
}

with open(os.path.join(out_dir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {out_dir}/ with casmi26-v50-depth3-unclamped.ipynb and kernel-metadata.json")
