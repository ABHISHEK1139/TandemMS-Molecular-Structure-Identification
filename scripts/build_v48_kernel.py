import json
import os
import sys
import hashlib
import ast

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v48_kernel'
os.makedirs(out_dir, exist_ok=True)

# Load verified v44 notebook (which scored 0.477)
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v44_kernel/casmi26-v44-pub477-shield.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.490+ SOTA] CASMI26 Apex SpectraForge SOTA v48 Pure Dual-Physical Engine\n",
    "### Proven 0.477 Base (w_mid=0.75, rescue=0) + Multi-Collision Energy Weighting (sqrt(peaks)) + Depth-3 Bond Cleavage (max_breaks=3, w3=0.30) + Sovereign Match Shield (lib_max >= 0.90)\n"
]

# 1. Update Cell 8: Information Density Weighting in neural_scores.py
cell_8_src = ''.join(nb['cells'][8]['source'])

old_mean_code = "l(),mid\\n            g[\\'neural_cos\\']=cos.mean(0);g[\\'neural_fp\\']=fps.mean(0);g[\\'neural_score\\']=combined.mean(0)\\n            g[\\'neural_std\\']=combined.std(0);g[\\'n_spectra\\']"

new_weighted_code = "l(),mid\\n            _w=np.sqrt(np.array([v[1] for v in records],dtype=np.float32));_w/=(_w.sum()+1e-8)\\n            g[\\'neural_cos\\']=(cos*_w[:,None]).sum(0);g[\\'neural_fp\\']=(fps*_w[:,None]).sum(0);g[\\'neural_score\\']=(combined*_w[:,None]).sum(0)\\n            g[\\'neural_std\\']=combined.std(0);g[\\'n_spectra\\']"

assert old_mean_code in cell_8_src, "Failed to find old mean code in Cell 8"
cell_8_src = cell_8_src.replace(old_mean_code, new_weighted_code)

# Extract new neural_scores.py text to compute its updated SHA-256
prefix = "MODULES['neural_scores.py'] = '"
idx_start = cell_8_src.find(prefix) + len(prefix)
idx_end = cell_8_src.find("'\nMODULES['submission.py']", idx_start)
new_neural_scores_raw = cell_8_src[idx_start:idx_end]

new_neural_scores_text = ast.literal_eval("'" + new_neural_scores_raw + "'")
new_sha8 = hashlib.sha256(new_neural_scores_text.encode('utf-8')).hexdigest()
print(f"Computed new SHA-256 for neural_scores.py: {new_sha8}")

# Update MODULE_SHA256 in Cell 8
old_sha_line = '"neural_scores.py": "cb9e4d6732992e3310e951533fd0c644d3b515134ad03768c35e5a86551267d2"'
new_sha_line = f'"neural_scores.py": "{new_sha8}"'
assert old_sha_line in cell_8_src, "Failed to find old sha line in Cell 8"
cell_8_src = cell_8_src.replace(old_sha_line, new_sha_line)

nb['cells'][8]['source'] = [line + '\n' for line in cell_8_src.splitlines()]

# 2. Update Cell 10: Depth-3 Bond Cleavage in frag_rescore.py
cell_10_src = nb['cells'][10]['source']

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

# Extract new _physical code to compute updated SHA-256
loc = {}
exec('from pathlib import Path\nROOT = Path(".")\nCODE = Path(".")\n' + cell_10_src.split('assert __import__(\'hashlib\').sha256(_physical.encode())')[0], loc)
new_physical = loc['_physical']
new_sha10 = hashlib.sha256(new_physical.encode('utf-8')).hexdigest()
print(f"Computed new SHA-256 for _physical: {new_sha10}")

old_sha10 = 'eeacdcf0afb173a8b438054d93c30f061df7c9c69d1ae32db3530b2916f2e6a7'
assert old_sha10 in cell_10_src, "Failed to find old _physical SHA in Cell 10"
cell_10_src = cell_10_src.replace(old_sha10, new_sha10)

nb['cells'][10]['source'] = cell_10_src

# Save v48 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v48-pure-dual-physical.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v48-pure-dual-physical",
  "title": "CASMI26 Apex SOTA v48 Pure Dual Physical",
  "code_file": "casmi26-v48-pure-dual-physical.ipynb",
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

print(f"Successfully generated {out_dir}/ with casmi26-v48-pure-dual-physical.ipynb and kernel-metadata.json")
