import json
import os
import sys
import hashlib
import ast

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v46_kernel'
os.makedirs(out_dir, exist_ok=True)

# Load v45 notebook
src_nb_path = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v45_kernel/casmi26-v45-grand-sovereign.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: 0.490+ SOTA] CASMI26 Apex SpectraForge SOTA v46 Apex Multi-Energy Fusion\n",
    "### Multi-Collision Energy Information-Density Weighting (sqrt(peaks)) + Sovereign Match Shield (lib_max >= 0.90) + Metric-Exact InChIKey14 Dedup & Slot Reclaim + Golden Mid 0.80 RRF + 1-Slot Tail Challenge\n"
]

# Update Cell 8: Information Density Weighting in neural_scores.py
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

# In python, escape sequences: decode string literal
new_neural_scores_text = ast.literal_eval("'" + new_neural_scores_raw + "'")
new_sha = hashlib.sha256(new_neural_scores_text.encode('utf-8')).hexdigest()
print(f"Computed new SHA-256 for neural_scores.py: {new_sha}")

# Update MODULE_SHA256 in Cell 8
old_sha_line = '"neural_scores.py": "cb9e4d6732992e3310e951533fd0c644d3b515134ad03768c35e5a86551267d2"'
new_sha_line = f'"neural_scores.py": "{new_sha}"'
assert old_sha_line in cell_8_src, "Failed to find old sha line in Cell 8"
cell_8_src = cell_8_src.replace(old_sha_line, new_sha_line)

nb['cells'][8]['source'] = [line + '\n' for line in cell_8_src.splitlines()]

# Save v46 notebook
dst_nb_path = os.path.join(out_dir, 'casmi26-v46-multi-energy.ipynb')
with open(dst_nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Build metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v46-multi-energy",
  "title": "CASMI26 Apex SOTA v46 Multi-Energy Fusion",
  "code_file": "casmi26-v46-multi-energy.ipynb",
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

print(f"Successfully generated {out_dir}/ with casmi26-v46-multi-energy.ipynb and kernel-metadata.json")
