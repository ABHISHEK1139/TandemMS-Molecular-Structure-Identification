import json
import os
import sys
import shutil

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v42_kernel'
os.makedirs(out_dir, exist_ok=True)

# Copy the exact 0.468 notebook from romanrozen
src_nb = 'artifacts/ref_kernels/romanrozen_0468/0-468-casmi-from-peaks-to-structures.ipynb'
dst_nb = os.path.join(out_dir, 'casmi26-v42-peaks-0468.ipynb')
shutil.copyfile(src_nb, dst_nb)

# Verify notebook loads and check Cell 2 VARIANT
with open(dst_nb, encoding='utf-8') as f:
    nb = json.load(f)

cell_2_src = ''.join(nb['cells'][2]['source'])
assert "VARIANT = 'V2'" in cell_2_src, "VARIANT is not V2!"
print("Verified: VARIANT is 'V2' (0.468 leader-safe consensus)")

# Define kernel metadata
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v42-peaks-0468",
  "title": "CASMI26 Apex SOTA v42 Peaks 0468",
  "code_file": "casmi26-v42-peaks-0468.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_tpu": False,
  "enable_internet": False,
  "keywords": [
    "gpu",
    "chemistry"
  ],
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
  "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
  "machine_shape": "NvidiaTeslaT4"
}

with open(os.path.join(out_dir, 'kernel-metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)

print(f"Successfully generated {out_dir}/ with casmi26-v42-peaks-0468.ipynb and kernel-metadata.json")
