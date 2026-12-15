import json
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/07_pending_and_unsubmitted/kaggle_v43_kernel'
os.makedirs(out_dir, exist_ok=True)

# Load v42 notebook
with open('kernels/05_baseline_private_0.290_to_0.354/kaggle_v42_kernel/casmi26-v42-peaks-0468.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

# Update Cell 2: set VARIANT = 'V2_SHIELD'
cell_2_src = ''.join(nb['cells'][2]['source'])
old_var = "VARIANT = 'V2'"
new_var = "VARIANT = 'V2_SHIELD'"
assert old_var in cell_2_src, "Could not find VARIANT = 'V2' in Cell 2"
cell_2_src = cell_2_src.replace(old_var, new_var)
nb['cells'][2]['source'] = [line + '\n' for line in cell_2_src.splitlines()]

# Update Cell 11: add 'V2_SHIELD' preset and Sovereign Shield logic in consensus.py
cell_11_src = ''.join(nb['cells'][11]['source'])

old_presets = "\\'V2\\': dict(w_top=0.25, w_mid=0.50, rescue=0, label=\\'Leader-safe consensus 0.25 / 0.50\\'),"
new_presets = ("\\'V2\\': dict(w_top=0.25, w_mid=0.50, rescue=0, label=\\'Leader-safe consensus 0.25 / 0.50\\'),\\n"
               "    \\'V2_SHIELD\\': dict(w_top=0.25, w_mid=0.50, rescue=0, shield=True, label=\\'Leader-safe consensus + Sovereign Shield (lib_max >= 0.90)\\'),")
assert old_presets in cell_11_src, "Could not find old_presets in Cell 11"
cell_11_src = cell_11_src.replace(old_presets, new_presets, 1)

old_shield_target = "stats[\\'changed_top1\\'] += int(new[0] != original[0])"
new_shield_code = ("lib_max = float(g.library_max.iloc[0]) if (\\'library_max\\' in g.columns and len(g.library_max) > 0) else 0.0\\n"
                   "            if active and cfg.get(\\'shield\\', False) and lib_max >= 0.90:\\n"
                   "                if new[0] != original[0]:\\n"
                   "                    orig_lead = original[0]\\n"
                   "                    if orig_lead in new:\\n"
                   "                        new.remove(orig_lead)\\n"
                   "                        new.insert(0, orig_lead)\\n"
                   "            stats[\\'changed_top1\\'] += int(new[0] != original[0])")
assert old_shield_target in cell_11_src, "Could not find old_shield_target in Cell 11"
cell_11_src = cell_11_src.replace(old_shield_target, new_shield_code, 1)

nb['cells'][11]['source'] = [line + '\n' for line in cell_11_src.splitlines()]

# Save v43 notebook
dst_nb = os.path.join(out_dir, 'casmi26-v43-peaks-shield.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

# Define metadata for v43
meta = {
  "id": "abhishek6545/casmi26-apex-sota-v43-peaks-shield",
  "title": "CASMI26 Apex SOTA v43 Peaks Shield",
  "code_file": "casmi26-v43-peaks-shield.ipynb",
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

print(f"Successfully generated {out_dir}/ with casmi26-v43-peaks-shield.ipynb and kernel-metadata.json")
