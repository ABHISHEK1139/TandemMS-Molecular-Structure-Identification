"""Build Script for CASMI26 Apex SOTA v70: Authentic 0.480 Neural Ensemble + Unblocked Hedged Leader Moves.

Kernel ID: abhishek6545/casmi26-apex-sota-v70-480-neural-ensemble
Target: Break 0.478 plateau -> 0.480+
"""
import ast
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v70_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load authentic bgunshui 0.480 notebook
src_nb_path = 'artifacts/ref_kernels/bgunshui_0480/casmi26-480-neural-ensemble.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# ⚡ [Target: >=0.480 SOTA Frontier] CASMI26 Apex SOTA v70 Authentic 480 Neural Ensemble + Hedged Leader Pinning\n",
    "### Authentic bgunshui/alexchilton 0.480 Stack: Upstream Neural Ensemble (0.5 * z(public) + 0.5 * z(retrained)) + Unblocked MetFrag-lite (margin >= 0.060, oldmargin >= 0.020) + Hedged Leader Pinning (old leader pinned at rank 2) + Neural Outsider Slot Recovery (outsider_neural_features) + Gated Library Match Bonus (LIB_HIT_GATE=0.87)\n"
]

# 3. Validate AST across all code cells
print("Validating Python AST across all notebook code cells...")
for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        try:
            ast.parse(src)
        except SyntaxError as e:
            print(f"AST SyntaxError in cell {idx}: {e}")
            sys.exit(1)
print(f"AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 4. Write destination notebook
dst_nb = os.path.join(out_dir, 'casmi26-v70-480-neural-ensemble.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"Saved generated notebook to {dst_nb}")

# 5. Write kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v70-480-neural-ensemble",
    "title": "CASMI26 Apex SOTA v70 480 Neural Ensemble",
    "code_file": "casmi26-v70-480-neural-ensemble.ipynb",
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
    "kernel_sources": [
        "bgunshui/casmi26-scorer-train-public"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaTeslaT4"
}

meta_path = os.path.join(out_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata to {meta_path}")
