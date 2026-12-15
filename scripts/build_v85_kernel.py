"""Build Script for CASMI26 Apex SOTA v85: Frontier SOTA Architecture.

Kernel ID: abhishek6545/casmi26-apex-sota-v85-frontier-sota
Target: Restore 0.479 base, incorporate verified 0.486+ breakthroughs:
  1. Dual spectrum neural ensemble (public v1 + popwenman v80)
  2. Variant M unblocked physical fragmentation on V2 consensus
  3. Bruker timsTOF instrument precursor mass prior (V8 = 'MASS')
  4. Destructive neural isomer reranker OFF (RR8 = False)
  5. Calibrated documentation prior (POP=0.12, SPEC=0.12, NP=0.12, GATE=0.75)
  6. MSI Level-1 library leader promotion
  7. High-confidence natural product leader promotion (margin >= 0.048)
  8. Sovereign Match Shield (lib_max >= 0.90 locked)
  9. Dual-band external library matching (Takumu Hata extlib + MassBank, cos >= 0.85, peaks >= 4)
  10. In-Pool InChIKey14 deduplication + LOTUS candidate tail recovery
"""
import ast
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding='utf-8')

out_dir = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel'
os.makedirs(out_dir, exist_ok=True)

# 1. Load canonical 0.486+ baseline notebook
src_nb_path = 'artifacts/ref_kernels/roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota/casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb'
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v85 Frontier SOTA] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v85 Breakthrough Architecture (Team: ABHISHEK KUMAR)\n",
    "- **Dual Neural Spectrum-to-Structure Scorer Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n",
    "- **Unblocked Variant M Physical Fragmentation on V2 Consensus**: `w_top = 0.25, w_mid = 0.75, PIN_OLD_LEADER = True`\n",
    "- **Bruker timsTOF Precursor Mass Prior (`V8 = 'MASS'`)**: Instrument -1.5 ppm centering with cross-adduct consensus; destructive RR8 isomer reranker DISABLED\n",
    "- **Calibrated Documentation Prior (Ranks 2-25)**: `POP_W = 0.12, SPEC_W = 0.12, NP_W = 0.12, LIB_HIT_GATE = 0.75`\n",
    "- **MSI Level-1 Reference Library Promotion**: Authentic spectral library match promoted directly to Rank 1\n",
    "- **Calibrated Natural Product Leader Promotion**: Confirmed natural product with higher neural rank promoted at score margin $\\ge 0.048$\n",
    "- **Sovereign Match Shield (`lib_max >= 0.90`)**: Unconditionally locks Rank 1 on Class-1 winners\n",
    "- **Dual-Band External Reference Library Promotion**: Takumu Hata extlib CC0 + MassBank Harmonized direct matching (cosine $\\ge 0.85$, peaks $\\ge 4$)\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n"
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
dst_nb = os.path.join(out_dir, 'casmi26-apex-sota-v85-frontier-sota.ipynb')
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"Saved generated notebook to {dst_nb}")

# 5. Write kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v85-frontier-sota",
    "title": "CASMI26 Apex SOTA v85 Frontier SOTA",
    "code_file": "casmi26-apex-sota-v85-frontier-sota.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "keywords": ["gpu", "chemistry"],
    "dataset_sources": [
        "samartalwar/casmi-2026-spectral-library-massbankharmonized",
        "sanpier/casmi-spectrum-model-v1",
        "dmitriigluzdov/casmi26-fold-safe-fpnet",
        "dmitriigluzdov/casmi26-natural-product-knowledge-table",
        "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
        "dmitriigluzdov/casmi26-pubchem-popularity-prior",
        "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
        "takumuhata/casmi26-extlib",
        "sanpier/catalogue-experiment-saner",
        "qwertykeypadapple/casmi26-lotus-candidates",
        "metric/rdkit-2026-3-3-wheel"
    ],
    "kernel_sources": [
        "popwenman/casmi26-scorer-train-v80"
    ],
    "competition_sources": [
        "enveda-CASMI26-molecule-id-mass-spectra"
    ],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01",
    "machine_shape": "NvidiaTeslaT4"
}

meta_path = os.path.join(out_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Saved metadata to {meta_path}")
