import json
import os
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding='utf-8')

src_dir = 'kernels/04_strong_private_0.355_to_0.359/kaggle_v86_kernel'
dst_dir = 'kernels/07_pending_and_unsubmitted/kaggle_v86b_kernel'
os.makedirs(dst_dir, exist_ok=True)

src_nb = os.path.join(src_dir, 'casmi26-apex-sota-v86-top-tier-breakthrough.ipynb')
dst_nb = os.path.join(dst_dir, 'casmi26-apex-sota-v86b-fast.ipynb')
shutil.copyfile(src_nb, dst_nb)
print(f"Copied {src_nb} -> {dst_nb}")

meta = {
    "id": "abhishek6545/casmi26-apex-sota-v86b-fast",
    "title": "CASMI26 Apex SOTA v86b Fast Breakthrough",
    "code_file": "casmi26-apex-sota-v86b-fast.ipynb",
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
    "model_sources": []
}

meta_path = os.path.join(dst_dir, 'kernel-metadata.json')
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"Wrote metadata to {meta_path}")

print("Pushing kernel via kaggle CLI...")
res = subprocess.run(['kaggle', 'kernels', 'push', '-p', dst_dir], capture_output=True, text=True)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)
print(f"Exit code: {res.returncode}")
