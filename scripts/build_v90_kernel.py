"""Build Script for CASMI26 Apex SOTA v90: Conservative Sovereign Shield.

Kernel ID: abhishek6545/casmi26-apex-sota-v90-sovereign-shield
Target: 0.485 - 0.487+ (Restore & Exceed v85 Baseline)
Core Advances:
  1. Complete abolition of destructive Silver Tier (no Rank 2 insertion; eliminates demotion of authentic Rank 2 predictions)
  2. Restoration of clean 7-adduct timsTOF mass table in Cell 19 (reverting water-loss adduct additions)
  3. Strict K_PEAKS >= 4 in search loop (preventing 3-peak decoys from hijacking best_match)
  4. Hardened multi-condition Sovereign Match Shield:
     - Unconditional Rank 1 protection if pipeline library hit >= 0.825
     - Unconditional Rank 1 protection if Variant M physical fragmentation leader (p[0] != v[0])
     - Unconditional Rank 1 protection if calibrated natural product promotion occurred
  5. Direct Rank 1 promotion ONLY on gold matches meeting TAU_GOLD >= 0.85 and K_PEAKS >= 4
  6. Fixed audit dictionary (resolved NameError: name 'hits_count' is not defined)
  7. Dual neural spectrum model ensemble (0.50 * z(public_v1) + 0.50 * z(popwenman_v80))
  8. In-Pool InChIKey14 deduplication + LOTUS candidate tail recovery
"""
from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

from build_sota_submission_kernel import (
    CLEAN_7_ADDUCTS,
    get_sovereign_cell19_source,
    get_sovereign_cell23_source,
    patch_sovereign_match_shield,
    validate_notebook_ast,
)

out_dir = ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel'
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Load canonical baseline notebook
src_nb_candidates = [
    ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel' / 'casmi26-apex-sota-v85-frontier-sota.ipynb',
    ROOT / 'artifacts' / 'ref_kernels' / 'roshanrobinc_casmi26-sovereignzenith-v32-apex-0-486-sota' / 'casmi26-sovereignzenith-v32-apex-0-486-sota.ipynb',
]
src_nb_path = next(p for p in src_nb_candidates if p.is_file())
print(f"[v90-builder] Loading base notebook from: {src_nb_path}")
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v90 Conservative Sovereign Shield] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v90 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.485 - 0.487+)\n",
    "- **Hardened Multi-Condition Sovereign Match Shield (`LIB_TAU = 0.825`)**:\n",
    "  * Unconditional Rank 1 protection for Class-1 reference matches (`lib_max >= 0.825`)\n",
    "  * Unconditional Rank 1 protection for Variant M physical fragmentation leaders (`p[0] != v[0]`)\n",
    "  * Unconditional Rank 1 protection for Calibrated Natural Product promotions\n",
    "- **Complete Abolition of Destructive Silver Tier**:\n",
    "  * Eliminates false-positive Rank 2 insertions and prevents demotion of authentic Rank 2 candidates to Rank 3\n",
    "- **Strict Peak & Cosine Discrimination**:\n",
    "  * Enforces `K_PEAKS >= 4` in search loop, preventing low-information 3-peak decoys from hijacking `best_match`\n",
    "  * Direct Rank 1 promotion ONLY on gold matches meeting `TAU_GOLD >= 0.850` and `K_PEAKS >= 4`\n",
    "- **Clean Bruker timsTOF Precursor Mass Prior (Cell 19)**: Enforces clean 7 standard adducts (no water-loss adducts)\n",
    "- **Dual Neural Spectrum-to-Structure Scorer Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n",
    "- **Unblocked Variant M Physical Fragmentation on V2 Consensus**: `w_top = 0.25, w_mid = 0.75, PIN_OLD_LEADER = True`\n",
    "- **Documentation Prior (Ranks 2-25)**: `POP_W = 0.12, SPEC_W = 0.12, NP_W = 0.12, LIB_HIT_GATE = 0.75`\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n",
]

# 3. Patch Cell 19 and Cell 23 with Conservative Sovereign Shield
patch_sovereign_match_shield(
    nb,
    tau_gold=0.85,
    lib_tau=0.825,
    k_peaks=4,
    precursor_centering=False,
    multi_ce=False,
    tautomer_dedup=False,
)

# 4. Validate Python AST across all code cells
print("[v90-builder] Validating Python AST across all code cells...")
validate_notebook_ast(nb)
print(f"[v90-builder] AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 5. Write destination notebook
dst_nb = out_dir / 'casmi26-apex-sota-v90-sovereign-shield.ipynb'
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"[v90-builder] Saved generated notebook to {dst_nb}")

# 6. Write clean kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v90-sovereign-shield",
    "title": "CASMI26 Apex SOTA v90 Sovereign Shield",
    "code_file": "casmi26-apex-sota-v90-sovereign-shield.ipynb",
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

meta_path = out_dir / 'kernel-metadata.json'
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
print(f"[v90-builder] Saved metadata to {meta_path}")
