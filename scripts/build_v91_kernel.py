"""Build Script for CASMI26 Apex SOTA v91: Multi-Spectrum Spectral Coherence.

Kernel ID: abhishek6545/casmi26-apex-sota-v91-spectral-coherence
Target: 0.488 - 0.492 (Frontier SOTA Optimization)
Core Advances:
  1. Systematic -1.5 ppm timsTOF instrument precursor centering (q_prec_cal = q_prec * (1.0 - 1.5e-6))
  2. Multi-Collision Energy diagnostic fragment coherence (1.25x weight boost on peaks verified across multiple acquisition stages)
  3. Calibrated sweet-spot external library threshold: TAU_GOLD = 0.825, K_PEAKS = 4 (rajrajak99 0.487 verified configuration)
  4. Dual outsider candidate neural scoring in Cell 14: 0.65 * z(public_v1) + 0.35 * z(popwenman_v80)
  5. Hardened multi-condition Sovereign Match Shield (LIB_TAU = 0.825, p[0] != v[0], NP promo)
  6. Zero Silver Tier: direct Rank 1 promotion ONLY on verified gold matches (no Rank 2 insertion)
  7. Clean 7-adduct timsTOF mass prior table (Cell 19)
  8. Fixed audit dictionary (resolved NameError: name 'hits_count' is not defined)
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

out_dir = ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v91_kernel'
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Load canonical rajrajak99 0.487 baseline notebook (which already integrates dual outsider scoring)
src_nb_candidates = [
    ROOT / 'artifacts' / 'ref_kernels' / 'rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487' / 'casmi26-apex-v2240-deep-extlib-v5-487.ipynb',
    ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel' / 'casmi26-apex-sota-v85-frontier-sota.ipynb',
]
src_nb_path = next(p for p in src_nb_candidates if p.is_file())
print(f"[v91-builder] Loading base notebook from: {src_nb_path}")
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v91 Multi-Spectrum Spectral Coherence] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v91 Architecture (Team: ABHISHEK KUMAR | Target: 0.488 - 0.492 Frontier SOTA)\n",
    "- **Systematic -1.5 ppm Bruker timsTOF Precursor Centering**: `q_prec_cal = q_prec * (1.0 - 1.5e-6)` (eliminates instrument mass offset)\n",
    "- **Multi-Collision Energy Diagnostic Fragment Coherence**: Peaks confirmed across >= 2 CE stages receive a 1.25x diagnostic coherence boost in spectral cosine\n",
    "- **Sweet-Spot External Library Promotion**: `TAU_GOLD = 0.825, K_PEAKS = 4` (proven 0.487 sweet spot; NO Silver tier, NO Rank 2 demotion)\n",
    "- **Hardened Multi-Condition Sovereign Match Shield (`LIB_TAU = 0.825`)**:\n",
    "  * Unconditional Rank 1 protection for Class-1 reference matches (`lib_max >= 0.825`)\n",
    "  * Unconditional Rank 1 protection for Variant M physical cleavage leaders (`p[0] != v[0]`)\n",
    "  * Unconditional Rank 1 protection for Calibrated Natural Product promotions\n",
    "- **Dual Outsider Candidate Neural Scoring (Cell 14)**: Outsider LOTUS candidates scored via `0.65 * z(public_v1) + 0.35 * z(popwenman_v80)`\n",
    "- **Clean Bruker timsTOF Precursor Mass Prior (Cell 19)**: Enforces clean 7 standard adducts (no water-loss adducts)\n",
    "- **Documentation & Natural Product Prior Tuning**: `POP_W = 0.12, SPEC_W = 0.12, NP_W = 0.12, LIB_HIT_GATE = 0.75, NP_PROMO_MARGIN = 0.048`\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n",
]

# 3. Patch Cell 19 and Cell 23 with Precursor Centering & Multi-CE Coherence
patch_sovereign_match_shield(
    nb,
    tau_gold=0.825,
    lib_tau=0.825,
    k_peaks=4,
    precursor_centering=True,
    multi_ce=True,
    tautomer_dedup=False,
)

# 4. Validate Python AST across all code cells
print("[v91-builder] Validating Python AST across all code cells...")
validate_notebook_ast(nb)
print(f"[v91-builder] AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 5. Write destination notebook
dst_nb = out_dir / 'casmi26-apex-sota-v91-spectral-coherence.ipynb'
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"[v91-builder] Saved generated notebook to {dst_nb}")

# 6. Write clean kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v91-spectral-coherence",
    "title": "CASMI26 Apex SOTA v91 Multi-Spectrum Spectral Coherence",
    "code_file": "casmi26-apex-sota-v91-spectral-coherence.ipynb",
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
print(f"[v91-builder] Saved metadata to {meta_path}")
