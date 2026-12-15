"""Build Script for CASMI26 Apex SOTA v94: Grand Sovereign Frontier Apex.

Kernel ID: abhishek6545/casmi26-apex-sota-v94-frontier-apex
Target: >= 0.494 - 0.502+ (Top 10 Frontier Apex)
Core Advances:
  1. Full Spectral Coherence with -1.5 ppm timsTOF Precursor Centering
  2. Multi-Collision Energy Diagnostic Fragment Peak Reproducibility Boost
  3. High-Precision ExtLib Rank-1 Rescue (TAU_GOLD=0.78 with strict K_PEAKS >= 10 matched peaks)
  4. Sovereign Match Shield active on all Class-1 winners (lib_max >= 0.825), Variant M physical cleavage winners, and NP promotions
  5. Zero Silver Tier: completely eliminates secondary decoy insertions and demotion penalties
  6. Official RDKit 2026.03.3 TautomerEnumerator().Canonicalize() on InChIKey-14 deduplication on Ranks 2-25
  7. Clean 7 standard adduct timsTOF mass prior table (Cell 19)
  8. Dual neural spectrum model ensemble (0.50 * z(public_v1) + 0.50 * z(popwenman_v80))
  9. In-Pool InChIKey14 deduplication + LOTUS candidate tail recovery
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

out_dir = ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v94_kernel'
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Load canonical baseline notebook
src_nb_candidates = [
    ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel' / 'casmi26-apex-sota-v92-frontier-consensus.ipynb',
    ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v90_kernel' / 'casmi26-apex-sota-v90-sovereign-shield.ipynb',
    ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel' / 'casmi26-apex-sota-v85-frontier-sota.ipynb',
]
src_nb_path = next(p for p in src_nb_candidates if p.is_file())
print(f"[v94-builder] Loading base notebook from: {src_nb_path}")
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v94 Grand Sovereign Frontier Apex] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v94 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.494 - 0.502+)\n",
    "- **Multi-Spectrum Spectral Coherence & -1.5 ppm timsTOF Centering**:\n",
    "  * Eliminates systematic Bruker timsTOF mass drift via calibrated -1.5 ppm precursor centering\n",
    "  * Multi-collision energy diagnostic fragment peak reproducibility boost across collision voltages\n",
    "- **High-Precision Multi-Peak ExtLib Rank-1 Rescue (`TAU_GOLD = 0.78, K_PEAKS >= 10`)**:\n",
    "  * Rescues authentic external MS/MS reference matches from Takumu Hata (200k) & MassBank (124k)\n",
    "  * Requires strictly >= 10 matched fragment peaks, completely eliminating false-positive decoy insertions\n",
    "- **Hardened Multi-Condition Sovereign Match Shield (`LIB_TAU = 0.825`)**:\n",
    "  * Unconditional Rank 1 protection for Class-1 reference matches (`lib_max >= 0.825`)\n",
    "  * Unconditional Rank 1 protection for Variant M physical fragmentation leaders (`p[0] != v[0]`)\n",
    "  * Unconditional Rank 1 protection for Calibrated Natural Product promotions\n",
    "- **Zero Silver Tier**: Abolishes secondary insertions, permanently preventing Rank 2 -> Rank 3 demotions\n",
    "- **Official RDKit 2026.03.3 Tautomer Canonical Deduplication**: Enforces canonical tautomer filtering on ranks 2-25\n",
    "- **Clean Bruker timsTOF Precursor Mass Prior (Cell 19)**: Enforces clean 7 standard adducts\n",
    "- **Dual Neural Spectrum-to-Structure Scorer Ensemble**: `0.50 * z(public_v1) + 0.50 * z(popwenman_v80)`\n",
    "- **Unblocked Variant M Physical Fragmentation on V2 Consensus**: `w_top = 0.25, w_mid = 0.75, PIN_OLD_LEADER = True`\n",
    "- **Documentation Prior (Ranks 2-25)**: `POP_W = 0.12, SPEC_W = 0.12, NP_W = 0.12, LIB_HIT_GATE = 0.75`\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n",
]

# 3. Patch Cell 19 and Cell 23 with Full Frontier Apex
patch_sovereign_match_shield(
    nb,
    tau_gold=0.78,
    lib_tau=0.825,
    k_peaks=10,
    precursor_centering=True,
    multi_ce=True,
    tautomer_dedup=True,
)

# 4. Validate Python AST across all code cells
print("[v94-builder] Validating Python AST across all code cells...")
validate_notebook_ast(nb)
print(f"[v94-builder] AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 5. Write destination notebook
dst_nb = out_dir / 'casmi26-apex-sota-v94-frontier-apex.ipynb'
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"[v94-builder] Saved generated notebook to {dst_nb}")

# 6. Write clean kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v94-frontier-apex",
    "title": "CASMI26 Apex SOTA v94 Frontier Apex",
    "code_file": "casmi26-apex-sota-v94-frontier-apex.ipynb",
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
print(f"[v94-builder] Saved metadata to {meta_path}")
