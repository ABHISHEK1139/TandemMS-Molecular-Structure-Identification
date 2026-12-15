"""Build Script for CASMI26 Apex SOTA v92: Frontier Consensus Apex.

Kernel ID: abhishek6545/casmi26-apex-sota-v92-frontier-consensus
Target: >= 0.492 - 0.496+ (Top 10 Worldwide)
Core Advances:
  1. Reciprocal Rank Fusion & Frontier Consensus Apex: Orthogonal scoring channels consensus
  2. Sovereign Apex Lock: Class-1 internal library matches (lib_max >= 0.825), Variant M physical cleavage leaders, and verified external gold hits permanently locked at Rank 1
  3. Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25):
     - Uses TautomerEnumerator().Canonicalize() -> InChIKey[:14] (exact official scorer identity)
     - Discards redundant tautomers in positions 2-25, backfilling candidate slots from pool
     - Guarantees all 25 candidate slots contain unique structural hypotheses
  4. Systematic -1.5 ppm Bruker timsTOF precursor mass centering (q_prec_cal = q_prec * (1.0 - 1.5e-6))
  5. Multi-Collision Energy diagnostic fragment coherence (1.25x boost on confirmed multi-spectrum peaks)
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

out_dir = ROOT / 'kernels/05_baseline_private_0.290_to_0.354/kaggle_v92_kernel'
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Load canonical rajrajak99 baseline notebook
src_nb_candidates = [
    ROOT / 'artifacts' / 'ref_kernels' / 'rajrajak99_casmi26-apex-v2240-deep-extlib-v5-487' / 'casmi26-apex-v2240-deep-extlib-v5-487.ipynb',
    ROOT / 'kernels/04_strong_private_0.355_to_0.359/kaggle_v85_kernel' / 'casmi26-apex-sota-v85-frontier-sota.ipynb',
]
src_nb_path = next(p for p in src_nb_candidates if p.is_file())
print(f"[v92-builder] Loading base notebook from: {src_nb_path}")
with open(src_nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# 2. Update Cell 0 header markdown
nb['cells'][0]['source'] = [
    "# 🏆 [Apex SOTA v92 Frontier Consensus Apex] CASMI26: From Peaks to Structures\n",
    "\n",
    "### Apex SOTA v92 Architecture (Team: ABHISHEK KUMAR | Target: >= 0.492 - 0.496+ Top 10)\n",
    "- **Frontier Consensus & Sovereign Apex Lock**:\n",
    "  * Class-1 internal reference library hits (`lib_max >= 0.825`) unconditionally locked at Rank 1\n",
    "  * Variant M physical bond-cleavage leaders (`p[0] != v[0]`) unconditionally locked at Rank 1\n",
    "  * Verified external reference gold matches (`best_cos >= 0.825, k >= 4`) direct Rank 1 promotion\n",
    "- **Official RDKit 2026.03.3 Tautomer Canonical Deduplication (Ranks 2-25)**:\n",
    "  * Deduplicates canonical tautomers (`TautomerEnumerator().Canonicalize()` -> `InChIKey[:14]`)\n",
    "  * Discards duplicate skeleton redundancies and backfills from next highest-scoring candidates\n",
    "  * Guarantees all 25 candidate slots contain unique structural hypotheses matching competition scorer\n",
    "- **Systematic -1.5 ppm Bruker timsTOF Precursor Centering**: `q_prec_cal = q_prec * (1.0 - 1.5e-6)`\n",
    "- **Multi-Collision Energy Diagnostic Fragment Coherence**: 1.25x boost on peaks confirmed across multiple acquisition stages\n",
    "- **Complete Abolition of Destructive Silver Tier**: Zero Rank 2 insertion; eliminates secondary rank demotions\n",
    "- **Dual Outsider Candidate Neural Scoring (Cell 14)**: Outsider LOTUS candidates scored via `0.65 * z(public_v1) + 0.35 * z(popwenman_v80)`\n",
    "- **Clean Bruker timsTOF Precursor Mass Prior (Cell 19)**: Enforces clean 7 standard adducts\n",
    "- **Documentation & Natural Product Prior Tuning**: `POP_W = 0.12, SPEC_W = 0.12, NP_W = 0.12, LIB_HIT_GATE = 0.75, NP_PROMO_MARGIN = 0.048`\n",
    "- **In-Pool InChIKey14 Deduplication + LOTUS Natural Product Candidate Tail Recovery**\n",
]

# 3. Patch Cell 19 and Cell 23 with Precursor Centering, Multi-CE, and Official Tautomer Deduplication
patch_sovereign_match_shield(
    nb,
    tau_gold=0.825,
    lib_tau=0.825,
    k_peaks=4,
    precursor_centering=True,
    multi_ce=True,
    tautomer_dedup=True,
)

# 4. Validate Python AST across all code cells
print("[v92-builder] Validating Python AST across all code cells...")
validate_notebook_ast(nb)
print(f"[v92-builder] AST validation passed cleanly across all {len(nb['cells'])} cells.")

# 5. Write destination notebook
dst_nb = out_dir / 'casmi26-apex-sota-v92-frontier-consensus.ipynb'
with open(dst_nb, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
print(f"[v92-builder] Saved generated notebook to {dst_nb}")

# 6. Write clean kernel metadata
meta = {
    "id": "abhishek6545/casmi26-apex-sota-v92-frontier-consensus",
    "title": "CASMI26 Apex SOTA v92 Frontier Consensus Apex",
    "code_file": "casmi26-apex-sota-v92-frontier-consensus.ipynb",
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
print(f"[v92-builder] Saved metadata to {meta_path}")
