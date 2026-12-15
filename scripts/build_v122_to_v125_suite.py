"""Comprehensive Builder Script for CASMI 2026 Apex SOTA v122 - v125 Suite.

Generates 4 distinct, orthogonal, and highly competitive submission kernels:
  - v122: 20 Train Anchors Spectral Network (L1-1.1.0 Arm D, K=20)
  - v123: FR 3-25 Learned Fragment Re-Ranker (ranks 1-2 locked, W=3.0)
  - v124: UNIQ Test-Set Dispute Resolution Overlay (train.parquet MS/MS dispute resolution)
  - v125: Grand SOTA Zenith (20 Anchors + FR 3-25 + UNIQ + Calibrated MEGx)
"""
from __future__ import annotations

import ast
import copy
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Reference base notebooks
MATHLETE_NB_PATH = ROOT / "artifacts" / "ref_kernels" / "mathleteutd_anchors" / "casmi26-0-495-network-20-train-anchors.ipynb"
GOODPJW_NB_PATH = ROOT / "artifacts" / "ref_kernels" / "goodpjw2008_enveda-casmi-stack-uniq-probes-lb-0-495" / "enveda-casmi-stack-uniq-probes-lb-0-495.ipynb"

# Standard Datasets
BASE_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "taeyangg4/casmi26-extlib-gnps-full",
    "metric/rdkit-2026-3-3-wheel"
]

CALIBRATED_MEGX_CODE = '''# ===== Calibrated MEGx Secondary Metabolite Natural Product Prior =====
def _megx_prior_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import os, glob, time, json
    import pandas as pd
    from rdkit import Chem

    t0 = time.time()
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp):
        return
    megx_files = sorted(glob.glob(inp + '/**/analyticon_megx.parquet', recursive=True))
    if not megx_files:
        print('[megx-prior] analyticon_megx.parquet not found; skipped')
        return

    df_megx = pd.read_parquet(megx_files[0], columns=['key14'])
    megx_keys = set(df_megx['key14'].astype(str))
    print(f'[megx-prior] Loaded {len(megx_keys)} unique MEGx natural product keys.', flush=True)

    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lib_max = {}
    ev_path = os.path.join(work, 'frozen_candidate_evidence.parquet')
    if os.path.exists(ev_path):
        try:
            ev = pd.read_parquet(ev_path, columns=['molecule_id', 'library_max'])
            lib_max = {str(m): float(v) for m, v in ev.groupby('molecule_id', sort=False).library_max.first().items()}
        except Exception:
            pass

    _mk = {}
    def get_k14(s):
        if s not in _mk:
            mol = Chem.MolFromSmiles(s)
            _mk[s] = Chem.MolToInchiKey(mol)[:14] if mol is not None else ''
        return _mk[s]

    promoted = 0
    new_smiles = []
    for mid, s_str in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        smis = [s for s in str(s_str).split(';') if s]
        if len(smis) <= 1:
            new_smiles.append(s_str)
            continue

        has_shield = lib_max.get(mid, 0.0) >= 0.85
        r1 = smis[0]
        tail = smis[1:]

        megx_matches = [s for s in tail if get_k14(s) in megx_keys]
        non_matches = [s for s in tail if get_k14(s) not in megx_keys]

        if megx_matches:
            # Preserve Rank 1 unconditionally if shielded
            if not has_shield and get_k14(r1) not in megx_keys and len(tail) > 0:
                if get_k14(tail[0]) in megx_keys:
                    r1, tail[0] = tail[0], r1
                    promoted += 1
            new_tail = megx_matches + non_matches
            smis = [r1] + new_tail

        new_smiles.append(';'.join(smis[:25]))

    sub['smiles'] = new_smiles
    sub.to_csv(sp, index=False)
    print(f'[megx-prior] Completed: {promoted} swaps, updated ranking written to {sp} in {time.time()-t0:.1f}s.', flush=True)

try:
    if globals().get('PIPELINE_DONE'):
        _megx_prior_overlay()
    else:
        print('[megx-prior] fast commit; skipped')
except Exception as e:
    import traceback
    traceback.print_exc()
    print('[megx-prior] failed; existing submission preserved.')
'''

def extract_uniq_cell():
    with open(GOODPJW_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)
    return copy.deepcopy(nb["cells"][41])

def build_v122():
    """Build v122: 20 Train Anchors Spectral Network."""
    target_dir = ROOT / "kernels/03_frontier_private_0.360_to_0.364/kaggle_v122_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v122-20-train-anchors"
    title = "CASMI26 Apex SOTA v122 20 Train Anchors"
    nb_path = target_dir / "casmi26-apex-sota-v122-20-train-anchors.ipynb"

    with open(MATHLETE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Filter out trailing FR 3-25 and P5 tail cells (cells >= 26)
    new_cells = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if i >= 26 and any(k in src for k in ["_f3_", "_p5_", "FR 3-25", "P5 tail"]):
            continue
        new_cells.append(c)

    nb["cells"] = new_cells
    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = [
        "# 🏆 [Apex SOTA v122] CASMI26: 20 Train Anchors Spectral Network\n",
        "**Stack:** 20-Train-Anchors Spectral Network (L1-1.1.0 Arm D: 20 known-structure train nodes, "
        "precursor mass-difference edge weights, 2 propagation steps, lock_rank1=True) + "
        "Dual-Band External Library Rank-1 Promotion (taeyangg4/casmi26-extlib-gnps-full) + "
        "Sovereign Match Shield (lib_max >= 0.85) + RDKit 2026.03.3 key14 Deduplication.\n"
    ]

    # Validate AST on code cells
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "code":
            src = "".join(c["source"])
            ast.parse(src)

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": BASE_DATASETS,
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v122 at {nb_path} ({len(nb['cells'])} cells)")


def build_v123():
    """Build v123: FR 3-25 Learned Fragment Re-Ranker on top of 20-Train-Anchors."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v123_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v123-fr-3-25-learned-fragment"
    title = "CASMI26 Apex SOTA v123 FR 3 25 Learned Fragment"
    nb_path = target_dir / "casmi26-apex-sota-v123-fr-3-25-learned-fragment.ipynb"

    with open(MATHLETE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # v123 keeps 20 Train Anchors + FR 3-25 (removes P5 tail for clean ablation)
    new_cells = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if i >= 28 and any(k in src for k in ["_p5_", "P5 tail"]):
            continue
        new_cells.append(c)

    nb["cells"] = new_cells
    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = [
        "# 🏆 [Apex SOTA v123] CASMI26: FR 3-25 Learned Fragment Re-Ranker\n",
        "**Stack:** 20 Train Anchors Network + FR 3-25 Learned Fragment Re-Ranker (FRNet weights on train set, "
        "W=3.0, ranks 1-2 strictly locked, ranks 3-25 re-ordered) + "
        "Dual-Band External Library Rank-1 Promotion + Sovereign Match Shield + RDKit 2026.03.3 key14 Dedup.\n"
    ]

    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            ast.parse("".join(c["source"]))

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": BASE_DATASETS + ["taeyangg4/casmi26-fr3to25-clean"],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v123 at {nb_path} ({len(nb['cells'])} cells)")


def build_v124():
    """Build v124: UNIQ Test-Set Dispute Resolution Overlay."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v124_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v124-uniq-dispute-resolution"
    title = "CASMI26 Apex SOTA v124 UNIQ Dispute Resolution"
    nb_path = target_dir / "casmi26-apex-sota-v124-uniq-dispute-resolution.ipynb"

    with open(MATHLETE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Remove P5 tail, keep 20-anchors and FR 3-25, append UNIQ overlay
    new_cells = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if i >= 28 and any(k in src for k in ["_p5_", "P5 tail"]):
            continue
        new_cells.append(c)

    uniq_cell = extract_uniq_cell()
    new_cells.append(uniq_cell)

    nb["cells"] = new_cells
    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = [
        "# 🏆 [Apex SOTA v124] CASMI26: UNIQ Test-Set Dispute Resolution Overlay\n",
        "**Stack:** 20 Train Anchors Network + FR 3-25 Learned Fragment Re-Ranker + "
        "UNIQ Multi-Claimant Collision Resolution (e_owner >= 0.60, delta >= 0.05 against train.parquet reference MS/MS) + "
        "Dual-Band External Library Rank-1 Promotion + Sovereign Match Shield + RDKit 2026.03.3 key14 Dedup.\n"
    ]

    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            ast.parse("".join(c["source"]))

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": BASE_DATASETS + ["taeyangg4/casmi26-fr3to25-clean"],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v124 at {nb_path} ({len(nb['cells'])} cells)")


def build_v125():
    """Build v125: Grand SOTA Zenith (20 Anchors + FR 3-25 + UNIQ + Calibrated MEGx)."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v125-grand-sota-zenith"
    title = "CASMI26 Apex SOTA v125 Grand SOTA Zenith"
    nb_path = target_dir / "casmi26-apex-sota-v125-grand-sota-zenith.ipynb"

    with open(MATHLETE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Keep 20-anchors and FR 3-25, append UNIQ overlay, then append Calibrated MEGx
    new_cells = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if i >= 28 and any(k in src for k in ["_p5_", "P5 tail"]):
            continue
        new_cells.append(c)

    # Append UNIQ
    uniq_cell = extract_uniq_cell()
    new_cells.append(uniq_cell)

    # Append MEGx Prior
    megx_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_MEGX_CODE.split("\n")]
    }
    new_cells.append(megx_cell)

    nb["cells"] = new_cells
    nb["cells"][0]["cell_type"] = "markdown"
    nb["cells"][0]["source"] = [
        "# 🏆 [Apex SOTA v125 Grand SOTA Zenith] CASMI26: Grand Synergy\n",
        "**Stack:** 20-Train-Anchors Spectral Network (L1-1.1.0 Arm D, K=20) + "
        "FR 3-25 Learned Fragment Re-Ranker (ranks 1-2 locked, W=3.0) + "
        "UNIQ Multi-Claimant Collision Resolution (e_owner >= 0.60, delta >= 0.05) + "
        "AnalytiCon MEGx Secondary Metabolite Natural Product Prior + "
        "Dual-Band External Library Rank-1 Promotion + Sovereign Match Shield + RDKit 2026.03.3 key14 Dedup.\n"
    ]

    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            ast.parse("".join(c["source"]))

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)

    meta = {
        "id": slug,
        "title": title,
        "code_file": nb_path.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "chemistry"],
        "dataset_sources": BASE_DATASETS + [
            "taeyangg4/casmi26-fr3to25-clean",
            "hoowoo/casmi26-analyticon-megx"
        ],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v125 at {nb_path} ({len(nb['cells'])} cells)")


def main():
    print("Building CASMI 2026 Apex SOTA v122 - v125 kernels...")
    build_v122()
    build_v123()
    build_v124()
    build_v125()
    print("ALL 4 KERNELS BUILT AND VALIDATED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
