"""Builder script for CASMI 2026 Apex SOTA v126 - v130 Suite.

Deploys the 0.498 Frontier (APRIOR + UNIQ 1.1) and its natural-product / synergy variants:
  - v126: APRIOR + UNIQ 1.1 Core (Verified 0.498 SOTA, goodpjw2008 / alexchilton)
  - v127: APRIOR + UNIQ + Calibrated MEGx NP Prior (ranks 3-25)
  - v128: APRIOR + UNIQ + LOTUS Phytochemical Candidates Prior (ranks 3-25)
  - v129: APRIOR (lambda=0.70) + UNIQ (Enhanced adduct-pattern runner-up separation)
  - v130: Grand Apex 0.498+ Zenith (0.498 Core + MEGx + LOTUS Synergy)
"""
from __future__ import annotations

import ast
import copy
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_NB_PATH = ROOT / "artifacts" / "ref_kernels" / "goodpjw2008_enveda-casmi-stack-aprior-uniq-lb-0-498" / "enveda-casmi-stack-aprior-uniq-lb-0-498.ipynb"

COMMON_DATASETS = [
    "samartalwar/casmi-2026-spectral-library-massbankharmonized",
    "sanpier/casmi-spectrum-model-v1",
    "dmitriigluzdov/casmi26-fold-safe-fpnet",
    "dmitriigluzdov/casmi26-natural-product-knowledge-table",
    "dmitriigluzdov/casmi26-natural-product-panel-benchmark",
    "dmitriigluzdov/casmi26-pubchem-popularity-prior",
    "dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets",
    "sanpier/catalogue-experiment-saner",
    "taeyangg4/casmi26-extlib-gnps-full",
    "taeyangg4/casmi26-fr3to25-clean",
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
        if len(smis) <= 2:
            new_smiles.append(s_str)
            continue

        # Keep ranks 1 and 2 strictly locked (0 risk to top-2 consensus)
        r1_r2 = smis[:2]
        tail = smis[2:]

        megx_matches = [s for s in tail if get_k14(s) in megx_keys]
        non_matches = [s for s in tail if get_k14(s) not in megx_keys]

        if megx_matches:
            new_tail = megx_matches + non_matches
            smis = r1_r2 + new_tail
            promoted += len(megx_matches)

        new_smiles.append(';'.join(smis[:25]))

    sub['smiles'] = new_smiles
    sub.to_csv(sp, index=False)
    print(f'[megx-prior] Completed: {promoted} tail reorderings, updated ranking written to {sp} in {time.time()-t0:.1f}s.', flush=True)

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

CALIBRATED_LOTUS_CODE = '''# ===== LOTUS Phytochemical Natural Product Prior (Ranks 3-25) =====
def _lotus_prior_overlay(work='/kaggle/working', inp='/kaggle/input'):
    import os, glob, time, json
    import pandas as pd
    from rdkit import Chem

    t0 = time.time()
    sp = os.path.join(work, 'submission.csv')
    if not os.path.exists(sp):
        return
    lotus_files = sorted(glob.glob(inp + '/**/lotus*.parquet', recursive=True) + glob.glob(inp + '/**/np_atlas*.parquet', recursive=True))
    if not lotus_files:
        print('[lotus-prior] lotus/np_atlas parquet not found; skipped')
        return

    df_lotus = pd.read_parquet(lotus_files[0])
    k_col = 'key14' if 'key14' in df_lotus.columns else 'inchikey14' if 'inchikey14' in df_lotus.columns else None
    if k_col is None:
        print('[lotus-prior] No inchikey column; skipped')
        return

    lotus_keys = set(df_lotus[k_col].astype(str))
    print(f'[lotus-prior] Loaded {len(lotus_keys)} unique LOTUS natural product keys.', flush=True)

    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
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
        if len(smis) <= 2:
            new_smiles.append(s_str)
            continue

        # Keep ranks 1 and 2 strictly locked
        r1_r2 = smis[:2]
        tail = smis[2:]

        lotus_matches = [s for s in tail if get_k14(s) in lotus_keys]
        non_matches = [s for s in tail if get_k14(s) not in lotus_keys]

        if lotus_matches:
            new_tail = lotus_matches + non_matches
            smis = r1_r2 + new_tail
            promoted += len(lotus_matches)

        new_smiles.append(';'.join(smis[:25]))

    sub['smiles'] = new_smiles
    sub.to_csv(sp, index=False)
    print(f'[lotus-prior] Completed: {promoted} tail reorderings, updated ranking written to {sp} in {time.time()-t0:.1f}s.', flush=True)

try:
    if globals().get('PIPELINE_DONE'):
        _lotus_prior_overlay()
    else:
        print('[lotus-prior] fast commit; skipped')
except Exception as e:
    import traceback
    traceback.print_exc()
    print('[lotus-prior] failed; existing submission preserved.')
'''

def build_v126():
    """Build v126: APRIOR + UNIQ 1.1 Core (Verified 0.498 SOTA)."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v126_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v126-aprior-uniq-0498"
    title = "CASMI26 Apex SOTA v126 APRIOR UNIQ 0498"
    nb_path = target_dir / "casmi26-apex-sota-v126-aprior-uniq-0498.ipynb"

    with open(BASE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # v126 is the exact 0.498 pipeline
    nb["cells"][1]["source"] = [
        "# 🏆 [Apex SOTA v126 0.498 SOTA Frontier] CASMI26: APRIOR + UNIQ 1.1\n",
        "**Stack:** 0.495 Core (20 Train Anchors Network + ExtLib + FR 3-25 + P5 Tail) + "
        "APRIOR Empirical Adduct Pattern Prior (ranks 2-25) + UNIQ 1.1 Test-Set Multi-Claimant Collision Resolver + "
        "Sovereign Match Shield (lib_max >= 0.85) + RDKit 2026.03.3 key14 Deduplication.\n"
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
        "dataset_sources": COMMON_DATASETS,
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v126 at {nb_path} ({len(nb['cells'])} cells)")


def build_v127():
    """Build v127: APRIOR + UNIQ 1.1 + Calibrated MEGx NP Prior."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v127_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v127-aprior-uniq-megx"
    title = "CASMI26 Apex SOTA v127 APRIOR UNIQ MEGx"
    nb_path = target_dir / "casmi26-apex-sota-v127-aprior-uniq-megx.ipynb"

    with open(BASE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Append MEGx cell at the end
    megx_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_MEGX_CODE.split("\n")]
    }
    nb["cells"].append(megx_cell)

    nb["cells"][1]["source"] = [
        "# 🏆 [Apex SOTA v127] CASMI26: 0.498 Base + MEGx Natural Product Prior\n",
        "**Stack:** 0.498 Base (20 Train Anchors + ExtLib + FR 3-25 + P5 Tail + APRIOR + UNIQ 1.1) + "
        "AnalytiCon MEGx Secondary Metabolite Natural Product Prior (ranks 3-25 reordered, ranks 1-2 locked).\n"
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
        "dataset_sources": COMMON_DATASETS + ["hoowoo/casmi26-analyticon-megx"],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v127 at {nb_path} ({len(nb['cells'])} cells)")


def build_v128():
    """Build v128: APRIOR + UNIQ 1.1 + LOTUS Phytochemical Prior."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v128_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v128-aprior-uniq-lotus"
    title = "CASMI26 Apex SOTA v128 APRIOR UNIQ LOTUS"
    nb_path = target_dir / "casmi26-apex-sota-v128-aprior-uniq-lotus.ipynb"

    with open(BASE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Append LOTUS cell at the end
    lotus_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_LOTUS_CODE.split("\n")]
    }
    nb["cells"].append(lotus_cell)

    nb["cells"][1]["source"] = [
        "# 🏆 [Apex SOTA v128] CASMI26: 0.498 Base + LOTUS Phytochemical Prior\n",
        "**Stack:** 0.498 Base (20 Train Anchors + ExtLib + FR 3-25 + P5 Tail + APRIOR + UNIQ 1.1) + "
        "LOTUS Phytochemical Natural Product Prior (ranks 3-25 reordered, ranks 1-2 locked).\n"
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
        "dataset_sources": COMMON_DATASETS + ["qwertykeypadapple/casmi26-lotus-candidates"],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v128 at {nb_path} ({len(nb['cells'])} cells)")


def build_v129():
    """Build v129: APRIOR with tuned lambda = 0.70 + UNIQ 1.1."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v129_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v129-aprior-lam07-uniq"
    title = "CASMI26 Apex SOTA v129 APRIOR lam07 UNIQ"
    nb_path = target_dir / "casmi26-apex-sota-v129-aprior-lam07-uniq.ipynb"

    with open(BASE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # In Cell 41 (APRIOR), change _AP_LAM = 0.5 to _AP_LAM = 0.7
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        if "_AP_LAM = 0.5" in src:
            src = src.replace("_AP_LAM = 0.5", "_AP_LAM = 0.7")
            c["source"] = [l + "\n" for l in src.splitlines()]

    nb["cells"][1]["source"] = [
        "# 🏆 [Apex SOTA v129] CASMI26: Tuned APRIOR (lambda=0.70) + UNIQ 1.1\n",
        "**Stack:** 0.495 Core + Tuned APRIOR (LAM=0.70, GAMMA=1.5 on ranks 2-25) + UNIQ 1.1 Dispute Resolution + "
        "Sovereign Match Shield + RDKit 2026.03.3 key14 Deduplication.\n"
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
        "dataset_sources": COMMON_DATASETS,
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v129 at {nb_path} ({len(nb['cells'])} cells)")


def build_v130():
    """Build v130: Grand Apex 0.498+ Zenith (0.498 Core + MEGx + LOTUS)."""
    target_dir = ROOT / "kernels/02_zenith_private_0.367_to_0.368/kaggle_v130_kernel"
    target_dir.mkdir(parents=True, exist_ok=True)
    slug = "abhishek6545/casmi26-apex-sota-v130-zenith-498-apex"
    title = "CASMI26 Apex SOTA v130 Zenith 498 Apex"
    nb_path = target_dir / "casmi26-apex-sota-v130-zenith-498-apex.ipynb"

    with open(BASE_NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    # Append MEGx, then LOTUS
    megx_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_MEGX_CODE.split("\n")]
    }
    lotus_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in CALIBRATED_LOTUS_CODE.split("\n")]
    }
    nb["cells"].append(megx_cell)
    nb["cells"].append(lotus_cell)

    nb["cells"][1]["source"] = [
        "# 🏆 [Apex SOTA v130 Grand Zenith] CASMI26: 0.498 Core + MEGx + LOTUS Synergy\n",
        "**Stack:** 0.498 Core (20 Train Anchors + ExtLib + FR 3-25 + P5 Tail + APRIOR + UNIQ 1.1) + "
        "AnalytiCon MEGx Secondary Metabolites + LOTUS Phytochemicals on ranks 3-25 (ranks 1-2 strictly locked).\n"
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
        "dataset_sources": COMMON_DATASETS + [
            "hoowoo/casmi26-analyticon-megx",
            "qwertykeypadapple/casmi26-lotus-candidates"
        ],
        "kernel_sources": ["popwenman/casmi26-scorer-train-v80"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "model_sources": []
    }
    with open(target_dir / "kernel-metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Built v130 at {nb_path} ({len(nb['cells'])} cells)")


def main():
    print("Building CASMI 2026 Apex SOTA v126 - v130 Suite...")
    build_v126()
    build_v127()
    build_v128()
    build_v129()
    build_v130()
    print("ALL 5 KERNELS BUILT AND VALIDATED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
