# Restoring a research checkout

Use this guide to rebuild notebooks and resume development. Full scoring requires the external inputs listed below.

## 1. Files available in Git

| Repository Folder | Preserved Contents |
|---|---|
| **`src/`** | Complete Python library (`core/`, `data/`, `models/`, `search/`, `inference/` including `choice79.py`, `isomer_choice.py`, `kaggle_mm_helpers.py`, `mist_channel.py`) |
| **`scripts/`** | All `700+` versioned kernel builders (`build_v164_kernel.py`, `build_v163_kernel.py`, `build_iter17_kernel.py`, `build_v165_strict_rescue_kernel.py`, `build_choice79_cpu.py`, `build_cpu_ports_v164_v165_v168.py`, `build_sota_submission_kernel.py`), Swarm meta-ranker/Class-3 trainers, and NP holdout evaluators |
| **`bundles/`** | **Selected inference bundles and curated pools:** [`v164_ens52/`](../bundles/v164_ens52/), [`choice79_v169/`](../bundles/choice79_v169/), [`v165_v167_infer/`](../bundles/v165_v167_infer/) (`SetT79` + `Class3DualContrastNet` `60.2 MB`), [`spec2mol_np/`](../bundles/spec2mol_np/) (`127.3 MB` split `.part0/.part1` + `restore_spec2mol_ckpt.py`), `ms2deepscore/`, `reranker_v21_v22/`, `coverage_pubchemlite/`, `theobroma_np_library/`, `mist_ft/`, `v25_gbdt36/` |
| **`kernels/`** | **163 kernel directories and 167 notebooks** across `7` Private/Public score tiers: [`01_rank1_to_3_private_0.370_to_0.391/`](../kernels/01_rank1_to_3_private_0.370_to_0.391/) through [`07_pending_and_unsubmitted/`](../kernels/07_pending_and_unsubmitted/) *(see [`kernels/README.md`](../kernels/README.md) & `185`-row history in [`docs/validation/all_kaggle_submissions_scored_20261215.json`](validation/all_kaggle_submissions_scored_20261215.json))* |
| **`docs/`** | Full documentation hub: [Top-5 Playbook](TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md), standalone model guides ([`docs/models/`](models/README.md)), deep technical chapters ([`docs/techniques/`](techniques/README.md)), campaign & wave reports ([`docs/reports/`](reports/README.md) + `20` wave reports in [`campaign_log/`](reports/campaign_log/)), `265+` JSON receipts & audits ([`docs/validation/`](validation/)), and historical ledgers ([`docs/archive/`](archive/TEST_INFRA.md)) |
| **`tests/`** | Complete `80+` unit, kernel integrity, residual invariant, and 4-tier E2E test suites |

---

## 2. Data dependencies

[Bundle inventory](../bundles/README.md) · [Input registry](DATASETS_AND_REPRODUCTION_GUIDE.md)

### A. Archived model families
- **`abhishek6545/casmi26-meta-ranker-v164`** $\rightarrow$ [`bundles/v164_ens52/`](../bundles/v164_ens52/)
- **`abhishek6545/casmi26-choice79-v169`** $\rightarrow$ [`bundles/choice79_v169/`](../bundles/choice79_v169/)
- **`abhishek6545/casmi26-meta-ranker-v165`–`v167`** $\rightarrow$ [`bundles/v165_v167_infer/`](../bundles/v165_v167_infer/) (`class3_dual_contrast_net.pt`, `meta_arrays.npz`, `meta_models.json.zlib`, `fp_bits_6930.npy`)
- **`abhishek6545/casmi26-spec2mol-np`** $\rightarrow$ [`bundles/spec2mol_np/`](../bundles/spec2mol_np/) (`spec2mol_np_best.pt.part0/1` + `restore_spec2mol_ckpt.py`)
- **`abhishek6545/casmi26-ms2deepscore`**, **`reranker-v21/v22`**, **`coverage-pubchemlite`**, **`theobroma-np-library`**, **`mist-ft`**, **`v25-phase3-gbdt`**, **`mm-helpers`** $\rightarrow$ `bundles/` & [`src/inference/kaggle_mm_helpers.py`](../src/inference/kaggle_mm_helpers.py)

### B. External / Upstream Open-Source & Competition Corpora
- **Competition Data:** `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`, `test.parquet`, `sample_submission.csv`)
- **Upstream Reproduction & Neural Checkpoints:** `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`, `ahmedberatozer/casmi26-dreamsfp-d2`, `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier`, `cosmorin/casmi26-neon-3neural-scorers`, `jnliang/casmi26-scorer-v7..v11`, `prvsiyan/casmi26-fp-models-v6`, `metric/rdkit-2026-3-3-wheel`
- **PubChemLite Curated Source (also mirrored directly in [`bundles/coverage_pubchemlite/`](../bundles/coverage_pubchemlite/)):** Zenodo DOI `10.5281/zenodo.22143470` (`PubChemLite_CCSbase_20260828.csv`, md5 `1dff8bab775b29b4fb5a51239c72a80c`)

---

## 3. Step-by-Step Setup on a Brand-New PC

```powershell
# 1. Clone the repository cleanly
git clone https://github.com/ABHISHEK1139/MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra.git
cd MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra

# 2. Create Python 3.12 virtual environment and install pinned grader-exact packages (rdkit==2026.3.3)
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\pip.exe install -r requirements.txt

# 3. Check the archive, prepare local inputs and run focused tests
.\venv\Scripts\python.exe scripts/verify_archive.py
.\venv\Scripts\python.exe scripts/prepare_offline.py
.\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_v31_residual_rule.py
```

The preparation script reconstructs the 41 original code cells from the v162 archive and verifies the code and mount hashes. The reconstructed parent omits upstream markdown, so its file hash differs. Choice79 checks the exact reconstructed parent hash and the recorded GPU notebook digest. Existing output directories are preserved. Use a fresh checkout to avoid stale experimental files.

To reconstruct the optional Spec2Mol checkpoint, run `python bundles/spec2mol_np/restore_spec2mol_ckpt.py`. The script verifies the combined SHA-256 before writing the file.

## 4. Before removing a working directory

Keep a separate backup of unique raw data, private mounts, scratch experiments, rejected checkpoints and uncommitted worktrees that you need. Git does not contain the full local workspace. A collaborator needs their own access to the competition files, external datasets and third-party checkpoints. Historical mount identifiers may point to changing versions. Never add Kaggle credentials to Git.

[Continue the research](CONTINUING_RESEARCH.md) · [Benchmark results](reports/benchmarks/) · [External inputs](DATASETS_AND_REPRODUCTION_GUIDE.md)
