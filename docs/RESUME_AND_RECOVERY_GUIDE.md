# Resume & Fresh-PC Disaster Recovery Guide

If you delete everything from your local PC and freshly clone this repository later, this guide tells you **exactly what is preserved permanently inside Git**, **which large binaries live externally on Kaggle Private Datasets / public URLs**, and **the step-by-step commands to rebuild and run your environment from zero**.

---

## 1. What Is 100% Preserved Inside Git (`origin/main`)

You can immediately inspect, explain, test, and rebuild the entire codebase after a clean `git clone`:

| Repository Folder | Preserved Contents |
|---|---|
| **`src/`** | Complete Python library (`core/`, `data/`, `models/`, `search/`, `inference/` including `choice79.py`, `isomer_choice.py`, `kaggle_mm_helpers.py`, `mist_channel.py`) |
| **`scripts/`** | All `700+` versioned kernel builders (`build_v164_kernel.py`, `build_v163_kernel.py`, `build_iter17_kernel.py`, `build_v165_strict_rescue_kernel.py`, `build_choice79_cpu.py`, `build_cpu_ports_v164_v165_v168.py`, `build_sota_submission_kernel.py`), Swarm meta-ranker/Class-3 trainers, and NP holdout evaluators |
| **`bundles/`** | Compact trained weights & standalone inference runtimes (`v164_ens52/` = `1.93 MB` #1 Private `0.391` weights + `meta_ranker_infer.py`; `choice79_v169/` = `3.27 MB`; `v165_v167_infer/` = `~20 MB` `SetT79` weights + `fp_bits_6930.npy` + `meta_ranker_infer_v2.py`; `v25_gbdt36/` = `384 KB`) |
| **`kernels/`** | Score-sorted Kaggle packages across 7 tiers: [`01_rank1_to_3_private_0.370_to_0.391/`](../kernels/01_rank1_to_3_private_0.370_to_0.391/), [`02_zenith_private_0.367_to_0.368/`](../kernels/02_zenith_private_0.367_to_0.368/), [`03_frontier_private_0.360_to_0.364/`](../kernels/03_frontier_private_0.360_to_0.364/), [`04_strong_private_0.355_to_0.359/`](../kernels/04_strong_private_0.355_to_0.359/), [`05_baseline_private_0.290_to_0.354/`](../kernels/05_baseline_private_0.290_to_0.354/), `06_...`, and [`07_pending_and_unsubmitted/`](../kernels/07_pending_and_unsubmitted/) |
| **`docs/`** | Full documentation hub: [Top-5 Playbook](TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md), standalone model guides ([`docs/models/`](models/README.md)), deep technical chapters ([`docs/techniques/`](techniques/README.md)), campaign & wave reports ([`docs/reports/`](reports/README.md) + `20` wave reports in [`campaign_log/`](reports/campaign_log/)), `265+` JSON receipts & audits ([`docs/validation/`](validation/)), and historical ledgers ([`docs/archive/`](archive/TEST_INFRA.md)) |
| **`tests/`** | Complete `80+` unit, kernel integrity, residual invariant, and 4-tier E2E test suites |

---

## 2. Large Binaries Intentionally Excluded From Git (Stored on Kaggle)

GitHub rejects files `> 100 MB` (and `artifacts/`, `*.parquet`, `*.pt`, `*.pkl`, `kaggle.json` stay gitignored). Those heavy datasets and model checkpoints live on **Kaggle** under your private account (`abhishek6545`) and the public competition/author datasets:

### A. Your Private Uploaded Datasets (`abhishek6545/*` on Kaggle)
- **`abhishek6545/casmi26-meta-ranker-v164`** — `#1` Private `0.391` bundle *(also backed up directly inside Git at `bundles/v164_ens52/`!)*
- **`abhishek6545/casmi26-choice79-v169`** — `Choice79` model bundle *(also backed up inside Git at `bundles/choice79_v169/`!)*
- **`abhishek6545/casmi26-meta-ranker-v165`**, **`casmi26-meta-ranker-v166`**, **`casmi26-meta-ranker-v167`** — `SetT79` (`meta_arrays.npz`, `meta_models.json.zlib` *(backed up directly in Git at `bundles/v165_v167_infer/`)*) + heavy `80 MB` `class3_dual_contrast_net.pt` on Kaggle
- **`abhishek6545/casmi26-spec2mol-np`**, **`casmi26-ms2deepscore`**, **`casmi26-coverage-pubchemlite`**, **`casmi26-mm-helpers`**, **`casmi26-theobroma-np-library`**, **`casmi26-v25-phase3-gbdt`**, **`casmi26-stage6-candidates`**

### B. External / Upstream Public Kaggle & Zenodo Dependencies
- **Competition Data:** `enveda-CASMI26-molecule-id-mass-spectra` (`train.parquet`, `test.parquet`, `sample_submission.csv`)
- **Upstream Reproduction & Neural Checkpoints:** `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`, `ahmedberatozer/casmi26-dreamsfp-d2`, `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier`, `cosmorin/casmi26-neon-3neural-scorers`, `jnliang/casmi26-scorer-v7..v11`, `prvsiyan/casmi26-fp-models-v6`, `metric/rdkit-2026-3-3-wheel`
- **PubChemLite Curated Source (re-curatable via `scripts/curate_pubchemlite_coverage.py`):** Zenodo DOI `10.5281/zenodo.22143470` (`PubChemLite_CCSbase_20260828.csv`, md5 `1dff8bab775b29b4fb5a51239c72a80c`)

*(Important: Never delete or switch your `abhishek6545` private Kaggle datasets/kernels if you want to restore those checkpoints or re-run competition submissions later!)*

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

# 3. Verify all core tests run cleanly (note: Kaggle parquet/checkpoint tests auto-skip unless artifacts/ populated)
.\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_v31_residual_rule.py

# 4. Restore Kaggle API credentials (NEVER commit kaggle.json to Git!)
# Place your kaggle.json in %USERPROFILE%\.kaggle\kaggle.json

# 5. (Optional) Re-download upstream competition data & notebooks into artifacts/
.\venv\Scripts\kaggle.exe competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p artifacts/
.\venv\Scripts\kaggle.exe kernels pull cosmorin/how-to-reach-silver-casmi26-0-532-reproduction -p artifacts/ref_kernels/casmi_20261214/3 -m
.\venv\Scripts\kaggle.exe datasets download -d abhishek6545/casmi26-meta-ranker-v164 -p artifacts/swarm_v164_bundle --unzip
.\venv\Scripts\kaggle.exe datasets download -d abhishek6545/casmi26-meta-ranker-v167 -p artifacts/swarm_v167_bundle --unzip
.\venv\Scripts\kaggle.exe datasets download -d abhishek6545/casmi26-choice79-v169 -p artifacts/choice79_v169 --unzip
```

---

## 4. What To Double-Check Before Deleting Your Local Folder
1. Confirm `git status` is clean (`git push` already succeeded with `origin/main` up to date).
2. Keep your **`kaggle.json`** API credential safely backed up outside the workspace (for example in `C:\Users\<user>\.kaggle\kaggle.json` or a password manager — it is intentionally excluded from Git).
3. If you trained any custom `.pt` weights locally in `artifacts/fp_models/` (`fp_single_aug.pt`, etc.) or `artifacts/ms2deepscore/` (`ms2deepscore_clean_library.pt`) that you didn't confirm are already uploaded to your Kaggle private datasets (`abhishek6545/casmi26-ms2deepscore`, etc.), verify on Kaggle (`kaggle datasets files abhishek6545/...`) before wiping local `artifacts/`.
