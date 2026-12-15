# Resume & Fresh-PC Disaster Recovery Guide

If you delete everything from your local PC and freshly clone this repository later, this guide tells you **exactly what is preserved permanently inside Git**, **which large binaries live externally on Kaggle Private Datasets / public URLs**, and **the step-by-step commands to rebuild and run your environment from zero**.

---

## 1. What Is 100% Preserved Inside Git (`origin/main`)

You can immediately inspect, explain, test, and rebuild the entire codebase after a clean `git clone`:

| Repository Folder | Preserved Contents |
|---|---|
| **`src/`** | Complete Python library (`core/`, `data/`, `models/`, `search/`, `inference/` including `choice79.py`, `isomer_choice.py`, `kaggle_mm_helpers.py`, `mist_channel.py`) |
| **`scripts/`** | All `700+` versioned kernel builders (`build_v164_kernel.py`, `build_v163_kernel.py`, `build_iter17_kernel.py`, `build_v165_strict_rescue_kernel.py`, `build_choice79_cpu.py`, `build_cpu_ports_v164_v165_v168.py`, `build_sota_submission_kernel.py`), Swarm meta-ranker/Class-3 trainers, and NP holdout evaluators |
| **`bundles/`** | **100% of your custom trained models, weights & curated NP pools (`~315 MB`, zero Kaggle dependency):** [`v164_ens52/`](../bundles/v164_ens52/), [`choice79_v169/`](../bundles/choice79_v169/), [`v165_v167_infer/`](../bundles/v165_v167_infer/) (`SetT79` + `Class3DualContrastNet` `60.2 MB`), [`spec2mol_np/`](../bundles/spec2mol_np/) (`127.3 MB` split `.part0/.part1` + `restore_spec2mol_ckpt.py`), `ms2deepscore/`, `reranker_v21_v22/`, `coverage_pubchemlite/`, `theobroma_np_library/`, `mist_ft/`, `v25_gbdt36/` |
| **`kernels/`** | **All `165` Kaggle kernels/notebooks** across `7` Private/Public score tiers: [`01_rank1_to_3_private_0.370_to_0.391/`](../kernels/01_rank1_to_3_private_0.370_to_0.391/) through [`07_pending_and_unsubmitted/`](../kernels/07_pending_and_unsubmitted/) *(see [`kernels/README.md`](../kernels/README.md) & `185`-row history in [`docs/validation/all_kaggle_submissions_scored_20261215.json`](validation/all_kaggle_submissions_scored_20261215.json))* |
| **`docs/`** | Full documentation hub: [Top-5 Playbook](TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md), standalone model guides ([`docs/models/`](models/README.md)), deep technical chapters ([`docs/techniques/`](techniques/README.md)), campaign & wave reports ([`docs/reports/`](reports/README.md) + `20` wave reports in [`campaign_log/`](reports/campaign_log/)), `265+` JSON receipts & audits ([`docs/validation/`](validation/)), and historical ledgers ([`docs/archive/`](archive/TEST_INFRA.md)) |
| **`tests/`** | Complete `80+` unit, kernel integrity, residual invariant, and 4-tier E2E test suites |

---

## 2. Zero-Kaggle-Dependency Custom Assets vs. Open-Source External Data

- **100% of YOUR custom trained weights, scripts, research & curated NP libraries live directly inside GitHub (`bundles/`, `src/`, `scripts/`, `kernels/`, `docs/`):** you do **not** depend on Kaggle keeping your private datasets (`v164`, `v165–v167`, `v169`, `Spec2Mol-NP`, `MS2DeepScore`, `Reranker v21/v22`, `MIST-FT`, `Theobroma`, `PubChemLite curated`, `v25`) online. After cloning, run `python bundles/spec2mol_np/restore_spec2mol_ckpt.py` to reassemble `spec2mol_np_best.pt` (`127.3 MB`) with SHA256 verification.
- **Only upstream open-source / raw competition corpora stay external** (`enveda-CASMI26` raw parquets, `stage6-candidates`, and public author checkpoints like `dreamsfp-d2`, `iceberg`, `glacier`, `fp-models-v6`, `neon-3neural-scorers`).

### A. Your Custom Datasets (All Mirrored Inside Git `bundles/`)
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
