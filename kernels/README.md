# Kaggle Submission Kernels & Notebooks (`kernels/`)

All generated Kaggle notebooks, metadata definitions (`kernel-metadata.json`), and build manifests across the CASMI 2026 campaign are organized cleanly here instead of cluttering the repository root.

---

## Subfolders

### 1. [`final_submissions/`](final_submissions/) — Top-5 & Final Dec 14 Competition Kernels
| Kernel Directory | Model & Submission | Private LB | Public LB |
|---|---|---:|---:|
| [`final_submissions/kaggle_v164_kernel/`](final_submissions/kaggle_v164_kernel/) | [**#1 Best Private (`v164`):** Iter17 Swap D2 + `Ens52MetaRanker` (`ref 59887635`)](../docs/models/01_v164_iter17_swap_d2_ens52.md) | **`0.391`** | `0.521` |
| [`final_submissions/kaggle_v163_kernel/`](final_submissions/kaggle_v163_kernel/) | [**#2 Best Private / Tied #1 Public (`v163`):** Swap D2 Calibrated (`ref 59886566`)](../docs/models/02_v163_iter17_swap_d2_cal.md) | `0.371` | **`0.532`** |
| [`final_submissions/kaggle_v162_kernel/`](final_submissions/kaggle_v162_kernel/) | [**#3 Best Private / Tied #1 Public (`v162`):** Iter17 Control 12-Arch (`ref 59848555`)](../docs/models/03_v162_iter17_control.md) | `0.370` | **`0.532`** |
| [`final_submissions/kaggle_v168_strict_cpu_kernel/`](final_submissions/kaggle_v168_strict_cpu_kernel/) | [**Frontier CPU (`v168`):** SetT79 + Spec2Mol + Class3 Strict Rescue (`ref 59890162`)](../docs/models/06_v168_v169_pending_cpu_frontier.md) | `PENDING` | `PENDING` |
| [`final_submissions/kaggle_v169_cpu_bounded_kernel/`](final_submissions/kaggle_v169_cpu_bounded_kernel/) | [**Frontier CPU (`v169`):** Choice79 Bounded First-Choice Ensemble (`ref 59885817`, `COMPLETE`)](../docs/models/06_v168_v169_pending_cpu_frontier.md) | `0.346` | `0.466` |

### 2. [`history/`](history/) — Full Historical Lineage (`158` Kernel Folders)
Contains all reproducible campaign iterations **`kaggle_v5_kernel/` .. `kaggle_v159_kernel/`** (plus `kaggle_b423_kernel/`, `kaggle_v23_train/`, `kaggle_v41_control/`), including:
- **#4 Best Private (`v156`):** [`history/kaggle_v156_kernel/`](history/kaggle_v156_kernel/) (`0.364` Private / `0.524` Public, `refs 59421298`/`59421303`)
- **#5 Best Private (`v153` / `v154`):** [`history/kaggle_v153_kernel/`](history/kaggle_v153_kernel/) (`0.358` Private / `0.509` Public) & [`history/kaggle_v154_kernel/`](history/kaggle_v154_kernel/) (`0.358` Private / `0.508` Public)

### 3. [`notebooks/`](notebooks/) — Adduct Research Notebooks
- `v25_NH4_only.ipynb` & `v26_NEG_only.ipynb`

---

For complete step-by-step architecture walkthroughs of our Top 5 models, see [`docs/models/README.md`](../docs/models/README.md).
