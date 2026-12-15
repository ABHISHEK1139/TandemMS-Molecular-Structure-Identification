<div align="center">

# MoleculeID-MS · CASMI 2026 MS/MS Structure Identification

**End-to-End Tandem Mass Spectrometry ($\text{MS/MS} \rightarrow \text{SMILES}$) Identification, Multi-Channel Neural + Physics Fusion & Ranked Model Playbook**

**Highest Verified Kaggle Scores:** **`0.391` Private LB MRR@25** (`v164` — `+0.021` over `v162` control `0.370`) · **`0.532` Public LB MRR@25** (`v162` / `v163`)

[![Private LB](https://img.shields.io/badge/Best_Private_LB-0.391_MRR%4025_(v164)-10B981?style=for-the-badge&logo=kaggle&logoColor=white)](docs/models/01_v164_iter17_swap_d2_ens52.md)
[![Public LB](https://img.shields.io/badge/Best_Public_LB-0.532_MRR%4025_(v162%2Fv163)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](docs/models/02_v163_iter17_swap_d2_cal.md)
[![Total Gain](https://img.shields.io/badge/Total_Gain-%2B0.413_Public_%7C_%2B0.272_Private-6366F1?style=for-the-badge)](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)
[![Validation Archive](https://img.shields.io/badge/Experiments-150%2B_Validation_Logs-F59E0B?style=for-the-badge)](docs/validation/)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_Accelerated-EE4C2C?logo=pytorch&logoColor=white)](src/models/)
[![RDKit](https://img.shields.io/badge/RDKit-2026.03.3_Metric_Parity-22C55E)](src/core/adducts.py)
[![Tests](https://img.shields.io/badge/Test_Suite-80%2B_Test_Files_%7C_4--Tier_E2E-16A34A)](docs/archive/TEST_INFRA.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-94A3B8)](LICENSE)

</div>

---

## Top Models Ranked Strictly by Private & Public LB Scores (`docs/models/`)

Every model and kernel folder in [`kernels/`](kernels/README.md) is **organized into `7` score tiers strictly by verified Private LB (primary) and Public LB (secondary) MRR@25** across all `189` Kaggle submissions ([`all_kaggle_submissions_scored_20261215.json`](docs/validation/all_kaggle_submissions_scored_20261215.json)):

| Rank | Model Version (Full Guide) | Score-Sorted Kernel Notebook | Private LB | Public LB | Kaggle Ref | Builder Script |
|---:|---|---|---:|---:|---|---|
| **#1** | [**`v164` Iter17 Swap D2 + `Ens52`**](docs/models/01_v164_iter17_swap_d2_ens52.md) | [`01_.../kaggle_v164_kernel`](kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v164_kernel/casmi26-v164-iter17-swap-d2-ens52.ipynb) | **`0.391`** | `0.521` | `59887635` | [`build_v164_kernel.py`](scripts/build_v164_kernel.py) |
| **#2** | [**`v163` Iter17 Swap D2 Cal**](docs/models/02_v163_iter17_swap_d2_cal.md) | [`01_.../kaggle_v163_kernel`](kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v163_kernel/casmi26-v163-iter17-swap-d2-cal.ipynb) | **`0.371`** | **`0.532`** | `59886566` | [`build_v163_kernel.py`](scripts/build_v163_kernel.py) |
| **#3** | [**`v162` Iter17 Control (12-Arch)**](docs/models/03_v162_iter17_control.md) | [`01_.../kaggle_v162_kernel`](kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v162_kernel/casmi26-v162-iter17-control.ipynb) | **`0.370`** | **`0.532`** | `59848555` | [`build_iter17_kernel.py`](scripts/build_iter17_kernel.py) |
| **#4** | [**`v126–v134` `APRIOR + UNIQ 1.1 + E270`**](docs/models/08_v126_to_v134_aprior_uniq_zenith.md) | [`02_.../kaggle_v134_kernel` (`9` kernels)](kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel/casmi26-apex-sota-v134-aprior-uniq-smax040.ipynb) | **`0.368`** | `0.499` / `0.498` | `58775134` | [`build_v131_to_v135_suite.py`](scripts/build_v131_to_v135_suite.py) |
| **#5** | [**`v123–v125` `FR 3–25` + `20 Anchors` + `UNIQ`**](docs/models/09_v123_to_v125_fr325_anchors.md) | [`02_.../kaggle_v125_kernel` (`3` kernels)](kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel/casmi26-apex-sota-v125-grand-sota-zenith.ipynb) | **`0.367`** | `0.492` | `58591145` | [`build_v122_to_v125_suite.py`](scripts/build_v122_to_v125_suite.py) |
| **#6 (Pub #2)** | [**`v156` / `v158` Frontier Replay**](docs/models/04_v156_frontier_replay.md) | [`03_.../kaggle_v156_kernel`](kernels/03_frontier_private_0.360_to_0.364/kaggle_v156_kernel/casmi26-v156-frontier-524-replay.ipynb) | **`0.364`** | `0.524` | `59421298` / `59604345` | [`build_sota_submission_kernel.py`](scripts/build_sota_submission_kernel.py) |
| **Pub Anchor** | [**`v153` / `v154` Virtual NP Anchor**](docs/models/05_v153_v154_virtual_np_anchor.md) | [`04_.../kaggle_v153`](kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel/casmi26-sota-v153-trainret-mp4-monotonic.ipynb) / [`v154`](kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel/casmi26-sota-v154-rr8-lock1-alpha050.ipynb) | **`0.358`** | `0.509` / `0.508` | `59316032` / `59316475` | [`build_v151_to_v155_suite.py`](scripts/build_v151_to_v155_suite.py) |
| **CPU Frontier** | [**`v169` (`0.346`/`0.466`) & `v168` (`TIMEOUT`)**](docs/models/06_v168_v169_pending_cpu_frontier.md) | [`05_.../v169`](kernels/05_baseline_private_0.290_to_0.354/kaggle_v169_cpu_bounded_kernel/casmi26-v169-choice79-cpu.ipynb) / [`07_.../v168`](kernels/07_pending_and_unsubmitted/kaggle_v168_strict_cpu_kernel/casmi26-v168-sett79-strict-cpu.ipynb) | `0.346` / `TIMEOUT` | `0.466` / `TIMEOUT` | `59885817` / `59890162` | [`build_choice79_cpu.py`](scripts/build_choice79_cpu.py), [`build_v165_strict_rescue_kernel.py`](scripts/build_v165_strict_rescue_kernel.py) |
| **All `165` Kernels** | [**Complete `v1–v169` Catalog & Score Tiers**](docs/models/07_complete_v1_to_v169_campaign_catalog.md) | [**`kernels/README.md` (`7` Score Tiers)**](kernels/README.md) | `0.083 -> 0.391` | `0.099 -> 0.532` | `185` retained (`4` × `0.000` removed) | [`docs/validation/`](docs/validation/) |

---

## Detailed Engineering & Techniques Chapters (`docs/techniques/`)

- [**01 — Physics Calibration, Retrieval Geometry & Pool Architecture**](docs/techniques/01_physics_retrieval_and_mass_calibration.md) (`7`-adduct neutralization, `-1.4 ppm` shift, `93.94%` coverage across `1.15M` timsTOF spectra, `47.7M` Virtual NP pool)
- [**02 — Neural Consensus Channels & Forward MS/MS Physics**](docs/techniques/02_neural_consensus_and_forward_physics.md) (`8` PyTorch encoders, `4 e160` channels, `DreamsFP D2` SSL, `FPNet` 6-model bank, guarded `ICEBERG 2.1 + GLACIER` in `RDKit 2025.03.6`)
- [**03 — Meta-Ranking (`Ens52`), Decision Guards & External Rescue**](docs/techniques/03_meta_ranking_guards_and_external_rescue.md) (Zero-`d_max` `Ens52MetaRanker`, `Choice79` SetTransformers, `Sovereign Shield`, `K>=10` ExtLib, in-place `C2a` swap, `STRAT` weak revert, unanimous `Spec2Mol + Class3` rescue)
- [**04 — Validation Doctrine & Rejected Ablations Ledger**](docs/techniques/04_validation_doctrine_and_rejected_ablations.md) (`612`-NP `DC/D1/D2` gate, why `v4`/`Enveda-180`/`NP250` lied, and exact negative postmortems for `v31`, `v33`, `v151–v157`, `MIST` ×6, `extlib2`, `A3`, `E1`)
- [**Datasets & Multi-Route Reproduction Guide**](docs/DATASETS_AND_REPRODUCTION_GUIDE.md) (all `29` Kaggle datasets + Zenodo sources, 5 ways to reproduce exact scores or train a similar model from scratch)
- [**Fresh-PC Disaster Recovery & Resume Guide**](docs/RESUME_AND_RECOVERY_GUIDE.md) (exact instructions for cloning cleanly onto a new machine, restoring `bundles/` & Kaggle Private Datasets, and rebuilding virtual environments)

---

## Executive Highlights & Score Trajectory

Developed for **CASMI 2026** ([`enveda-CASMI26-molecule-id-mass-spectra`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)), **MoleculeID-MS** predicts Top-25 canonical SMILES from Bruker timsTOF MS/MS spectra (**RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` $\rightarrow$ 14-char InChIKey block, MRR@25**).

| Achievement Metric | Result | Context & Evidence |
|---|---:|---|
| **Highest Private LB (Final Hidden)** | **0.391 MRR@25** | **`v164`** (`ref 59887635`): **`+0.021` over `v162` control (`0.370`)**, `+0.027` over `v156–v159` (`0.364`) — [`01_v164`](docs/models/01_v164_iter17_swap_d2_ens52.md) |
| **Highest Public LB (Visible Split)** | **0.532 MRR@25** | **`v162`** (`59848555`) & **`v163`** (`59886566`), **+0.413 (`4.47x`)** over `v1` baseline (`0.119`) |
| **timsTOF Pool Coverage Audit** | **93.94%** | Measured non-circularly across **1,154,969 timsTOF spectra** at $\pm 4.25\text{ ppm}$ — [`coverage_noncircular_timsTOF.json`](docs/validation/coverage_noncircular_timsTOF.json) |
| **Zero-Overlap External GNPS** | **0.7195 MRR@25** | **98.0% Hit@25** on `50` unseen natural products — [`docs/experiments.md`](docs/experiments.md) |
| **Zero-`d_max` Meta-Ranker (`v164`)** | **+0.0405 DC / +0.0666 D2** | `Ens52MetaRanker` (`39` Rank-1 rescues / `3` losses on `612` NP identities) — [`swarm_meta_ranker_bundle_20261214.json`](docs/validation/swarm_meta_ranker_bundle_20261214.json) |

### Private & Public Progression Trajectory

```text
Private LB MRR@25 (Hidden Split — All 189 Submissions Ranked)
 0.391 ★──────────────────── ● v164 (#1: 0.391 Priv | 0.521 Pub | zero-d_max Ens52)
 0.371 │                  ●──╯ v163 (#2: 0.371 Priv | 0.532 Pub | Tied #1 Public)
 0.370 │                ● v162 (#3: 0.370 Priv | 0.532 Pub | Tied #1 Public)
 0.368 │       ●───────╮  v126–v134 (#4: 0.368 Priv | 0.499 Pub | APRIOR + UNIQ + E270)
 0.367 │     ●─╯        ╰─● v123–v125 (#5: 0.367 Priv | 0.492 Pub)
 0.364 │            ●───╯ v156 / v158 (#6: 0.364 Priv | 0.524 Pub)
       └───────┴───────┴───────┴─────────────────►
           Nov 22  Dec 6   Dec 14 (2026)

Public LB MRR@25: v1 (0.119) -> v30 (0.314) -> v32 (0.451) -> v93 (0.483) -> v134 (0.499) -> v153 (0.509) -> v156 (0.524) -> v162/v163 (0.532)
```

---

## System Architecture

```mermaid
flowchart TD
    Q["Query timsTOF MS/MS Spectrum\n(Precursor m/z, Adduct, Multi-CE Peaks)"] --> M["Clean 7-Adduct Neutral Mass\n& -1.4 ppm Systematic Calibration"]
    M --> R["Candidate Retrieval (788K Base + 47.7M Virtual NP)\n8.5 ppm Window / 30 ppm Fallback / ±200 Da Analogs"]
    R --> C1["Direct Spectral Matching + K≥10 ExtLib\n(Sovereign Match Shield ≥ 0.80–0.825)"]
    R --> C2["8-Arch Neural + 4 e160 + DreamsFP D2\n(EM-FPFormer, SpecConv, CrossAttn, FragDiff, SSL D2)"]
    R --> C3["Forward MS/MS Physics\n(ICEBERG 2.1 + GLACIER in RDKit 2025.03.6)"]
    R --> C4["External Rescue Branch\n(Spec2Mol-NP + Class3 Strict Margin ≥ 0.30)"]
    C1 & C2 & C3 & C4 --> G["5-Fold GBDT Meta-Ranker (Ens52 / v164)\n& In-Place C2a Swap + STRAT Weak Revert"]
    G --> OUT["Top-25 Tautomer-Canonicalized SMILES\n(RDKit 2026.03.3 InChIKey-14)"]
```

---

## Repository Structure

```text
MoleculeID-MS/
├── README.md                                        # Project overview & master navigation
├── AGENTS.md                                        # Research doctrine, validation gates & constraints
├── LICENSE                                          # MIT License
├── requirements.txt                                 # Pinned dependencies (rdkit==2026.3.3, torch, lgbm)
├── src/                                             # Reusable library code (core, data, models, search, inference)
├── scripts/                                         # Versioned kernel builders (build_v163/v164/v165/v168/v169), swarm & audits
├── bundles/                                         # Compact saved model weights & standalone inference scripts (v164_ens52, choice79_v169, v25_gbdt36)
├── kernels/                                         # Organized into 7 directories strictly by Private & Public LB score!
│   ├── 01_rank1_to_3_private_0.370_to_0.391/        # #1 v164 (0.391/0.521), #2 v163 (0.371/0.532), #3 v162 (0.370/0.532)
│   ├── 02_zenith_private_0.367_to_0.368/            # #4 v126–v134 (0.368/0.498–0.499) & #5 v123–v125 (0.367/0.492)
│   ├── 03_frontier_private_0.360_to_0.364/          # v156–v159 (0.364/0.524), v122, Titan v25 NH4, v114–v117, v32, v5
│   ├── 04_strong_private_0.355_to_0.359/            # v138 (0.359/0.509), v153/v154 (0.358/0.509), v105–v121, v85–v100
│   ├── 05_baseline_private_0.290_to_0.354/          # v169 Choice79 CPU (0.346/0.466), v140, v93 (0.354/0.483), v10–v84
│   ├── 06_low_and_experimental_below_0.290/         # v107 Rehearsal Logistic Reranker (0.083/0.099)
│   └── 07_pending_and_unsubmitted/                  # v168 Strict CPU (TIMEOUT), v23_train, notebooks & unsubmitted drafts
├── docs/
│   ├── TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md      # Master index linking Top 5 models & technique guides
│   ├── DATASETS_AND_REPRODUCTION_GUIDE.md           # Full 29-dataset inventory & 5 reproduction/training routes
│   ├── RESUME_AND_RECOVERY_GUIDE.md                 # Fresh-PC clone, dataset restore & setup instructions
│   ├── models/                                      # Separate full-length deep-dives (`01_v164` .. `06_v168_v169`)
│   ├── techniques/                                  # Separate full-length technical chapters (`01` .. `04`)
│   ├── reports/                                     # Chronological campaign & diagnostic reports (`CASMI_20261214`, `0.70 Roadmap`, etc.)
│   ├── validation/                                  # 240+ immutable JSON experiment & Kaggle receipts
│   └── archive/                                     # Historical ledgers, E2E test infrastructure specs & early guides
└── tests/                                           # 80+ unit, kernel parity, residual guard & E2E suites
```

---

## Quick Verification & Usage

```powershell
# Verify Top-5 & Dec 14 kernel builders, CPU ports, Choice79, Strict Rescue, and residual guards
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_choice79.py tests/test_isomer_choice.py tests/test_mist_frontier.py tests/test_v31_residual_rule.py

# Regenerate #1 Private (v164) and #2 / #3 (v163 / v162) submission bundles
python scripts/build_v164_kernel.py
python scripts/build_v163_kernel.py
python scripts/build_iter17_kernel.py
```

---

## Citation & License

```bibtex
@software{kumar_casmi26_moleculeid_ms,
  author = {Abhishek Kumar},
  title  = {MoleculeID-MS: Multi-Channel MS/MS Molecular Structure Identification (CASMI 2026)},
  year   = {2026},
  url    = {https://github.com/ABHISHEK1139/MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra},
  note   = {Kaggle CASMI 2026: 0.391 Private LB MRR@25 (v164) | 0.532 Public LB MRR@25 (v162/v163)}
}
```

Licensed under the [MIT License](LICENSE).
