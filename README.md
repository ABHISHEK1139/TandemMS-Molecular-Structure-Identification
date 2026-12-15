<div align="center">

# MoleculeID-MS · CASMI 2026 Tandem MS/MS Molecular Identification

**End-to-End MS/MS ($\text{Spectra} \rightarrow \text{SMILES}$) Structure Identification via Physics-Calibrated Retrieval, 13-Channel Multimodal Consensus & Zero-Leakage Stacking**

**`0.391` Private LB MRR@25 (`#1 v164`, `+0.021` unseen jump)** · **`0.532` Public LB MRR@25 (`#2 v163` / `#3 v162`)** · **`165` Score-Sorted Kernels** · **Zero-Kaggle-Dependency Custom Checkpoints**

[![Private LB](https://img.shields.io/badge/Best_Private_LB-0.391_MRR%4025_(v164)-10B981?style=for-the-badge&logo=kaggle&logoColor=white)](docs/models/01_v164_iter17_swap_d2_ens52.md)
[![Public LB](https://img.shields.io/badge/Best_Public_LB-0.532_MRR%4025_(v162%2Fv163)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](docs/models/02_v163_iter17_swap_d2_cal.md)
[![Total Gain](https://img.shields.io/badge/Progression-0.119_%E2%86%92_0.532_Pub_%7C_0.391_Priv-6366F1?style=for-the-badge)](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)
[![Validation Archive](https://img.shields.io/badge/Receipts-265%2B_JSON_%26_20_Wave_Reports-F59E0B?style=for-the-badge)](docs/validation/)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-13_Multimodal_Channels-EE4C2C?logo=pytorch&logoColor=white)](src/models/)
[![RDKit](https://img.shields.io/badge/RDKit-2026.03.3_Metric_Parity-22C55E)](src/core/adducts.py)
[![Custom Bundles](https://img.shields.io/badge/Git_Bundles-10_Self--Contained_Models-8B5CF6)](bundles/)
[![License: MIT](https://img.shields.io/badge/License-MIT-94A3B8)](LICENSE)

</div>

---

## Executive Overview

Developed for **CASMI 2026** ([`enveda-CASMI26-molecule-id-mass-spectra`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)), **MoleculeID-MS** predicts ranked Top-25 molecular SMILES from Bruker timsTOF tandem mass spectra, scored by **MRR@25** on exact **RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` $\rightarrow$ 14-character InChIKey** identity.

| Metric / Proof Point | Result | Evidence & Deep-Dive |
|---|---:|---|
| **#1 Private Leaderboard (Hidden Split)** | **`0.391` MRR@25** | **`v164`** (`ref 59887635`): **`+0.021`** over `v162` control (`0.370`), **`+0.027`** over Dec 6 frontier (`0.364`) — [`01_v164`](docs/models/01_v164_iter17_swap_d2_ens52.md) |
| **Tied #1 Public Leaderboard (Visible)** | **`0.532` MRR@25** | **`v163`** (`0.371` Priv) & **`v162`** (`0.370` Priv), **`4.47x`** over initial `v1` baseline (`0.119`) — [`02_v163`](docs/models/02_v163_iter17_swap_d2_cal.md) |
| **Non-Circular timsTOF Pool Coverage** | **`93.94%`** | Audited across **`1,154,969` timsTOF spectra** at $\pm 4.25\text{ ppm}$ — [`coverage_noncircular_timsTOF.json`](docs/validation/coverage_noncircular_timsTOF.json) |
| **Zero-Overlap External GNPS** | **`0.7195` MRR@25** | **`98.0%` Hit@25** on `50` disjoint external natural products — [`docs/experiments.md`](docs/experiments.md) |
| **Offline 612-NP Gate (`v164 Ens52`)** | **`+0.0405 DC` / `+0.0666 D2`** | `39` Rank-1 rescues vs `3` losses (bundle vs OOF max diff `3.94e-7`) — [`swarm_meta_ranker_bundle_20261214.json`](docs/validation/swarm_meta_ranker_bundle_20261214.json) |

---

## Flagship `#1` Architecture — `v164` Iter17 Swap D2 + `Ens52MetaRanker` (`0.391` Private LB)

Most public competition pipelines plateaued or overfit the small `125`-molecule visible split because their rankers memorized in-domain library density (`d_max` and raw spectral logits). **`v164`** broke that ceiling by combining an upstream swap-displacement bugfix, a 13th self-supervised spectral representation (`DreamsFP D2`), and **domain-invariant zero-`d_max` heterogeneous stacking** trained under strict `truth_key` `GroupKFold`:

```mermaid
flowchart TD
    IN(["Query Bruker timsTOF MS/MS Spectrum<br/>Precursor m/z, Ionization Polarity, Multi-CE Fragments"]) --> CAL

    subgraph P1 ["Stage 1 · Physics Calibration & Candidate Generation (Cells 0–37)"]
        CAL["7-Adduct Neutral Mass Calculation<br/>+ -1.4 ppm Systematic Calibration"] --> POOL["Multi-Tier Candidate Retrieval<br/>788K Core + 47.7M 1-Step Virtual NP Pool<br/>8.5 ppm Window / 30 ppm Fallback / +-200 Da Analogs"]
        POOL --> LIB["Direct Spectral Cosine + K>=10 ExtLib<br/>+ Guarded ICEBERG 2.1 / GLACIER (RDKit 2025.03.6)<br/>+ AN2 & STRAT Weak-Group Fallback"]
    end

    LIB --> C2A["Stage 2 · Cell 38 True In-Place C2a Swap Fix<br/>Exchanges chal <-> lead directly at indices (0, ci)<br/>Eliminates downstream list displacement across ranks 2..25"]

    C2A --> GATE{"Triple Safety Gate<br/>d_max < 0.80 AND NOT C2a-Locked<br/>AND Candidates >= 3?"}
    GATE -- "No (Sovereign Shielded Match)" --> LOCK["Preserve Confident Rank 1..25 Order Unchanged"]

    subgraph P3 ["Stage 3 · 13 Orthogonal Encoders & Zero-Leakage Stacking (Cell 39)"]
        GATE -- "Yes (Ambiguous Isomer Slate)" --> ENC1["8 Published Neural Encoders<br/>EM-FPFormer (0.19), FragDiff-EM (0.21), SpecConv (0.15),<br/>AtomPeak (0.11), CrossAttn (0.10), FragDiff-Br (0.10), IsoSet (0.07), MolGraph (0.07)"]
        GATE -- "Yes" --> ENC2["4 jnliang e160 Physics/Isomer Models<br/>v10_fwdfrag (0.48), v9_fwdfrag (0.22),<br/>cp_xphys (0.16), v11_isomercross (0.14)"]
        GATE -- "Yes" --> ENC3["13th Orthogonal SSL Channel<br/>DreamsFP D2 (tan + cos) over<br/>Single & Polarity-Merged Spectra"]

        ENC1 & ENC2 & ENC3 --> FEAT["52 Domain-Invariant Meta-Features<br/>- Positional priors (rank ix, reciprocal, log-rank)<br/>- Within-slate Z-scores across all 13 encoders<br/>- Cross-family agreement, disagreement & top-2 gaps<br/>- Morgan FP Tanimoto-to-Rank1 + exact formula match<br/>- STRICT ZERO LEAKAGE: d_max, p_max & source IDs excluded"]

        FEAT --> STACK["5-Fold GroupKFold Ens52MetaRanker<br/>Grouped by InChIKey-14 truth_key (zero isomer leakage)<br/>4 Families: LGBMRanker + LGBMCls + LogReg + MLP<br/>Zero-pickle .json.zlib + .npz (400 mols / 5.22s CPU)"]
    end

    STACK --> R1GATE{"Rank-1 Promotion Guard<br/>meta[best] - meta[0] >= 0.35?"}
    R1GATE -- "Yes" --> SWAP["Promote Best Candidate to Rank 1<br/>& Sort Tail Ranks 2..25"]
    R1GATE -- "No" --> TAIL["Lock Rank 1, Upgrade Ranks 2..25 Ordering"]

    LOCK & SWAP & TAIL --> OUT(["RDKit 2026.03.3 TautomerEnumerator().Canonicalize()<br/>Deduplicated Top-25 SMILES -> 14-Char InChIKey MRR@25"])
```

### Why `v164` Generalized (`0.521` Public $\rightarrow$ `0.391` Private, `+0.021` Over Control)
1. **Eliminating `d_max` Memorization:** Removing `d_max` and base ranker logits forced tree splits and neural meta-learners to trust **inter-model consensus (`13` orthogonal architectures) and structural coherence (`Tanimoto-to-Rank1`)** instead of reference-library memorization.
2. **Public vs. Private Inversion Proof:** On the `125`-molecule Public split, `v164` traded `-0.011` (`0.521` vs `0.532`) while surging **`+0.021` (`0.391` vs `0.370`/`0.371`)** on the unseen Private evaluation split.
3. **Production-Hardened Serialization:** Shipped in [`bundles/v164_ens52/`](bundles/v164_ens52/) (`1.93 MB`, zero `.pkl` files: `ens52_models.json.zlib` + `ens52_linear_mlp.npz` + `meta_ranker_infer.py`) with automatic `v163`-compatible fallback if any mount fails.
4. **Full Technical Deep-Dive:** [`docs/models/01_v164_iter17_swap_d2_ens52.md`](docs/models/01_v164_iter17_swap_d2_ens52.md) · [`scripts/build_v164_kernel.py`](scripts/build_v164_kernel.py) · [`kaggle_v164_kernel`](kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v164_kernel/casmi26-v164-iter17-swap-d2-ens52.ipynb).

---

## Top Models Ranked Strictly by Private & Public LB Scores (`docs/models/`)

Every kernel directory in [`kernels/`](kernels/README.md) is organized across `7` score tiers by verified **Private LB (primary) and Public LB (secondary)** MRR@25 across `185` retained submissions (`0`-scored drafts excluded; `v168` CPU timeout retained in Tier 7):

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
| **All `165` Kernels** | [**Complete `v1–v169` Catalog & Score Tiers**](docs/models/07_complete_v1_to_v169_campaign_catalog.md) | [**`kernels/README.md` (`7` Score Tiers)**](kernels/README.md) | `0.083 -> 0.391` | `0.099 -> 0.532` | `185` retained | [`docs/validation/`](docs/validation/) |

```text
Private LB MRR@25 (Hidden Split — Verified Trajectory Across 185 Retained Submissions)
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

## Core Engineering, Techniques & Reproduction Guides (`docs/`)

- [**01 — Physics Calibration, Retrieval Geometry & Pool Architecture**](docs/techniques/01_physics_retrieval_and_mass_calibration.md) (`7`-adduct neutralization, `-1.4 ppm` shift, `93.94%` coverage across `1.15M` timsTOF spectra, `47.7M` Virtual NP pool)
- [**02 — Neural Consensus Channels & Forward MS/MS Physics**](docs/techniques/02_neural_consensus_and_forward_physics.md) (`8` PyTorch encoders, `4 e160` channels, `DreamsFP D2` SSL, `FPNet` 6-model bank, guarded `ICEBERG 2.1 + GLACIER` in `RDKit 2025.03.6`)
- [**03 — Meta-Ranking (`Ens52`), Decision Guards & External Rescue**](docs/techniques/03_meta_ranking_guards_and_external_rescue.md) (`Ens52MetaRanker`, `Choice79` SetTransformers, `Sovereign Shield`, `K>=10` ExtLib, in-place `C2a` swap, `STRAT` weak revert, unanimous `Spec2Mol + Class3` rescue)
- [**04 — Validation Doctrine & Rejected Ablations Ledger**](docs/techniques/04_validation_doctrine_and_rejected_ablations.md) (`612`-NP `DC/D1/D2` gate, why `v4`/`Enveda-180`/`NP250` overfit, negative postmortems for `v31`, `v33`, `v151–v157`, `MIST` ×6)
- [**Datasets & Multi-Route Reproduction Guide**](docs/DATASETS_AND_REPRODUCTION_GUIDE.md) (`29` Kaggle/Zenodo sources + `5` exact replay, deterministic patch, from-scratch training, CPU, and transfer routes)
- [**Fresh-PC Disaster Recovery & Zero-Kaggle-Lock-In Guide**](docs/RESUME_AND_RECOVERY_GUIDE.md) (clean new-machine setup, `Spec2Mol-NP` checkpoint reassembly, and full asset verification)

---

## Self-Contained Custom Trained Assets (`bundles/`)

Every custom trained model and curated NP library built for this project lives directly inside Git (zero external expiration risk):

| Bundle Directory | Contents & Architecture | Where Used |
|---|---|---|
| [`bundles/v164_ens52/`](bundles/v164_ens52/) | **`1.93 MB`** — `ens52_models.json.zlib`, `ens52_linear_mlp.npz`, `meta_ranker_infer.py` | **#1 Private (`0.391`, `v164`)** |
| [`bundles/choice79_v169/`](bundles/choice79_v169/) | **`3.27 MB`** — `choice79.npz`, `choice79.py` (SetTransformer first-choice weights) | `v169 Choice79` (`0.346 / 0.466`) |
| [`bundles/v165_v167_infer/`](bundles/v165_v167_infer/) | **`~80 MB`** — `class3_dual_contrast_net.pt`, `meta_arrays.npz`, `meta_models.json.zlib`, `fp_bits_6930.npy` | `v165–v168` (`SetT79 + Class3`) |
| [`bundles/spec2mol_np/`](bundles/spec2mol_np/) | **`127.3 MB`** lossless 2-part checkpoint + `restore_spec2mol_ckpt.py` (SHA256-verified) + runtime | `v142–v168` (`Spec2Mol-NP`) |
| [`bundles/reranker_v21_v22/`](bundles/reranker_v21_v22/) | **`13.9 MB`** — `reranker_v21_bundle.pt`, `reranker_v22_bundle.pt`, training logs | `v78–v103` isomer reranking |
| [`bundles/ms2deepscore/`](bundles/ms2deepscore/) | **`4.41 MB`** — `ms2deepscore_clean_library.pt` | `v30+` conditional direct shield |
| [`bundles/mist_ft/`](bundles/mist_ft/) | **`58.0 MB`** — `mist_ft_best.ckpt`, `mist_min_infer.py`, `mist_src.zip` | MIST fine-tuning & audits |
| [`bundles/coverage_pubchemlite/`](bundles/coverage_pubchemlite/) | **`4.81 MB`** — `pubchemlite_curated.parquet` (`113,323` curated NPs) + key lists | Coverage expansion & `v168` |
| [`bundles/theobroma_np_library/`](bundles/theobroma_np_library/) | **`21.25 MB`** — `theobroma_np_candidates_indexed.parquet` | NP candidate reference |
| [`bundles/v25_gbdt36/`](bundles/v25_gbdt36/) | **`384 KB`** — `phase3_monotonic_gbdt36.npz` | Historical `v25` monotonic GBDT |

---

## Repository Structure

```text
MoleculeID-MS/
├── README.md                                        # Project overview, flagship v164 architecture & master navigation
├── AGENTS.md                                        # Research doctrine, validation gates & experiment constraints
├── LICENSE                                          # MIT License
├── requirements.txt                                 # Pinned dependencies (rdkit==2026.3.3, torch, lightgbm)
├── src/                                             # Reusable library code (core, data, models, search, inference)
├── scripts/                                         # Versioned kernel builders, Swarm trainers & offline NP gates
├── bundles/                                         # 100% of custom trained weights & curated NP pools (10 directories)
├── kernels/                                         # All 165 kernels organized strictly into 7 Private/Public score tiers
│   ├── 01_rank1_to_3_private_0.370_to_0.391/        # #1 v164 (0.391/0.521), #2 v163 (0.371/0.532), #3 v162 (0.370/0.532)
│   ├── 02_zenith_private_0.367_to_0.368/            # #4 v126–v134 (0.368/0.498–0.499) & #5 v123–v125 (0.367/0.492)
│   ├── 03_frontier_private_0.360_to_0.364/          # v156–v159 (0.364/0.524), v122, Titan v25 NH4, v114–v117, v32, v5
│   ├── 04_strong_private_0.355_to_0.359/            # v138 (0.359/0.509), v153/v154 (0.358/0.509), v105–v121, v85–v100
│   ├── 05_baseline_private_0.290_to_0.354/          # v169 Choice79 CPU (0.346/0.466), v140, v93 (0.354/0.483), v10–v84
│   ├── 06_low_and_experimental_below_0.290/         # v107 Rehearsal Logistic Reranker (0.083/0.099)
│   └── 07_pending_and_unsubmitted/                  # v168 Strict CPU (TIMEOUT), v118 (ERROR), training & research drafts
├── docs/
│   ├── TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md      # Master index linking Top 5 models & technique guides
│   ├── DATASETS_AND_REPRODUCTION_GUIDE.md           # Full 29-dataset inventory & 5 reproduction/training routes
│   ├── RESUME_AND_RECOVERY_GUIDE.md                 # Zero-Kaggle-lock-in clone, restore & setup instructions
│   ├── models/                                      # Separate full-length deep-dives (01_v164 .. 09_v123_to_v125)
│   ├── techniques/                                  # Separate full-length technical chapters (01 .. 04)
│   ├── reports/                                     # Campaign reports (CASMI_20261214, 0.70 Roadmap + 20 wave reports)
│   ├── validation/                                  # 265+ JSON experiment, parity & Kaggle receipts
│   └── archive/                                     # Historical ledgers, E2E test specs & early guides
└── tests/                                           # Unit, kernel parity, residual invariant & E2E verification suites
```

---

## Quick Verification & Usage

```powershell
# 1. Restore lossless 127.3 MB Spec2Mol-NP checkpoint from Git split parts (optional)
python bundles/spec2mol_np/restore_spec2mol_ckpt.py

# 2. Verify Top-5 & Dec 14 kernel builders, CPU ports, Choice79, Strict Rescue, and residual guards
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_choice79.py tests/test_isomer_choice.py tests/test_mist_frontier.py tests/test_v31_residual_rule.py

# 3. Regenerate #1 Private (v164) and #2 / #3 (v163 / v162) offline submission kernels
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
