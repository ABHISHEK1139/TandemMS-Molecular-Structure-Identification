<div align="center">

# MoleculeID-MS · CASMI 2026 MS/MS Structure Identification

**End-to-End Tandem Mass Spectrometry ($\text{MS/MS} \rightarrow \text{SMILES}$) Identification, Multi-Channel Neural + Physics Fusion & Ranked Model Playbook**

[![Private LB](https://img.shields.io/badge/Best_Private_LB-0.391_MRR%4025_(v164)-10B981?style=for-the-badge&logo=kaggle&logoColor=white)](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)
[![Public LB](https://img.shields.io/badge/Best_Public_LB-0.532_MRR%4025_(v162%2Fv163)-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)
[![Total Gain](https://img.shields.io/badge/Total_Gain-%2B0.413_Public_%7C_%2B0.272_Private-6366F1?style=for-the-badge)](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)
[![Validation Archive](https://img.shields.io/badge/Experiments-150%2B_Validation_Logs-F59E0B?style=for-the-badge)](docs/validation/)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_Accelerated-EE4C2C?logo=pytorch&logoColor=white)](src/models/)
[![RDKit](https://img.shields.io/badge/RDKit-2026.03.3_Metric_Parity-22C55E)](src/core/adducts.py)
[![Tests](https://img.shields.io/badge/Test_Suite-80%2B_Test_Files_%7C_4--Tier_E2E-16A34A)](TEST_INFRA.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-94A3B8)](LICENSE)

</div>

---

## Top 5 Best Models & Full Documentation Hub

> **Dedicated Model Playbook:** **[`docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md`](docs/TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md)** — Complete step-by-step build recipes, exact hyperparameters, architecture explanations, validation receipts, and rejected ablations so every design decision can be traced and explained cleanly.

| Rank | Model Version | Private LB | Public LB | Kaggle Ref | Builder Script & Exact Recipe |
|---:|---|---:|---:|---|---|
| **#1** | **`v164` Iter17 Swap D2 + Ens52 Meta-Ranker** | **`0.391`** | `0.521` | `59887635` | [`build_v164_kernel.py`](scripts/build_v164_kernel.py) — 5-fold GBDT meta-ranker (no `d_max` memorization) + in-place `C2a` swap + `DreamsFP D2` (`+0.021` Private over `v162`) |
| **#2** | **`v163` Iter17 Swap D2 Calibrated** | **`0.371`** | **`0.532`** | `59886566` | [`build_v163_kernel.py`](scripts/build_v163_kernel.py) — In-place `C2a` swap + 13th SSL `DreamsFP D2` (`w_d2=0.15`) + `alpha_jn=0.65, w_log=0.45` |
| **#3** | **`v162` Iter17 Control (12-Arch Ensemble)** | **`0.370`** | **`0.532`** | `59848555` | [`build_iter17_kernel.py`](scripts/build_iter17_kernel.py) — Pinned `cosmorin` base + 8 neural models + 4 `e160` scorers + guarded `C2a` + `KEEP1` |
| **#4** | **`v156` Frontier Replay (`V66AG+AN2+ICE/GL+STRAT`)** | **`0.364`** | `0.524` | `59421298` / `59421303` | [`build_sota_submission_kernel.py`](scripts/build_sota_submission_kernel.py) — `V66AG` + formula overlay + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` weak revert |
| **#5** | **`v153` / `v154` 47.7M Virtual NP + `TrainRet` / `RR8`** | **`0.358`** | `0.509` / `0.508` | `59316032` / `59316475` | [`build_v151_to_v155_suite.py`](scripts/build_v151_to_v155_suite.py) — 7-adduct retrieval + `47.7M` 1-step Virtual NP tier (`VT`) + `E180X 1.1` + `TrainRet`/`RR8` |

*Also built and submitted before deadline (`PENDING` at final close, `2026-12-15`): **`v168` SetT79 Strict Rescue CPU** (`ref 59890162`, [`build_v165_strict_rescue_kernel.py`](scripts/build_v165_strict_rescue_kernel.py)) and **`v169` Choice79 CPU** (`ref 59885817`, [`build_choice79_cpu.py`](scripts/build_choice79_cpu.py)).*

---

## Executive Highlights & Campaign Progression

Developed for the **CASMI 2026** challenge ([`enveda-CASMI26-molecule-id-mass-spectra`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)), **MoleculeID-MS** predicts Top-25 2D chemical structures (`SMILES`) directly from high-resolution **Bruker timsTOF MS/MS** spectra under strict canonical tautomer matching (**RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` $\rightarrow$ 14-char InChIKey block, scored by MRR@25**).

| Achievement Metric | Result | Evidence & Source |
|---|---:|---|
| **Best Official Private LB** | **0.391 MRR@25** | `v164` (`ref 59887635`, `+0.021` over `v162` control `0.370`, `+0.027` over `v156–v159` `0.364`) — [`final_kaggle_submissions_20261215.json`](docs/validation/final_kaggle_submissions_20261215.json) |
| **Best Official Public LB** | **0.532 MRR@25** | `v162` (`59848555`) & `v163` (`59886566`), **+0.413 MRR@25 (`4.47x`)** over `v1` (`0.119`) |
| **timsTOF Pool Coverage Audit** | **93.94%** | Measured non-circularly across **1,154,969 timsTOF spectra** at $\pm 4.25\text{ ppm}$ — [`coverage_noncircular_timsTOF.json`](docs/validation/coverage_noncircular_timsTOF.json) |
| **Zero-Overlap External GNPS** | **0.7195 MRR@25** | **98.0% Hit@25** on 50 unseen natural products — [`docs/experiments.md`](docs/experiments.md) |
| **Zero-Memorization Meta-Ranker** | **+0.0405 DC / +0.0666 D2** | `Ens52MetaRanker` without `d_max` memorization (`39` rescues / `3` dmg on 612 NPs) — [`swarm_meta_ranker_bundle_20261214.json`](docs/validation/swarm_meta_ranker_bundle_20261214.json) |

```text
Public / Private MRR@25 Milestones
 Public 0.532 ┤                                                               ● v162/v163 (Pub 0.532 | Priv 0.370–0.371)
 Public 0.524 ┤                                                    ●──────────┼── v156 (Pub 0.524 | Priv 0.364)
 Public 0.509 ┤                                            ●───────╯ v153 (0.509 | Priv 0.358)
              │                                                               ● v164 (Pub 0.521 | ★ BEST PRIV 0.391 ★)
 Public 0.483 ┤                                   ● v93 (0.483)
 Public 0.451 ┤                         ● v32 (0.451)
 Public 0.314 ┤               ● v30 (0.314)
 Public 0.119 ┤     ● v1–v9 (0.119)
              └─────┴─────────┴─────────┴─────────┴────────┴──────────────────┴──►
                  Sep 22    Sep 29    Oct 16    Nov 11   Dec 3              Dec 15 (2026)
```

---

## Core Scientific & Engineering Contributions

1. **Exposing Unseen-Domain Overfitting (`Public 0.521` vs `Private 0.391` on `v164`):**
   - Optimizing purely for the 125-molecule visible/public split caused additive heuristics (`v151`–`v155`, `v157`) to fail generalization.
   - Training **`Ens52MetaRanker` without memorized `d_max` library-hit features** (`v164`) validated strongly on the **612-identity Natural Product gate** (`+0.0405 DC / +0.0438 D1 / +0.0666 D2`) and delivered a **`+0.021` Private LB jump (`0.370 -> 0.391`)**.
2. **Non-Circular `1.15M` timsTOF Coverage Proof (`93.94%`):**
   - Audited `1,154,969` `train.parquet` timsTOF spectra with ground-truth `precursor_error_ppm` ([`DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md`](docs/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md)): **`93.94%`** of true structures already sit inside the shipped `8.5 ppm` (`±4.25 ppm` with `-1.4 ppm` shift) window. The true bottleneck is **same-formula isomer discrimination**.
3. **Disciplined Provenance & Negative-Result Testing:**
   - Audited `Enveda-180` (synthetic drug-like measured spectra) vs true natural products (`masaryk` + `enveda-np-examples`) and checked training-set overlap (`515/612` on sparse MSG), cleanly rejecting MIST (`Dec 12`), `NIST14` (`extlib2`), fame priors (`A3`), uncalibrated logit residuals (`v31`), and naive PubChem pool dilution (`v33`).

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
├── README.md                                        # Executive overview, top-5 highlights & architecture
├── AGENTS.md                                        # Research doctrine, validation gates & constraints
├── TEST_INFRA.md                                    # 4-tier opaque-box E2E test architecture
├── LICENSE                                          # MIT License
├── requirements.txt                                 # Pinned Python dependencies (rdkit==2026.3.3, torch, lgbm)
├── src/                                             # Reusable library code
│   ├── core/                                        # Adducts, preprocessing, formulas, splits
│   ├── models/                                      # FPNet, MS2DeepScore, Spec2Mol-NP, rerankers
│   ├── search/                                      # Spectral entropy, cosine & analog engines
│   ├── data/                                        # Pool loaders & schema utilities
│   └── inference/                                   # Choice79, IsomerChoice, MIST overlay, MM helpers
├── scripts/                                         # Versioned kernel builders, swarm pipelines & audits
│   ├── build_v164_kernel.py                         # ★ #1 Private LB (0.391) — Iter17 + D2 + Ens52
│   ├── build_v163_kernel.py                         # ★ #2 Private / #1 Public (0.532) — Swap + D2 Cal
│   ├── build_iter17_kernel.py                       # ★ #3 Private / #1 Public (0.532) — Control 12-Arch
│   ├── build_sota_submission_kernel.py              # Base meta-ranker & v156 (#4, 0.524 / 0.364) builder
│   ├── build_v151_to_v155_suite.py                  # ★ #5 Private (0.358) — TrainRet / RR8 suite
│   ├── build_v165_strict_rescue_kernel.py           # v168 SetT79 + Spec2Mol/Class3 unanimous rescue
│   ├── build_choice79_cpu.py                        # v169 Choice79 bounded CPU port
│   ├── build_cpu_ports_v164_v165_v168.py            # Shared CPU-bounded notebook builder
│   └── swarm_meta_ranker_*.py / swarm_class3_*.py   # Meta-ranker & Class-3 training/export/ablation tools
├── docs/                                            # Full technical & historical documentation
│   ├── TOP_5_MODELS_AND_TECHNIQUES_PLAYBOOK.md      # ★ Dedicated Top-5 & Technique Reference Guide
│   ├── CASMI_20261214.md                            # Complete Dec 14 report (v162–v169, Choice79, v168)
│   ├── CASMI_CAMPAIGN_20261212.md                   # Dec 12 NP validation, MIST & CUDA campaign
│   ├── FINAL_CAMPAIGN_WRAPUP_20261209.md            # Complete v1–v159 historical summary
│   ├── DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md        # Non-circular 1.15M-spectrum timsTOF audit
│   ├── experiments.md / architecture.md / validation.md
│   └── validation/                                  # 150+ immutable JSON experiment & Kaggle receipts
└── tests/                                           # Unit, kernel parity, residual guard & E2E suites
```

---

## Quick Verification & Usage

```powershell
# Verify Top-5 & Dec 14 kernel builders, CPU ports, and residual rules
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_v31_residual_rule.py

# Regenerate any Top-5 submission notebook bundle (written to gitignored artifacts/ or kaggle_submission_kernel/)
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
