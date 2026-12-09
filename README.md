<div align="center">

# MoleculeID-MS · CASMI 2026 MS/MS Structure Identification

**End-to-End Tandem Mass Spectrometry ($\text{MS/MS} \rightarrow \text{SMILES}$) Identification, Physics-Grounded Multi-Channel Fusion & Scientific Ablation Suite**

[![CASMI 2026](https://img.shields.io/badge/Kaggle_CASMI_2026-0.524_MRR%4025-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)
[![Leaderboard Rank](https://img.shields.io/badge/Rank-568_%2F_6%2C996_(Top_8.1%25)-gold?style=for-the-badge)](docs/FINAL_CAMPAIGN_WRAPUP_20261209.md)
[![Score Gain](https://img.shields.io/badge/Total_Gain-%2B0.405_MRR%4025_(4.4x)-10B981?style=for-the-badge)](docs/FINAL_CAMPAIGN_WRAPUP_20261209.md)
[![Validation Archive](https://img.shields.io/badge/Experiments-129_Validation_Logs-6366F1?style=for-the-badge)](docs/validation/)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_Accelerated-EE4C2C?logo=pytorch&logoColor=white)](src/models/)
[![RDKit](https://img.shields.io/badge/RDKit-2026.03.3_Metric_Parity-22C55E)](src/core/adducts.py)
[![Tests](https://img.shields.io/badge/Test_Suite-73_Test_Files_%7C_4--Tier_E2E-16A34A)](TEST_INFRA.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B)](LICENSE)

</div>

---

## Executive Highlights & Competition Achievements

Developed across the **CASMI 2026** challenge ([`enveda-CASMI26-molecule-id-mass-spectra`](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra)), **MoleculeID-MS** tackles blind 2D molecular structure elucidation from high-resolution **Bruker timsTOF MS/MS** spectra under strict skeletal canonicalization (**RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` $\rightarrow$ InChIKey 14-char block, evaluated by MRR@25**).

| Achievement Metric | Result | Context & Impact |
|---|---:|---|
| **Best Official Kaggle LB** | **0.524 MRR@25** | `v156` ([refs `59421298` / `59421303`](docs/validation/v156_v157_scored_results.json)); **+0.405 MRR@25** gain (`4.4x`) over `v1` (`0.119`) |
| **Global Competition Standing** | **Rank 568 / 6,996** | **Top 8.1%** on the public leaderboard (`2026-12-06`; #1 global `0.575`) |
| **Zero-Overlap External GNPS** | **0.7195 MRR@25** | **98.0% Hit@25** on 50 unseen natural products ([docs/experiments.md](docs/experiments.md)) |
| **timsTOF Pool Coverage Audit** | **93.94%** | Measured non-circularly across **1,154,969 timsTOF spectra** at $\pm 4.25\text{ ppm}$ ([roadmap](docs/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md)) |
| **Scale & Reproducibility** | **157 Kernels · 129 Logs** | `53` library modules, `608` research/builder scripts, `73` automated test suites |

---

## Score Progression Trajectory (`0.119` $\rightarrow$ `0.524` MRR@25)

```text
MRR@25
 0.55 ┤
 0.52 ┤                                                                  ● v156 (0.524) [Rank 568/6,996]
 0.50 ┤                                                    ●────────────╯ v136–v140 / v153 (0.509)
 0.48 ┤                                         ●───● v85/v93 (0.482–0.483)
 0.45 ┤                              ●───● v44/v55 (0.477–0.478)
      │                         ● v32 (0.451)
 0.35 ┤
 0.30 ┤               ● v30 (0.314)
 0.20 ┤
 0.12 ┤     ● v1–v9 (0.119)
      └─────┴─────────┴─────────┴────┴─────┴────┴──────────┴─────────────┴──►
          Sep 22    Sep 29    Oct 16    Oct 31  Nov 11   Nov 26        Dec 6 (2026)
```

| Milestone | Kaggle Ref | Date (UTC) | LB Score | Key Breakthrough |
|---|---|---|---:|---|
| **Early Physics (`v1`–`v9`)** | `56472774` | `2026-09-22` | `0.119` | Precursor neutral-mass filtering + baseline spectral cosine matching |
| **31-Feature Ranker (`v30`)** | `56683406` | `2026-09-29` | `0.314` | Bagged LightGBM meta-ranker + conditional MS2Deep direct-match shield |
| **Apex Frontier (`v32`)** | `57276548` | `2026-10-16` | `0.451` | ChEBI/LMSD pool expansion + `E2R2` runner-up hedge + PubChem high-margin promotion |
| **Apex Shield & RRF (`v44`–`v55`)** | `57758588` / `57847184` | `2026-10-31` | `0.477`–`0.478` | Physical bond-cleavage consensus + Sovereign Match Shield (`LIB_TAU=0.825`) + orthogonal RRF |
| **Multi-Peak ExtLib (`v85`–`v93`)** | `58222945` | `2026-11-11` | `0.482`–`0.483` | Safe cosine rescue down to `0.78` conditioned on $K \ge 10$ matched fragment peaks |
| **47.7M Virtual NP (`v136`–`v140`)** | `58961923` | `2026-11-26` | `0.509` | 1-step derivative Virtual NP Tier (`casmi26-vt0`) + `E180X 1.1` synthetic demotion + Dual-Neural `v1+v80` |
| **Frontier Replay Champion (`v156`)** | `59421298` / `59421303` | `2026-12-06` | **`0.524`** | `V66AG` (`0.517`) + formula-consensus overlay + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` weak-group revert |

---

## Core Scientific Discoveries & Engineering Contributions

### 1. Exposing the Circular "Coverage-Bound" Fallacy (93.94% Empirical Coverage)
Early benchmark heuristics suggested the pipeline was candidate-coverage-bound (~47% in-pool). Auditing **1,154,969 real timsTOF spectra** from `train.parquet` with ground-truth `precursor_error_ppm` proved that **93.94% of true structures already sit inside the shipped $\pm 4.25\text{ ppm}$ candidate window** ([coverage_noncircular_timsTOF.json](docs/validation/coverage_noncircular_timsTOF.json)). The remaining gap to top leaderboard tiers (`0.524` $\rightarrow$ `0.575`) is **same-formula constitutional/regio-isomer ordering** on the `270/400` (`67.5%`) weak-group molecules lacking strong positive-mode library cosine (`< 0.825`).

### 2. Why Uncalibrated Meta-Rankers Collapse Under Distribution Shift
When evaluated on 5-fold in-domain CV, a LightGBM LambdaMART meta-ranker scored **0.7517 MRR**, yet plummeted **$-69.4\%$ to 0.2301** on 50 zero-overlap GNPS natural products. Continuous physics-grounded fusion preserved transfer (**0.6580** baseline $\rightarrow$ **0.7195 MRR / 98.0% Hit@25** with variance-calibrated `FPNet` tie-breaking at $w_{\text{fp}}=0.10$; see [docs/experiments.md](docs/experiments.md) and [submission_failure_and_success_analysis.md](docs/submission_failure_and_success_analysis.md)).

### 3. Sovereign Match Shield, $K \ge 10$ Peak Gating, & Strictly Monotonic Post-Processing
- **Rank-1 Convexity Protection:** Erroneously displacing a Rank-1 hit inflicts $-0.500$ to $-0.667$ MRR loss; the Sovereign Shield (`LIB_TAU = 0.825`) and clean 7-adduct neutralization (excluding water-loss artifacts) protect confident hits.
- **Information-Theoretic Multi-Peak Gating:** Lowering library cosine thresholds with $K=3\dots4$ peaks (`v86`/`v87`, `0.478`) admitted decoy matches; enforcing $K \ge 10$ matched peaks recovered positive matches safely (`v93`, `0.483`).
- **Disciplined Negative-Result Recording:** Controlled single-mechanism ablations (`v141`–`v157`) isolated why uncalibrated neural logit variance (`v31` $-0.052$), uncurated PubChem pool dilution (`v33` $-0.057$), slot injection (`v35` $-0.061$), `s2m_ct` / `pc_runner` scale distortion (`v146`–`v150` $-0.007$ to $-0.041$), and local NP250 rerank overfitting (`v151`–`v155`, `v157` $-0.016$ vs `v156`) failed to transfer, preventing blind stacking.

---

## System Architecture

```mermaid
flowchart TD
    Q["Query timsTOF MS/MS Spectrum\n(Precursor m/z, Adduct, Multi-CE Peaks)"] --> M["Clean 7-Adduct Neutral Mass\n& -1.4 ppm Systematic Calibration"]
    M --> R["Candidate Universe Retrieval (788K+ Structures)\n8.5 ppm Window / 30 ppm Fallback / ±200 Da Analogs"]
    R --> C1["Direct Spectral Matching\n(Cosine / Entropy + K≥10 ExtLib)"]
    R --> C2["Mass-Shifted Analog Search\n(±200 Da + Polarity Alignment)"]
    R --> C3["Neural Fingerprints & Rankers\n(FPNet Bank, Spec2Mol-NP, Scorer v1/v80/x1full)"]
    R --> C4["Virtual NP & Forward Rerankers\n(47.7M 1-Step VT Derivatives, MetFrag-lite RR8, ICEBERG/GLACIER)"]
    C1 & C2 & C3 & C4 --> G["Calibrated Consensus & Guards\n(Sovereign Shield, E180X 1.1, NPX, STRAT Weak-Group Revert)"]
    G --> OUT["Top-25 Tautomer-Canonicalized\nSMILES (RDKit 2026.03.3 InChIKey14)"]
```

---

## Repository Structure

```text
MoleculeID-MS/
├── README.md                                  # Campaign overview, results & usage
├── AGENTS.md                                  # Research doctrine, validation gates & constraints
├── TEST_INFRA.md                              # 4-tier opaque-box E2E test architecture (67 tests)
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── pytest.ini                                 # PyTest configuration (`testpaths = tests`)
├── src/                                       # Core library code (53 Python modules)
│   ├── core/                                  # Adducts, preprocessing, formula & split utilities
│   ├── models/                                # FPNet, MS2DeepScore, Spec2Mol-NP, rerankers
│   ├── search/                                # Spectral entropy, cosine & analog engines
│   ├── data/                                  # Pool loaders & schema utilities
│   └── inference/                             # Continuous evidence fusion & calibration
├── scripts/                                   # 608 builders, benchmarks, audits & deploy tools
│   ├── build_sota_submission_kernel.py        # Production meta-ranker kernel generator
│   ├── build_v90_kernel.py .. build_v151_to_v155_suite.py  # Versioned campaign builders
│   └── build_np_holdout_benchmark.py          # Calibrated NP holdout validation gate
├── kaggle_v10_kernel/ .. kaggle_v159_kernel/  # 157 generated Kaggle notebooks + metadata
├── docs/                                      # Technical docs & exported validation archive
│   ├── FINAL_CAMPAIGN_WRAPUP_20261209.md      # Complete v1–v159 campaign summary
│   ├── DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md  # Non-circular 1.15M-spectrum timsTOF audit
│   ├── submission_failure_and_success_analysis.md  # Forensic postmortem analysis
│   ├── architecture.md / experiments.md / validation.md
│   └── validation/                            # All 129 JSON experiment & submission records
└── tests/                                     # 73 unit, integrity & 4-tier E2E test files
    └── e2e/                                   # Tier 1–4 feature, boundary & real-spectrum checks
```

---

## Quick Verification & Usage

### Run Automated Verification Tests
```powershell
# Core kernel integrity, residual guards & Spec2Mol runtime suite
python -m pytest -q -p no:cacheprovider tests/test_v151_to_v155_kernels.py tests/test_v146_to_v150_kernels.py tests/test_v141_to_v145_kernels.py tests/test_v136_to_v140_kernels.py tests/test_v31_residual_rule.py tests/test_spec2mol_runtime.py tests/test_submission_fallbacks.py

# Regenerate the base meta-ranker Kaggle bundle
python scripts/build_sota_submission_kernel.py
```

---

## Citation & License

```bibtex
@software{kumar_casmi26_moleculeid_ms,
  author = {Abhishek Kumar},
  title  = {MoleculeID-MS: Multi-Channel MS/MS Molecular Structure Identification (CASMI 2026)},
  year   = {2026},
  url    = {https://github.com/ABHISHEK1139/MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra},
  note   = {Kaggle CASMI 2026: 0.524 MRR@25 (Rank 568 / 6,996 teams)}
}
```

Licensed under the [MIT License](LICENSE).
