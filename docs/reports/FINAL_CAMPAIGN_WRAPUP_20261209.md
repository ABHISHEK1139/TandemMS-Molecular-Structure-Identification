# CASMI 2026 Final Campaign Wrap-Up & Research Archive (v1–v159)

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (CASMI 2026 — MS/MS Molecular Structure Identification)  
**Metric:** MRR@25 (`RDKit 2026.03.3` `TautomerEnumerator().Canonicalize()` -> first 14 InChIKey chars)  
**Archive Date:** 2026-12-09  
**Best Official Kaggle Score:** **0.524** (`v156`, `abhishek6545/casmi26-v156-frontier-0-524-replay`, submission refs `59421298` / `59421303`; Rank **568 / 6,996** teams as checked 2026-12-06; top leaderboard `0.575`)

---

## 1. Score Trajectory Overview

| Era / Version | Kaggle Ref | Public LB | Key Milestone |
|---|---|---:|---|
| Early Physics (`v1`–`v9`) | `56472774` | `0.119` | Precursor neutral mass + spectral cosine baseline |
| 31-Feat Meta-Ranker (`v30`) | `56683406` | `0.314` | Bagged LightGBM ranker + conditional MS2Deep shield (`min_direct=0.5`) |
| Apex SOTA `v32` | `57276548` | `0.451` | Multi-evidence consensus parity (`ChEBI/LMSD`, `E2R2`, `FragGap`, PubChem margin) |
| Apex SOTA `v44` / `v55` | `57758588` / `57847184` | `0.477` / `0.478` | Physical bond-cleavage consensus + Sovereign Match Shield (`LIB_TAU=0.825`) + orthogonal RRF |
| Apex SOTA `v85` / `v93` | — / `58222945` | `0.482` / `0.483` | Multi-peak ($K \ge 10$) external library rescue (`TAU_GOLD=0.78`) |
| `v136`–`v140` Anchor | `58961923` (`v140`) | `0.509` | 47.7M Virtual NP Tier (`VT`) + `E180X 1.1` + `NPX` + `Dual-Neural v1+v80` (`v136`–`v140` saturated at `0.509`) |
| **`v156` Frontier Replay** | `59421298` / `59421303` | **`0.524`** | `V66AG` (`0.517`) + formula-consensus overlay + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` weak-group revert (`+0.015` over `v140`) |

---

## 2. Controlled Late-Stage Ablations (`v141`–`v159`)

| Version(s) | Submission Ref(s) | Kaggle LB | Tested Change & Scientific Outcome |
|---|---|---:|---|
| `v141`–`v145` | `59117499`..`59190293` | `0.462`–`0.466` | Uncalibrated replacement of `v80`/`fold0` with `DreamsFP D2` + `Spec2Mol-NP`; broke PubChem unnormalized margins and `build_consensus` diversity (`-0.043` to `-0.047`). |
| `v146`–`v150` | `59238609`..`59239537` | `0.468`–`0.502` | Strictly isolated `s2m_ct` + `D2` ablations (`v146` VT `0.502`, `v147` Main contrastive `0.497`, `v148` Main+D2 `0.498`, `v149` scale-locked PC `0.482`, `v150` synergy `0.468`); confirmed `s2m_ct` and `D2` in `pc_runner` regressed LB (`-0.007` to `-0.041`). |
| `v151` | `59315930` | `0.503` | Isolated clean VT Stage-2 `0.375 x1 + 0.15 D2_tan + 0.15 D2_cos` (Stage-1 `fpnet` untouched, zero `s2m_ct`). Local CV gained `+0.0259` on `NP250` and `+0.0293` on `TD_f0`, but LB dropped `-0.006`. |
| `v152` | `59315931` | `0.502` | Isolated clean scale-locked Main `3way+D2`, fixing `neural_ok.all()`. Local `NP250 +0.0135`, LB `-0.007`. |
| `v153` | `59316032` | `0.509` | Post-VT Monotonic `TrainRet` (`mp>=4`, `0.97->1, 0.90->2, 0.85->4`). Exact parity (`0.509`), confirming `v140` stack saturation. |
| `v154` | `59316475` | `0.508` | Calibrated `RR8` (`V8='BOTH'`, Rank-1 locked, `alpha=0.50`). Local `NP250 +0.0026`, LB `-0.001`. |
| `v155` | `59316750` | `0.497` | Combined `v151+v152+v153+v154` synergy (`-0.012`), matching additive negative sum `-0.006 - 0.007 + 0.0 - 0.001 = -0.014`. |
| **`v156`** | `59421298` / `59421303` | **`0.524`** | Faithful public-frontier replay (`V66AG` + overlay + `AN2` + `ICE+GL` + `STRAT` weak-group revert). Reached campaign best **`0.524`**. |
| `v157` | `59421300` / `59421304` | `0.508` | Public `"0.530"` superset (`+NLC+C1+FCLC+SDR`); `-0.016` below `v156`, proving advertised `0.530` extra stages do not reproduce. |
| `v158` / `v159` | — | `COMMIT COMPLETE` | Prepared one-line `STRAT_SNAPSHOT` (`pre_an2` / `pre_icegl2`) ablations (`kaggle_v158_kernel`, `kaggle_v159_kernel`). |

---

## 3. Core Empirical Conclusions Preserved in This Repository

1. **Candidate Pool Coverage is Not the Ceiling (93.94% timsTOF Coverage):** Verified on `1,154,969` timsTOF rows in `train.parquet` (`+/-4.25` ppm, [DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md](DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md)). The earlier 47% coverage hypothesis came from the circular DC holdout deleting 52.8% of truths.
2. **Validation Doctrine:** Legacy synthetic holdouts (`Layer A` / `v4`) and local 250-molecule rerank CV (`NP250`) failed to transfer additive weights (`v31`–`v35`, `v151`–`v155`) onto hidden test natural products. Any architectural change should be verified on non-circular timsTOF ordering and weak-group cohorts.
3. **Where the Remaining Headroom (`0.524 -> 0.575`) Lives:** `270 / 400` (`67.5%`) visible test molecules fall in the weak group lacking strong positive-mode library cosine (`< 0.825`), dominated by same-formula regio/constitutional isomers where current public/rerank heuristics saturate around `~0.524`.

---

## 4. Key Repository Contents

- `src/`: Core retrieval, adduct neutralization, preprocessing, and neural model runtimes (`fpnet`, `ms2deepscore_engine`, `spec2mol_np`, `spec2mol_runtime`, `v23_peak_graph`).
- `scripts/`: Complete suite of kernel builders (`build_sota_submission_kernel.py`, `build_v90_kernel.py` through `build_v151_to_v155_suite.py`), diagnostic/audit tools, and evaluation harnesses.
- `kaggle_v10_kernel/` .. `kaggle_v159_kernel/`: Complete generated Kaggle submission notebooks and `kernel-metadata.json` definitions across the campaign.
- `tests/`: Unit, regression, integrity, and 4-tier E2E test suites (`TEST_INFRA.md`).
- `docs/` & `docs/validation/`: Technical architecture docs, postmortem analysis reports, and all `129` exported validation/experiment JSON records (`docs/validation/*.json`).
