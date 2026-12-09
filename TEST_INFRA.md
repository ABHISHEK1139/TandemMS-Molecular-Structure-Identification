# CASMI 2026 E2E Test Infrastructure & Verification Architecture

## 1. Executive Summary & Verification Mission

The CASMI 2026 Molecular Structure Identification System (`enveda-CASMI26-molecule-id-mass-spectra`) identifies candidate molecular structures from tandem mass spectrometry (MS/MS) data acquired on Bruker timsTOF instruments. The official competition benchmark evaluates predictions using Mean Reciprocal Rank over the top 25 candidates (**MRR@25**), where structural identity is defined by RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` matching on the first InChIKey block (14 characters).

This document formalizes the complete End-to-End (E2E) testing infrastructure, documenting the 4-tier testing methodology, feature inventory, test architecture, real-world application scenarios, and quality gate thresholds.

The E2E test suite adheres strictly to an **opaque-box methodology**: it exercises all core features as an external evaluator/consumer, verifying end-to-end input/output contracts, mathematical invariance, physical mass accuracy, and offline execution integrity without coupling to internal private states.

---

## 2. 4-Tier Testing Methodology

The E2E test suite is partitioned into four distinct validation tiers designed to guarantee correctness across all operational regimes:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       E2E 4-Tier Test Architecture                          │
├─────────────────────────────────────────────────────────────────────────────┤
│  Tier 1: Feature Coverage (28 tests)                                       │
│  - Primary behavior / happy path verification across Features 1-5           │
│  - Mathematical constants, formulas, AST structure, and shield invariants  │
├─────────────────────────────────────────────────────────────────────────────┤
│  Tier 2: Boundary & Corner Cases (28 tests)                                │
│  - Float precision thresholds, edge boundaries, extreme masses (50-1800 Da) │
│  - Non-positive inputs, NaN safety, malformed SMILES, and zero division    │
├─────────────────────────────────────────────────────────────────────────────┤
│  Tier 3: Cross-Feature Combinations (6 tests)                               │
│  - Pairwise and multi-feature interaction pipelines                         │
│  - Clean adduct mass -> 8.5 ppm window -> Shield -> Tautomer Dedup -> Top 25│
├─────────────────────────────────────────────────────────────────────────────┤
│  Tier 4: Real-World timsTOF Scenarios (5 tests)                            │
│  - Real competition spectra (test.parquet, 400 molecules, 1213 spectra)     │
│  - Heterogeneous multi-CE arrays, positive/negative modes, isomer stability │
│  - Full fleet submission validation via official metric.validate_submission │
└─────────────────────────────────────────────────────────────────────────────┘
```

1. **Tier 1 — Feature Coverage ($\ge 5$ tests per feature, 28 tests total)**:
   Verifies the primary behavior (happy path) for every feature under specification. Asserts that each component adheres to physical constants, theoretical mass deltas, AST structures, and algorithmic invariants under nominal inputs.
2. **Tier 2 — Boundary & Corner Cases ($\ge 5$ tests per feature, 28 tests total)**:
   Stress-tests numerical stability, tolerance boundaries, float underflow/overflow, empty or single-element collections, degenerate spectra, invalid or corrupted SMILES, and missing metadata. Guarantees that the pipeline fails gracefully without uncaught exceptions.
3. **Tier 3 — Cross-Feature Combinations (6 tests total)**:
   Exercises pairwise and multi-feature interaction pipelines where the output of one feature feeds into another. Validates that assumptions made across interfaces (e.g., neutral mass derivation feeding into precursor windowing, or sovereign shield locking Rank 1 prior to tautomer deduplication) remain valid under end-to-end execution.
4. **Tier 4 — Real-World Application Scenarios (5 tests total)**:
   Executes realistic timsTOF mass spectrometry workloads utilizing spectra from the official competition test set (`dataset/test.parquet`). Exercises multi-CE array parsing, positive/negative mode adducts, external library rescues, positional isomer disambiguation, and full 400-molecule fleet submission formatting.

Total Test Suite Size: **67 tests** (28 + 28 + 6 + 5 = 67).

---

## 3. Feature Inventory & Technical Specifications

| # | Feature Name | Core Responsibility | Key Invariants & Parameters | Target Milestone | Source |
|---|--------------|---------------------|-----------------------------|------------------|--------|
| **1** | **Kernel AST & Offline Execution** | Python AST validity, offline execution, fail-loud RDKit bootstrap | Zero forbidden network modules (`requests`, `socket`, `urllib`), `enable_internet=False`, `/kaggle/input/**/rdkit-*.whl` globbing with `--no-index` pip install | E2E-M1 | `PROJECT.md` M3, `ORIGINAL_REQUEST.md` R4 |
| **2** | **Clean 7-Adduct Neutral Mass Derivation** | Physical neutral mass calculation across 7 verified adducts | Exact mass deltas for `[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M+CH2O2-H]-`, `[M+Cl]-`. Electron mass accounting ($m_e = 0.00054858$ Da). Total exclusion of water-loss adducts. | E2E-M1 | `PROJECT.md` Architecture §2, `src/core/adducts.py` |
| **3** | **Precursor m/z Windowing** | Candidate retrieval from 788k universe with systematic shift | $-1.4$ ppm timsTOF systematic offset correction ($M_{\text{cal}} = M_0 \times (1 - 1.4\times 10^{-6})$). Primary 8.5 ppm window ($\pm 4.25$ ppm). Fallback 30.0 ppm window. Progressive backfill sequence. | E2E-M1 | `PROJECT.md` Architecture §3, `artifacts/validation/coverage_noncircular_timsTOF.json` |
| **4** | **Tautomer Canonical Deduplication** | InChIKey-14 skeletal deduplication to reclaim dead candidate slots | RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` on first 14 InChIKey characters. Unconditional Rank-1 preservation. Mergesort stable ordering. Pruning tautomers from Ranks 2-25. | E2E-M1 | `PROJECT.md` Architecture §7, `artifacts/ref_casmi26/metric.py` |
| **5** | **Sovereign Match Shield Protection** | Locking authentic Rank-1 candidates against false-positive demotions | `LIB_TAU = 0.825` internal confidence shield. `TAU_GOLD = 0.78` and `K_PEAKS >= 10` external library rescue filter. Total abolition of Silver Tier (`TAU_SILVER`, `K_SILVER`). Clean 7-adduct prior table. | E2E-M1 | `PROJECT.md` Architecture §6, `ORIGINAL_REQUEST.md` R2 |

---

## 4. Test Suite Architecture & Directory Layout

The E2E test suite is located in `tests/e2e/` and organized into dedicated modules per test tier:

```
tests/e2e/
├── __init__.py                   # Package marker
├── conftest.py                   # Shared fixtures, mock pools, cosine scorer, overlay executor
├── test_tier1_features.py        # Tier 1: 28 Feature Coverage Tests (F1-F5)
├── test_tier2_boundaries.py      # Tier 2: 28 Boundary & Corner Case Tests (F1-F5)
├── test_tier3_combinations.py    # Tier 3: 6 Cross-Feature Combination Tests
└── test_tier4_scenarios.py       # Tier 4: 5 Real-World timsTOF Application Scenarios
```

### Shared Test Infrastructure (`tests/e2e/conftest.py`)
- **`CLEAN_7_ADDUCTS` & `THEORETICAL_7_ADDUCTS`**: Exact mass dictionaries with theoretical physical mass deltas.
- **`official_key14(smiles)`**: Official tautomer-canonical InChIKey-14 generator using `TautomerEnumerator().Canonicalize()`.
- **`dedup_smiles(cand_list, max_cands=25)`**: Production deduplication loop with unconditional Rank-1 lock.
- **`MockCandidatePool`**: High-performance sorted candidate pool supporting closed-interval binary window search.
- **`calc_cosine(qmz, qit, rmz, rit, tol=0.01)`**: Vectorized MS/MS cosine similarity calculator with $+10^{-12}$ zero-division protection.
- **`run_cell23_overlay(...)`**: Isolated test harness executing Cell 23 Sovereign Match Shield overlay logic.
- **`create_synthetic_environment(...)`**: Generates temporary mock file hierarchies for offline testing.
- **`_as_ce_scalar(ce)`**: Collision energy extractor handling scalar, list, and multi-CE numpy array inputs.

---

## 5. Traceability Matrix

| Feature | Requirement Reference | Tier 1 (Coverage) | Tier 2 (Boundary) | Tier 3 (Combination) | Tier 4 (Scenario) |
|---|---|---|---|---|---|
| **Feature 1**: Kernel AST & Offline | `ORIGINAL_REQUEST.md` R4 | `test_t1_f1_01` to `06` (6 tests) | `test_t2_f1_01` to `06` (6 tests) | `test_t3_04` | `test_t4_scen5` |
| **Feature 2**: Clean 7-Adduct Mass | `PROJECT.md` Architecture §2 | `test_t1_f2_01` to `06` (6 tests) | `test_t2_f2_01` to `06` (6 tests) | `test_t3_01`, `test_t3_05` | `test_t4_scen2`, `test_t4_scen3` |
| **Feature 3**: Precursor Windowing | `PROJECT.md` Architecture §3 | `test_t1_f3_01` to `05` (5 tests) | `test_t2_f3_01` to `05` (5 tests) | `test_t3_01`, `test_t3_02` | `test_t4_scen1`, `test_t4_scen2` |
| **Feature 4**: Tautomer Dedup | `PROJECT.md` Architecture §7 | `test_t1_f4_01` to `05` (5 tests) | `test_t2_f4_01` to `05` (5 tests) | `test_t3_02`, `test_t3_03`, `test_t3_05` | `test_t4_scen4`, `test_t4_scen5` |
| **Feature 5**: Sovereign Shield | `ORIGINAL_REQUEST.md` R2 | `test_t1_f5_01` to `06` (6 tests) | `test_t2_f5_01` to `06` (6 tests) | `test_t3_03`, `test_t3_04` | `test_t4_scen1`, `test_t4_scen4` |
| **Full Pipeline Integration** | `PROJECT.md` Milestone E2E-M1 | — | — | `test_t3_06` | `test_t4_scen5` |

---

## 6. Execution Command & Acceptance Gate

### Canonical Python Environment
The E2E test suite must be executed using the canonical project Python interpreter:
```powershell
$PY = 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe'
```

### Official Test Command
```powershell
& 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe' -m pytest -q -p no:cacheprovider tests/e2e
```

### Coverage & Acceptance Thresholds
- **Tier 1 (Feature Coverage)**: 28 / 28 passed (100%).
- **Tier 2 (Boundary & Corner Cases)**: 28 / 28 passed (100%).
- **Tier 3 (Cross-Feature Combinations)**: 6 / 6 passed (100%).
- **Tier 4 (Real-World Application Scenarios)**: 5 / 5 passed (100%).
- **Total Suite Execution**: Exactly **67 passed, 0 failed** with exit code 0.
- **Execution Time**: $< 60$ seconds.
