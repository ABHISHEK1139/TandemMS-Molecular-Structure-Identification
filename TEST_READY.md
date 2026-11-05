# TEST_READY: CASMI 2026 E2E Test Suite

## Status: READY
All 78 opaque-box end-to-end test cases across Tiers 1-4 are implemented, executed, and passing.

## Test Inventory & Coverage Summary

| Tier | Category | Target | Implemented | Status | Files |
|:-----|:---------|:------:|:-----------:|:------:|:------|
| **Tier 1** | Feature Coverage (R1-R5) | ≥ 25 | **30** | PASSED | `tests/e2e/test_tier1_features.py` |
| **Tier 2** | Boundary & Corner Cases (R1-R5) | ≥ 25 | **30** | PASSED | `tests/e2e/test_tier2_boundaries.py` |
| **Tier 3** | Cross-Feature Interactions | ≥ 10 | **12** | PASSED | `tests/e2e/test_tier3_combinations.py` |
| **Tier 4** | Real-World Application Scenarios | ≥ 5 | **6** | PASSED | `tests/e2e/test_tier4_scenarios.py` |
| **Total** | Full E2E Test Suite | **≥ 65** | **78** | **PASSED** | `tests/e2e/` |

---

## Feature Coverage Matrix

| Feature | Requirement | Tier 1 Tests | Tier 2 Tests | Tier 3 Pairs | Tier 4 Scenarios | Total |
|:--------|:------------|:------------:|:------------:|:------------:|:----------------:|:-----:|
| **R1** | Quartic Priority Shielding ($10000 \cdot \text{sim}^4$) | 6 | 6 | 4 | 3 | **19** |
| **R2** | Kinetic Isomer Discrimination | 6 | 6 | 4 | 2 | **18** |
| **R3** | Candidate Expansion for Novels (48 SMARTS) | 6 | 6 | 4 | 2 | **18** |
| **R4** | Leak-Free Holdout Benchmark Gate (150 Mols) | 6 | 6 | 4 | 2 | **18** |
| **R5** | Kaggle Submission & Resource Compliance | 6 | 6 | 4 | 3 | **19** |

---

## Test Execution Command & Verification Results

### How to Run Tests
```bash
pytest tests/e2e/
```

### Execution Output
```text
============================= test session starts =============================
rootdir: c:\Users\ak612\OneDrive\Desktop\kaggle chemistry
configfile: pytest.ini
testpaths: tests
collected 78 items

tests/e2e/test_tier1_features.py ..............................          [ 38%]
tests/e2e/test_tier2_boundaries.py ..............................        [ 76%]
tests/e2e/test_tier3_combinations.py ............                        [ 92%]
tests/e2e/test_tier4_scenarios.py ......                                 [100%]

============================== 78 passed in 23.44s ==============================
```

---

## Real-World Application Scenarios (Tier 4)

1. **Scenario 1: Class 1 Known Reference Query Execution** (`test_scenario_1_class1_known_reference_query_execution`)
   - Precursor ingestion, candidate retrieval, quartic shielding ($+10000 \cdot \text{sim}^4$), Top-25 truncation, tautomer-canonical InChIKey14 deduplication.
   - Guaranteed Top-1 hit with Reciprocal Rank = 1.0000 on reference queries.

2. **Scenario 2: Class 2 Positional Isomer Disambiguation** (`test_scenario_2_class2_positional_isomer_disambiguation`)
   - Resolves combinatorial fragmentation ties among isobaric structural isomers (C6H12O2 ester isomers).
   - Bond-cleavage fragment ion generation, MS2 peak explainability, slot-preserving formula z-score fusion.

3. **Scenario 3: Class 3 Novel Natural Product Derivation** (`test_scenario_3_class3_biotransformation_novel_derivation`)
   - Simulates novel natural products absent from catalog; retrieves top analog scaffold parent.
   - 48 SMARTS biotransformation engine matches exact mass delta ($\pm 3$ mDa); generates valid sanitized candidates tagged with `is_derived = True`.

4. **Scenario 4: Full 150-Molecule Leak-Free Holdout Benchmark Run** (`test_scenario_4_full_150_molecule_leak_free_holdout_benchmark`)
   - Evaluates full 150-molecule distribution-matched holdout (`benchmark/holdout_truth.json`).
   - Verifies 40/40 Top-1 on D1, zero leakage on D2 and D3, and baseline reproduction at 0.2667 MRR@25.

5. **Scenario 5: 400-Molecule Kaggle Submission Format & Deduplication** (`test_scenario_5_400_molecule_kaggle_submission_format_and_deduplication`)
   - Validates production `submission.csv` (400 rows, matching molecule IDs, semicolon delimited, $\le 25$ candidates).
   - Enforces strict InChIKey14 deduplication and official validator `metric.validate_submission()`.

6. **Scenario 6: Resource & Runtime Envelope Verification** (`test_scenario_6_resource_and_runtime_envelope`)
   - Verifies throughput and latency bounds; confirms 400-molecule processing easily fits within 2-hour timeout and 16GB RAM limits.

---

## Test Artifacts Created

- `tests/e2e/__init__.py`: Package initialization.
- `tests/e2e/conftest.py`: Fixtures, interface contracts (M1-M4, M2-M4, M3-M4), benchmark loaders.
- `tests/e2e/test_tier1_features.py`: 30 primary feature coverage tests for R1-R5.
- `tests/e2e/test_tier2_boundaries.py`: 30 boundary, corner case, tolerance, and extreme input tests.
- `tests/e2e/test_tier3_combinations.py`: 12 pairwise and multi-channel interaction tests.
- `tests/e2e/test_tier4_scenarios.py`: 6 real-world end-to-end application scenarios.
- `TEST_READY.md`: This test readiness declaration.
