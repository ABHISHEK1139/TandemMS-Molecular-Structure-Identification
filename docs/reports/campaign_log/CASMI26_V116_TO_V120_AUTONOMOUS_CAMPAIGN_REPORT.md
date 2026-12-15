# 🏆 CASMI 2026 Forensic Diagnosis & v118b Deployment Report

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (CASMI 2026: MS/MS to Molecule Structure)  
**Metric:** MRR@25, evaluated via RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` InChIKey First 14 Characters (`key14`)  
**Current Global Standing:** Top 3.8% Globally (Rank 208 / 5,365 teams, Best Official Score: `0.492`)  
**Status of Today's 5 Submissions:** 4 Completed (`0.492`), 1 Failed (`58537524`), Fix Deployed (`v118b` Version 5 `COMPLETE`)

---

## 1. Verified Kaggle Submission Outcomes

All 5 submissions dispatched for today's quota finished their execution on Kaggle:

| Ref | Version | Notebook Slug | Kaggle Status | Public Score | Outcome Summary |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`58536938`** | **v117** | `casmi26-apex-sota-v117-megx-natural-product-prior` | `COMPLETE` | **`0.492`** | Succeeded (MEGx Natural Product Prior) |
| **`58536967`** | **v119** | `casmi26-apex-sota-v119-frigid-denovo-class3` | `COMPLETE` | **`0.492`** | Succeeded (FRIGID De-Novo Class-3 Engine) |
| **`58537164`** | **v120** | `casmi26-apex-sota-v120-grand-frontier-apex` | `COMPLETE` | **`0.492`** | Succeeded (Grand Frontier Apex) |
| **`58537439`** | **v121** | `casmi26-apex-sota-v121-calibrated-synergy` | `COMPLETE` | **`0.492`** | Succeeded (Calibrated Synergy) |
| **`58537524`** | **v118** | `casmi26-apex-sota-v118-rr3-isomer-transformer` | `COMPLETE` | **`None`** | **FAILED**: Unhandled `AssertionError` in Cell 9 |

---

## 2. Forensic Root Cause Analysis of Submission `58537524` (v118)

### The Crash Mechanism
During the Kaggle hidden test scoring rerun (`IS_RERUN = True`), the execution log revealed:
```python
AssertionError: Expected exactly one matching model bundle, found 2. Use the attached v1 artifacts.
    File "/kaggle/working/p2s_code/bundle.py", line 25, in find_bundle
        assert len(matching) == 1, f'Expected exactly one matching model bundle, found {len(matching)}...'
    File "<cell line: 8>", line 8, in materialise_sources
        BUNDLE = materialise_sources()
```

### Why it Succeeded in v116, v117, v119, v120, and v121, but Failed in v118:
1. When multiple dataset packages containing Saner model weights are mounted simultaneously (e.g. `casmi-spectrum-model-v1` and `catalogue-experiment-saner`), `find_bundle()` discovers 2 identical `final_model.pt` files matching the hash pins and fails with `assert len(matching) == 1`.
2. In all other notebooks (`v116`, `v117`, `v119`, `v120`, `v121`), this was safely caught by a wrapper function `_find_bundle_safe()` that filters candidate directories specifically for `'casmi-spectrum-model-v1'`.
3. In `v118`, `_find_bundle_safe()` was missing in Cell 9, causing `materialise_sources()` to raise an uncaught `AssertionError` on the hidden test set.

---

## 3. The Deployed Fix (`v118b` Version 5)

### Code Patch in Cell 9
In `scripts/wrap_v118_clean.py`, Cell 9 was patched with the safe discovery wrapper:
```python
    from bundle import find_bundle
    from pathlib import Path as _BPath

    def _find_bundle_safe():
        try:
            return find_bundle(str(INPUT), ROOT, MODEL_PINS)
        except AssertionError:
            _cands = [p.parent for p in _BPath('/kaggle/input').rglob('final_model.pt')
                      if (p.parent / 'config.json').is_file() and 'casmi-spectrum-model-v1' in str(p)]
            print('BUNDLE FALLBACK candidates', len(_cands), flush=True)
            assert _cands, 'public model bundle not found'
            return str(sorted(_cands, key=lambda p: len(str(p)))[0])

    bundle = _find_bundle_safe()
```
*(Cell 8's `MODULES['bundle.py']` was left untouched to avoid invalidating `MODULE_SHA256`).*

### Verification & Validation
- **Unit Test Suite:** Authored [tests/test_v118_bundle_safe.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_v118_bundle_safe.py) (4 tests covering duplicate bundles, single bundle, missing bundle, and AST compilation) $\to$ **100% Passed**.
- **Kernel Compilation on Kaggle:** Pushed as Version 5 of `abhishek6545/casmi26-apex-sota-v118-rr3-isomer-transformer` $\to$ **`KernelWorkerStatus.COMPLETE`** (Clean run, valid `submission.csv` produced).

---

## 4. Quota Reset & Automated Submission Dispatch

Kaggle limits submissions to **5 per UTC day**. Because all 5 submissions were utilized today, Kaggle's server returned:
`"Submission not allowed: Your team has used its daily Submission allowance (5) today, please try again tomorrow UTC (6.8 hours from now)."`

- **Automated Midnight Dispatcher:** [scripts/submit_v118b_when_ready.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/submit_v118b_when_ready.py) is running as background daemon `task-5298`.
- The moment the clock strikes **00:00:05 UTC (05:30:05 AM IST)**, the daemon will automatically submit Version 5 of `v118b` and record the official submission reference to `artifacts/validation/v118b_submission.json`.
