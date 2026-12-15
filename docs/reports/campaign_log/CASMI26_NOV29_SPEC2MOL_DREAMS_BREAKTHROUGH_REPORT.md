# CASMI 2026 · Nov 29 UTC Research Breakthrough Report (`v141` – `v145`)
**Competition:** Enveda CASMI 2026: MS/MS to Molecule ID (`enveda-CASMI26-molecule-id-mass-spectra`)  
**Previous Verified Best:** `0.509` (`v136` – `v140`)  
**Nov 29 UTC Quota:** `3/5` Submitted (`v141`: Refs `59117499`, `59117515`, `59117681` scoring), `2/5` Reserved for Fixed `v142` & `v145`

---

## 1. Original Research & Audit Findings ([fp_scorer_benchmark_v3_fixed.json](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/artifacts/validation/fp_scorer_benchmark_v3_fixed.json))

Using leak-free timsTOF benchmarks (`250` unseen `enveda-np-examples`, `348` in-pool `timstoof_disjoint_v1`, and `74` `fold0`-unseen queries):

1. **Upstream Backbone Bottleneck Identified:**
   - The deployed cross-modal scorers (`scorer_v2` / `scorer_v80`) scored only **`0.3568` MRR@25** on `enveda-np-examples` (`20.8%` Top-1), while `scorer_x1full` scored **`0.4926`**.
   - `fpnet_fold0` scored **`0.5400`** (`0.8687` on `timstoof_fold0`), whereas **`ahmedberatozer/casmi26-dreamsfp-d2` (`dreamsfp_d2.pt`)** — absent from both `PubChem` and `47.7M VT` — scored **`0.6799`** (`0.9595` on `timstoof_fold0`).
   - Upgrading to **`D2 + 0.5*FPNet_A + 0.3*x1full`** (`v141`) lifted `enveda-np-examples` MRR@25 from **`0.6529` → `0.6954` (+0.0425 MRR, +5.2% Top-1)** and `timstoof_fold0` from **`0.9302` → `0.9527`**.

2. **Custom Scaffold-Disjoint `Spec2MolNP` & Audit Refinements:**
   - Trained `33.37M`-param dual-head Transformer [spec2mol_np.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/src/models/spec2mol_np.py) (`10,226-bit` FP + `256-d` InfoNCE contrastive) on `2,099,523` purged training spectra ([prepare_spec2mol_data.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/prepare_spec2mol_data.py)) to **step 5,298** (`mrr_comb = 0.4382` on `enveda-np-examples`, `+0.0814` over `scorer_v80`).
   - **Audit Catch & Fix:** Mixing `s2m_fp` logits into Stage-1 `UnifiedLogitBank` (`use_s2m=True`) diluted stronger `D2`+`A` FP scores (`0.6954 → 0.6866` Main, `0.6930 → 0.6783` VT). Removing `s2m_fp` from Stage-1 while keeping `Spec2MolNP` contrastive (`s2m_ct`) + adding continuous Tanimoto (`tan_w`) & length-normalized dot (`dn_w`) calibration + fixing per-row outsider `kit` masking ([spec2mol_runtime.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/src/models/spec2mol_runtime.py)) pushed measured performance even higher:

| Benchmark | `v141` (`D2+0.5A+0.3x1`) | **Fixed `v142`** (`D2[dot+tan+dn]+A[dot+tan]+x1+0.15ct`) | Lift vs `v141` |
|:---|:---:|:---:|:---:|
| **`enveda-np-examples` (250 unseen)** | `0.6954` (`R@1 0.556`) | **`0.7030`** (`R@1 0.568`, 6 rescues / 3 damages) | **`+0.0076`** (`+0.0501` vs VT cur) |
| **`timstoof_disjoint_v1` (348 all)** | `0.9543` (`C2 0.9499`) | **`0.9552`** (`C2 0.9550`, 6 rescues / 5 damages) | **`+0.0009`** (`+0.0051` C2) |
| **`timstoof_fold0` (74 unseen)** | `0.9527` | **`0.9662`** | **`+0.0135`** |
| **VT Stage 2 (`vt_runner` + `w_s2m_ct=0.20`)** | `NP 0.6930` / `TD 0.9508` | **`NP 0.6970`** / **`TD 0.9521`** | **`+0.0040`** / **`+0.0013`** |

   - **Negative Result Recorded & Rejected:** A 32-feature scaffold-disjoint `LGBMRanker` overfit on `TD_f0` (`0.9527 → 0.9640`) and collapsed on blind `enveda-np-examples` (`0.6954 → 0.6289`, `-0.0665`). Rejected.

---

## 2. Verification & Deployment State

- **Full Test Suite:** `tests/` (excluding long gate) passed (`5` legacy `v56` skipped), `test_adversarial_challenger_gate1.py` passed `3/3`, and all targeted runtime + kernel + validation tests ([test_spec2mol_runtime.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_spec2mol_runtime.py), [test_v141_to_v145_kernels.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_v141_to_v145_kernels.py), [test_v31_residual_rule.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_v31_residual_rule.py), [test_disjoint_benchmark.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_disjoint_benchmark.py), [test_hard_holdout.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/tests/test_hard_holdout.py)) **passed 100% (`6/6` on Spec2Mol+v141-v145 suite)**.
- **Safe Deployment Guard:** Cancelled the old orchestrator before it could submit stale `v142 v1` / `v143 v1` (`use_s2m=True` builds currently draining Kaggle's 2-GPU batch queue). Launched [deploy_fixed_v142_v145.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/deploy_fixed_v142_v145.py), which enforces `min_version >= 2` on `v142` and pushes fresh fixed `v142` + `v145` for the remaining **2/5** daily quota once GPU slots free, while tracking `v141` (`59117499`, `59117515`, `59117681`) into [today_submissions_20261129_fixed.json](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/artifacts/validation/today_submissions_20261129_fixed.json).
