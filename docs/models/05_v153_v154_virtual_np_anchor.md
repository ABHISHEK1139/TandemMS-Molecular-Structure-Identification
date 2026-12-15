# Public `0.509` Anchor — `v153` / `v154` Clean Virtual NP + `TrainRet` / `RR8` (`0.358` Private / `0.509` Public LB)

- **Rank:** **Clean Custom-Backbone Anchor (`0.358` Private · `0.509` / `0.508` Public)** (alongside `v138` `0.359`/`0.509`, `v148` `0.358`/`0.498`, `v151` `0.358`/`0.503`)
- **Kaggle Kernels:** `abhishek6545/casmi26-sota-v153-trainret-mp4-monotonic` (`v153`) & `abhishek6545/casmi26-sota-v154-rr8-lock1-alpha050` (`v154`)
- **Kaggle Submissions:** `v153 ref 59316032` (`0.509` Public / `0.358` Private) & `v154 ref 59316475` (`0.508` Public / `0.358` Private), `2026-12-03`
- **Builder & Guard Files:** [`scripts/build_v151_to_v155_suite.py`](../../scripts/build_v151_to_v155_suite.py), [`scripts/build_sota_submission_kernel.py`](../../scripts/build_sota_submission_kernel.py), [`tests/test_v151_to_v155_kernels.py`](../../tests/test_v151_to_v155_kernels.py), [`tests/test_v31_residual_rule.py`](../../tests/test_v31_residual_rule.py)
- **Validation Receipts:** [`docs/validation/v151_v155_submissions.json`](../validation/v151_v155_submissions.json), [`docs/validation/v151_v155_local_benchmarks.json`](../validation/v151_v155_local_benchmarks.json), [`docs/reports/FINAL_CAMPAIGN_WRAPUP_20261209.md`](../reports/FINAL_CAMPAIGN_WRAPUP_20261209.md)

---

## 1. Executive Summary & Historical Context

Before switching lineage to `V66AG` / `Iter17` (`#1–#4`), our from-scratch engineering stack scaled across 150 iterations:
`v1–v9 (0.119)` $\rightarrow$ `v30 (0.314)` $\rightarrow$ `v32 (0.451)` $\rightarrow$ `v44/v55 (0.478)` $\rightarrow$ `v85/v93 (0.483)` $\rightarrow$ `v136–v140 (0.509 Public / 0.358 Private)`.

`v153` and `v154` (`2026-12-03`) are the **cleanest, bug-fixed expressions of that custom backbone** — stripping out the `s2m_ct`, stage-1 `D2` displacement, and `neural_ok.all()` silent dropout errors exposed in `v141–v150`, and testing each proposed enhancement strictly in isolation.

---

## 2. Step-by-Step Build Architecture

### Step 1 — Calibrated Physics Retrieval + `47.7M` Virtual Natural Products (`casmi26-vt0`)
- Clean 7-adduct precursor neutralization + **`-1.4 ppm`** instrument shift (`8.5 ppm` main / `30 ppm` fallback / `20 ppm` direct / `±200 Da` analog window).
- Searches `COCONUT + ChEBI/LMSD + novel` (`788K+` structures) augmented by **`casmi26-vt0` (`47.7M` 1-step derivative Virtual Natural Products)** covering single enzymatic modifications (methylation, hydroxylation, acetylation, glycosylation, sulfation, demethylation).

### Step 2 — `E180X 1.1` Synthetic Demotion & `NPX` Prior
- Applies a 50K-sample trained natural-product vs synthetic classifier (`AUC = 0.9999` holdout) to demote `Enveda-180`-like manufactured drug scaffolds when natural product evidence competes inside ambiguous candidate windows.

### Step 3 — Sovereign Match Shield (`0.825`), `K >= 10` ExtLib & Dual-Neural Backbone
- **Sovereign Shield (`LIB_TAU = 0.825`)** protects confident library hits from displacement.
- **`K >= 10` Fragment Peak Gate (`v93`)** admits lower library cosines (`0.78–0.825`) only when `>= 10` fragment peaks align (`0.483` LB).
- **Scale-Locked Dual Neural + 31-Feature GBDT Ranker (`v30` -> `v140`):** `12` bagged rankers (`d6/it500/lr0.03/leaf80/l2=1.0`, seeds `0..3`) with `8` `AnalogIndex` features, `v1 + v80` neural scorers, conditional `MS2DeepScore` shield (`min_direct = 0.50`), and **`W_FPNET_RESIDUAL = W_MS2DEEP_RESIDUAL = 0.0`** (permanently guarded by `test_v31_residual_rule.py`).

### Step 4 — Exact Isolated Changes in `v153` and `v154`
- **`v153` — Post-VT Monotonic `TrainRet (mp >= 4)` Spectral Retrieval:**
  - Indexes non-`enveda-180` spectra in `train.parquet` using `0.01 Da` binned sqrt cosine (`cap = 40` peaks, `12 ppm + 0.003 Da` tolerance, requiring **`matched_peaks >= 4`**).
  - Applies strictly **monotonic** tier promotions without ever demoting a higher-ranked stereochem-free InChIKey-14 entry:
    - `cosine >= 0.97` $\rightarrow$ promote to **Rank 1**
    - `cosine >= 0.90` $\rightarrow$ promote to **Rank 2**
    - `cosine >= 0.85` $\rightarrow$ promote to **Rank 4**
  - Cleanly deduplicates out-of-list `normalized_smiles` by 14-char InChIKey connectivity.
  - Local `eval_train_ret_refined.py`: `dC1 = +0.0275`, `dC2 = -0.0003`, weighted `NET = +0.00412` | **Kaggle: `0.509` Public / `0.358` Private**.
- **`v154` — Isolated Calibrated Same-Formula Isomer Reranker (`RR8`):**
  - Repaired why upstream public notebooks disabled `RR8` (`alpha=1.0, lock1=False` lost `-0.0094` on `NP250`).
  - Explicitly locks Rank 1 (`frozen[smis[0]] = True`) and calibrates **`RR8_ALPHA = 0.50`** (`V8 = 'BOTH'`).
  - Local `eval_rr8_top5_isomers.py`: `NP250 +0.0026` (`0.6678 -> 0.6705`), `0` Rank-1 losses | **Kaggle: `0.508` Public / `0.358` Private**.

---

## 3. Complete `v151`–`v155` Isolation Matrix (Proof of Stack Saturation)

| Arm | Ref | Isolated Mechanism Tested | Local `NP250` | Public LB | Private LB | Key Diagnostic Conclusion |
|---|---|---|---:|---:|---:|---|
| **`v151`** | `59315930` | Clean VT Stage-2 `D2_tan+D2_cos` (`0.15/0.15`), Stage-1 `fpnet` untouched | `+0.0259` (`TD_f0 +0.0293`) | `0.503` (`-0.006`) | — | **`NP250` CV did not transfer** to hidden NPs |
| **`v152`** | `59315931` | Scale-locked Main `3way+D2` (`neural_ok` per-row fix) | `+0.0135` | `0.502` (`-0.007`) | `0.356` | Additive `D2` logits on Main lost `-0.007` LB |
| **`v153`** | `59316032` | Post-VT Monotonic `TrainRet (mp >= 4, excl_e180)` | `+0.0041` net | **`0.509`** (`0.000`) | **`0.358`** | **Clean Anchor Parity (`#5` Private)** |
| **`v154`** | `59316475` | Calibrated `RR8 (V8='BOTH', lock1=True, alpha=0.50)` | `+0.0026` | **`0.508`** (`-0.001`) | **`0.358`** | **Clean Anchor Parity (`#5` Private)** |
| **`v155`** | `59316750` | Combined `v151+v152+v153+v154` Synergy V2 | positive | `0.497` (`-0.012`) | `0.355` | Loss equaled sum of parts (`-0.006-0.007-0.001`) |

### Strategic Payoff From `v151`–`v155`
Proving that `v155`'s `-0.012` LB loss matched the additive sum of its isolated arms forced two game-changing pivots:
1. Replacing `NP250` with the leak-audited **612-identity NP gate (`DC/D1/D2`)**.
2. Dropping `v140` tuning completely and shifting to `V66AG` (`v156 = 0.524`) $\rightarrow$ `Iter17` (`v162/v163 = 0.532`) $\rightarrow$ `Ens52MetaRanker` (`v164 = 0.391` Private).

---

## 4. Exact Reproduction & Verification Commands

```powershell
python scripts/build_v151_to_v155_suite.py
python -m pytest -q -p no:cacheprovider tests/test_v151_to_v155_kernels.py tests/test_v31_residual_rule.py
```

---

## 5. Deep Dive: Technical Guards & Features Preserved From `v30`–`v154`

Even after migrating up to `V66AG` / `Iter17` / `v164`, several foundational engineering discoveries from `v1`–`v154` stayed active or directly shaped our final architecture:
1. **`31-Feature` Bagged GBDT Ranker (`v30` Baseline, `0.314` LB):** Trained `12` bagged rankers (`depth=6, iter=500, lr=0.03, leaves=80, l2=1.0, seeds=0..3`) over `rank_train.npz`. Crucially uncovered the `AnalogIndex` silent-zero trap (`8` analog features zeroed if `analog_fp=None` or `analog_sim=None`).
2. **Sovereign Match Shield (`LIB_TAU = 0.825`, `v44/v55 = 0.478`):** Demonstrated mathematically that Rank-1 swaps on strong direct hits incur catastrophic `-0.50` to `-0.67` MRR penalties — directly inspiring the `LIB_TAU >= 0.80` + `C2a` shields enforced in `v162`, `v163`, and `v164`.
3. **Peak-Count Gated ExtLib (`K >= 10`, `v93 = 0.483`):** Proved that lowering cosine cutoffs to `0.78` works **only** when accompanied by rich spectral corroboration (`>= 10` matched fragment peaks), eliminating 3–4 peak random overlaps.
4. **Monotonic Post-Processing Discipline (`v153 TrainRet`):** Showed that safe retrieval rescues (`>=0.97 -> R1`, `>=0.90 -> R2`, `>=0.85 -> R4`) must respect existing order monotonically without ever demoting higher-ranked entries or leaking `Enveda-180` spectra.
5. **Zero Unscaled Additive Residuals (`v31` Rule):** Permanently locked `W_FPNET_RESIDUAL = 0.0` and `W_MS2DEEP_RESIDUAL = 0.0` via regression tests (`tests/test_v31_residual_rule.py`) until variance standardization (`z-score`) and listwise meta-learning (`v164`) replaced manual additive weights.

---

## 6. How to Explain `v153` / `v154` in Context

> **Concise Explanation Script:** *"`v153` and `v154` (`0.509` Public / `0.358` Private) represent the clean, scale-locked anchor of our first-principles stack — combining `-1.4 ppm` 7-adduct retrieval, the `47.7M` 1-step Virtual NP tier (`VT`), `E180X 1.1` synthetic demotion, `K >= 10` library rescue, and bug-fixed `TrainRet`/`RR8`. Testing `v151–v155` one variable at a time proved that `NP250` CV didn't transfer and the custom `0.509` stack was saturated — directly motivating our `v156 -> v162 -> v164` (`0.391` Private) breakthrough."*

