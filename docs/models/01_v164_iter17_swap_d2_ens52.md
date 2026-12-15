# Model #1 — `v164` Iter17 Swap D2 + `Ens52MetaRanker` (`0.391` Private LB)

- **Rank:** **#1 Best Private Leaderboard Model** (`0.391` Private / `0.521` Public)
- **Kaggle Kernel:** `abhishek6545/casmi26-v164-iter17-swap-d2-ens52` (`version 2`, GPU, `is_private=True`, `internet=False`)
- **Bundle Dataset:** `abhishek6545/casmi26-meta-ranker-v164` (`1.927 MB`, zero `.pkl` files)
- **Kaggle Submission:** `ref 59887635` (`scriptVersionId=382771623`, submitted `2026-12-14 21:13:37 UTC`)
- **Builder & Inference Files:** [`scripts/build_v164_kernel.py`](../../scripts/build_v164_kernel.py), [`scripts/swarm_meta_ranker_cv.py`](../../scripts/swarm_meta_ranker_cv.py), [`scripts/swarm_meta_ranker_export_bundle.py`](../../scripts/swarm_meta_ranker_export_bundle.py), [`tests/test_v164_iter17_ens52.py`](../../tests/test_v164_iter17_ens52.py)
- **Validation Receipts:** [`docs/validation/v164_submission_20261214.json`](../validation/v164_submission_20261214.json), [`docs/validation/swarm_meta_ranker_bundle_20261214.json`](../validation/swarm_meta_ranker_bundle_20261214.json), [`docs/validation/swarm_meta_ranker_transfer_20261214.json`](../validation/swarm_meta_ranker_transfer_20261214.json)

---

## 1. Executive Summary & Why This Model Won Private LB

`v164` produced our single largest unseen-domain jump of the entire competition: **`0.391` Private MRR@25**, outperforming the **`v162` Iter17 Control (`0.370`) by `+0.021`** and the earlier **`v156–v159` Frontier line (`0.364`) by `+0.027`**.

Equally important is the **Public vs. Private inversion proof**:
- On the small `125`-molecule Public visible split, `v164` scored **`0.521`** (`-0.011` below `v162`/`v163`'s `0.532`).
- On the full hidden Private test split, `v164` surged **`+0.021`** ahead (`0.391` vs `0.370`/`0.371`).

### Why `Ens52MetaRanker` Generalized Better Than Every Heuristic Stack
1. **No `d_max` Memorization:** Earlier meta-rankers used `d_max` (top direct library match cosine) and raw base-ranker logits (`p_max`, `direct_max`), causing trees to memorize in-domain reference density and collapse on unfamiliar natural products. `Ens52MetaRanker` removes all `d_max`, query-ID, and library-source columns, relying strictly on **52 domain-invariant candidate consensus and structural features**.
2. **Decision-Theoretic Rank-1 Margin (`0.35`):** `v162` and `v163` locked rank 1 unconditionally (`KEEP1=True`), leaving them powerless when a library-weak candidate at rank 2–5 (`d_max < 0.80`) clearly beat rank 1 across neural, fragmentation, and SSL signals. `v164` unlocks rank 1 **only** behind a triple gate (`d_max < 0.80`, not `C2a`-locked, score gap `>= 0.35`).
3. **In-Place `C2a` Bugfix:** Eliminates rank-2 displacement inside upstream Cell 40 (`patch_cell40_direct_swap`).

---

## 2. Complete End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A["Cells 0–37: Pinned Upstream\n(7-Adduct -1.4ppm + 788K/VT + AN2 + ICE/GL + STRAT)"] --> B["Cell 38: Patched C2a\nTrue In-Place Swap (arm='a')"]
    B --> C{"Gate: d_max < 0.80\nAND not C2a-locked\nAND >= 3 cands?"}
    C -- "No (Shielded / Small)" --> D["Keep Upstream Rank 1..25 Unchanged"]
    C -- "Yes (Active List)" --> E["Compute 13 Neural Channels\n8 cosmorin + 4 e160 + DreamsFP D2"]
    E --> F["Build 52 Domain-Invariant Features\n(Zero d_max, Ranks, Gaps, RDKit Tanimoto-to-R1)"]
    F --> G["Ens52MetaRanker (5-Fold GroupKFold)\nLGBMRanker + LGBMCls + LogReg + MLP"]
    G --> H["Apply Rank-1 Swap iff\nscore[i] - score[0] >= 0.35"]
    H & D --> I["Final Top-25 SMILES\n(RDKit 2026.03.3 InChIKey-14)"]
```

---

## 3. Detailed Step-by-Step Build & Training Recipe

### Step 1 — Pinned Upstream Integrity Check (`CODE_SHA = bbe7f570...`)
- [`scripts/build_v164_kernel.py`](../../scripts/build_v164_kernel.py) loads `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction`, verifies all `41` original code cell SHA256 hashes, AST-parses packed `_v66ag_body` / `_E160_CELL35_Z` payloads, and validates embedded analog modules before patching only Cells `38` (`C2a`) and `39` (`neon17`).

### Step 2 — True In-Place `C2a` Swap (`Code Cell 38`)
- Upstream `C2a` wrote `[chal, lead] + [t for t in L[1:] if t != chal]`, pushing rank 2 down.
- `v164` replaces this single line with exact index exchange `_sw[0], _sw[_ci] = chal, lead` so ranks `2..25` remain strictly anchored to upstream quality.

### Step 3 — 13-Signal Multimodal Feature Extraction (`Code Cell 39`)
For active lists (`d_max < 0.80`, not `C2a`-shielded, `>= 3` candidates):
- **8 Published Neural Scorers:** `em_fpformer (0.19)`, `specconv (0.15)`, `cross_attn (0.10)`, `isoset_crossattn (0.07)`, `molgraph_2d (0.07)`, `atompeak_bridge (0.11)`, `fragdiff_emformer (0.21)`, `fragdiff_bridge (0.10)`.
- **4 `jnliang e160` Channels:** `v10_fwdfrag`, `v9_fwdfrag`, `cp_xphys`, `v11_isomercross` (`FOUR_WEIGHTS = [0.48, 0.22, 0.16, 0.14]`).
- **13th SSL Channel (`DreamsFP D2`):** Loads `dreamsfp_d2.pt` and blends continuous Tanimoto and cosine similarity (`0.5 * z(tan) + 0.5 * z(cos)`) over single and polarity-merged query spectra.

### Step 4 — The `52` Domain-Invariant Meta-Features (`swarm_meta_ranker_cv.py`)
Each candidate $i \in [0, K-1]$ receives a leak-free 52-dimensional descriptor built purely from within-list signals:
1. **Positional Priors:** Upstream rank index `ix`, reciprocal rank, and log-rank position.
2. **Per-Model Z-Scores (`8 + 4 + 3`):** Per-list standardized scores for all `8` cosmorin models, `4` `e160` models, and `DreamsFP D2` (`d2_tan`, `d2_cos`, `d2_fused`).
3. **Group Consensus & Agreement Statistics:** Weighted linear averages (`w_cos8`, `w_jn4`), cross-model standard deviation (`disagreement`), pairwise agreement fraction, min/max across neural families, and top-2 vs candidate gaps.
4. **Structural Anchoring to Rank-1 (`RDKit`):** Tanimoto similarity between candidate $i$'s Morgan fingerprint and Rank-0's fingerprint, plus exact molecular formula match indicator against Rank-0 (allowing `Ens52` to spot outlier rank-1 errors).
5. **Excluded Features (`Strict Zero Leakage`):** `d_max`, raw base-ranker posteriors (`p_max`), library identity flags, query dataset source labels, and `molecule_id` hashes are strictly absent.

### Step 5 — 5-Fold GroupKFold Stacking & Zero-Pickle Serialization
- **Cross-Validation (`swarm_meta_ranker_cv.py`):** Grouped strictly by **`truth_key` (InChIKey-14)** across `DC`, `D1`, and `D2` (`612` NP identities) so no isomer family overlaps train/val folds.
- **4 Heterogeneous Model Families (`fix1_ens52`):**
  1. `LGBMRanker` (LambdaRank listwise ranking objective over top-25 slates)
  2. `LGBMClassifier` (binary truth classification probability)
  3. `LogisticRegression` (`StandardScaler + SimpleImputer + L2`)
  4. `MLPClassifier` (2-layer neural probability estimator)
- **Zero-Pickle Production Bundle (`abhishek6545/casmi26-meta-ranker-v164`):**
  - `ens52_models.json.zlib` (`1,756,406 B` — pure JSON/zlib LightGBM boosters, immune to Python/sklearn pickle version drift)
  - `ens52_linear_mlp.npz` (`253,692 B` — pure NumPy arrays for `LogReg` + `MLP` weights and scalers)
  - `meta_ranker_infer.py` (`10,738 B` — standalone deterministic inference module running `400` molecules in **`5.221s` on CPU**)

### Step 6 — Guarded Rank-1 Promotion & Fallback Safety
- Applies `meta_r1_margin = 0.35`: Rank 1 swaps to the highest-scoring candidate only if `meta[best] - meta[0] >= 0.35`.
- On any unexpected runtime exception or missing dataset mount, Cell 39 catches cleanly and preserves `v163`-compatible fallback scores so submission integrity cannot crash.

---

## 4. Quantitative Verification & Kaggle Results

### A. Offline NP Gate (`docs/validation/swarm_meta_ranker_bundle_20261214.json`)
Evaluated over `1,380` candidate slates (bundle vs training OOF max prediction diff `3.94e-7`; max feature diff `3.70e-6`):

| Evaluation Tier (`n=612`) | Baseline MRR@25 | `v164` MRR@25 | Gain vs Control | Gain vs `v163` `[95% CI]` | Rank-1 Rescues (`2/3/4/5/6–25`) | R1 Losses |
|---|---:|---:|---:|---|---|---:|
| **DC (`all`)** | `0.37239` | **`0.41291`** | **`+0.04052`** | `+0.02987` `[+.0192, +.0410]` | `39` (`21/8/1/3/6`) | `3` |
| **D1 (`all`)** | `0.85877` | **`0.89600`** | **`+0.04383`** | `+0.03762` `[+.0250, +.0501]` | `42` total | `4` |
| **D2 (`all`)** | `0.77371` | **`0.84026`** | **`+0.06655`** | `+0.05023` `[+.0355, +.0647]` | `66` total | `8` |
| **Canopus-Absent (`n=212`)** | — | — | **`+0.02863 DC`** / **`+0.06509 D2`** | Strong unseen transfer | — | — |

### B. Remote Commit Self-Test & Official Kaggle Score (`v164_submission_20261214.json`)
- **Commit Execution (`GPU`, `v2`):** `400` rows (`388` singleton, `12` × 25 candidates, `0` nulls, `submission.csv sha256 = 02d821754b4abfb69f2820c898d1e36b9f87fea8c13a4c6310beb74295ad050e`).
- **Commit Log Flags:** `all_eight_self_ok = true`, `d2_ok = true`, `meta_ranker_ok = true`, `r1_moved = 2`, `c2a_fired_shielded = 0`, `device = cuda`.
- **Kaggle Scored Submission (`ref 59887635`):** **Private LB = `0.391`** (`+0.021` over `v162`), Public LB = `0.521`.

---

## 5. How to Explain `v164` & Reproduce Locally

> **Concise Explanation Script:** *"To break past public-leaderboard overfitting (`0.532` Public / `0.370` Private), `v164` replaced manual linear score weights with `Ens52MetaRanker` — a 5-fold GroupKFold ensemble (`LGBMRanker + LGBMClassifier + LogReg + MLP`) trained over 52 purely relative neural, structural, and `DreamsFP D2` consensus features with zero memorized library (`d_max`) leakage and a `0.35` rank-1 safety margin. That dropped noisy public tuning (`0.521` Public) while delivering our biggest true unseen test gain: **`0.391` Private LB (`+0.021`)**."*

```powershell
# Rebuild bundle & notebook
python scripts/swarm_meta_ranker_cv.py
python scripts/swarm_meta_ranker_export_bundle.py
python scripts/build_v164_kernel.py

# Run v164 verification suite
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_cpu_ports_v164_v165_v168.py
```

### Known Limitations
- Permitting rank-1 unlocks (`d_max < 0.80`, `margin >= 0.35`) introduces small rank-1 trade-offs (`3/4/8` losses vs `39/42/66` rescues across DC/D1/D2).
- `v164` remains an in-pool reranker (`top-25` re-ordering) and cannot predict novel natural products absent from retrieved pools (`788K + VT + AN2`).
