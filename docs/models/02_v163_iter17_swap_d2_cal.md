# Model #2 — `v163` Iter17 Swap D2 Calibrated (`0.371` Private / `0.532` Public LB)

- **Rank:** **#2 Best Private Leaderboard Model (`0.371` Private) · Tied #1 Public Leaderboard (`0.532` Public)**
- **Kaggle Kernel:** `abhishek6545/casmi26-v163-iter17-swap-d2-cal` (`version 1`, GPU, `is_private=True`, `internet=False`)
- **Additional Dataset:** `ahmedberatozer/casmi26-dreamsfp-d2` (`dreamsfp_d2.pt`, `dreams_model.py`)
- **Kaggle Submission:** `ref 59886566` (`scriptVersionId=382634583`, submitted `2026-12-14 20:34:25 UTC`)
- **Builder & Validation Files:** [`scripts/build_v163_kernel.py`](../../scripts/build_v163_kernel.py), [`scripts/validate_v163_gate.py`](../../scripts/validate_v163_gate.py), [`tests/test_v163_iter17_d2_swap.py`](../../tests/test_v163_iter17_d2_swap.py)
- **Receipts:** [`docs/validation/v163_d2_swap_gate_20261214.json`](../validation/v163_d2_swap_gate_20261214.json), [`docs/validation/v163_submission_20261214.json`](../validation/v163_submission_20261214.json)

---

## 1. Executive Summary & Strategic Design Choice

`v163` represents our **zero-risk, Rank-1-preserving (`KEEP1 = True`) refinement** of the `v162` (`0.532` Public / `0.370` Private) Iter17 control. Rather than risking Rank-1 swaps on unfamiliar test spectra, `v163` targets two cleanly isolated improvements that pass every slice of the corrected `612`-NP benchmark **with strictly zero Rank-1 losses**:
1. **True In-Place `C2a` Swap Bugfix (`patch_cell40_direct_swap`)**: Eliminated an upstream list-displacement defect inside Cell 40 (`_c2_swap`), keeping ranks `2..25` intact whenever `C2a` promotes a challenger.
2. **13th Orthogonal Self-Supervised Channel (`DreamsFP D2`) + Recalibrated Ranks 2–25 Fusion**: Added `dreamsfp_d2.pt` (`tan + cos` fingerprint similarity at `w_d2 = 0.15`), shifted ensemble emphasis toward `e160` (`alpha_jn: 0.45 -> 0.65`) and prior rank anchoring (`w_log: 0.31 -> 0.45`).

Result on Kaggle: matched our **all-time highest Public LB (`0.532`)** and nudged **Private LB slightly above `v162` (`0.370 -> 0.371`)**.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["Cells 0–37: Pinned Upstream Pipeline\n(7-Adduct -1.4ppm + Retrieval + AN2 + ICE/GL + STRAT)"] --> B["Cell 38: Fixed In-Place _c2_swap\nSwaps idx(0) <-> idx(chal) ONLY"]
    B --> C{"Active Ranks 2..25 Gate\n(d_max < 0.80, len >= 3, KEEP1=True)"}
    C --> D["8 cosmorin Scorers + 4 jnliang e160\n(alpha_jn = 0.65, w_log = 0.45)"]
    C --> E["13th SSL Channel: DreamsFP D2\n0.5*z(Tanimoto) + 0.5*z(Cosine), w_d2 = 0.15"]
    D & E --> F["Linear + RRF (k=4.0, rrf_alpha=0.25) + Log-Rank\nLock Rank 1 & Output Top-25 SMILES"]
```

---

## 3. Step-by-Step Build & Algorithmic Details

### Step 1 — Upstream Integrity Lock (`check_cells`)
- Imports `CODE_SHA`, `DEFAULT_SOURCE`, `SOURCES`, and `check_cells` directly from [`scripts/build_iter17_kernel.py`](../../scripts/build_iter17_kernel.py).
- Confirms all `41` code cells match the exact pinned `cosmorin` SHA256 digest before touching Cells `38` (`C2a`) and `39` (`neon17`).

### Step 2 — Fixing `_c2_swap` Displacement (`patch_cell40_direct_swap`)
- **The Upstream Bug:** In `cosmorin` / `v162`, when `C2a` accepted challenger `chal` over initial leader `lead`:
  ```python
  return ';'.join([chal, lead] + [t for t in L[1:] if t != chal])
  ```
  Wait: placing `[chal, lead]` at positions `0, 1` pushes the old rank-1 (`L[1]`, i.e., old rank-2!) down to position `2`, shifting every candidate between `1` and `idx(chal)-1` down by one slot and wasting MRR weight on whatever originally stood at `idx(chal)`!
- **The `v163` Fix:** Exact 2-element in-place exchange:
  ```python
  _ci = L.index(chal); _sw = list(L); _sw[0], _sw[_ci] = chal, lead; return ';'.join(_sw)
  ```
  Now `lead` goes strictly to `_ci`, `chal` goes strictly to `0`, and every other rank slot stays fixed.

### Step 3 — Adding `DreamsFP D2` (`D2_HELPER_BLOCK`, Code Cell 39)
- Discovers `dreamsfp_d2.pt` and `dreams_model.py` recursively under `/kaggle/input`.
- Collates single (`s_items`) and polarity-merged (`m_items`) query spectra via `fpnet6_mod.collate(..., device)` in batch size `64` (`bfloat16`/`float16` CUDA autocast, `float32` on CPU).
- Averages valid single/merged latent 64-D / multi-bit fingerprint predictions `_z64` per molecule, and scores all valid candidate Morgan bit arrays `_F`:
  1. `_p = 1.0 / (1.0 + exp(-clip(_z64, -20.0, 20.0)))`
  2. **Continuous Tanimoto:** `_tan = (_F @ _p) / max(1e-9, _fsum + sum(_p^2) - _F @ _p)`
  3. **Cosine Alignment:** `_cos = (_F @ _z64) / sqrt(max(1.0, _fsum))`
  4. **Blended Z-Score:** `d2_scores[mid] = _zscore(0.5 * _zscore(_tan) + 0.5 * _zscore(_cos))`.
- Releases GPU memory immediately (`del _d2_net, _ck_d2; n5._clear_cache(device)`).

### Step 4 — Recalibrated Ranks 2–25 Fusion (`patch_cell41_d2_cal`)
- Hyperparameters tuned solely on the corrected `612`-NP benchmark (never tuned on Kaggle public feedback):
  - `NEON17_ALPHA_JN = 0.65` (up from `0.45` to give forward-fragmentation/isomer-cross `e160` channels greater weight)
  - `NEON17_W_LOG = 0.45` (up from `0.31` to regularize against tail noise)
  - `NEON17_W_D2 = 0.15` (incorporates `(1 - 0.15) * z_lin + 0.15 * d2_col` AND appends `d2_col` as the 13th column in `_rrf_of_cols(mat, valid, k_rrf=4.0)`)
  - `rrf_alpha = 0.25`, `lib_shield_tau = 0.80`, **`KEEP1 = True`**
- Hardens self-test assertions (`assert _st_aud.get("d2_ok") is True` and `assert _st_aud.get("r1_moved") == 0`).

---

## 4. Quantitative Verification & Commit Audit

### A. Corrected 12-Slice NP Gate (`docs/validation/v163_d2_swap_gate_20261214.json`)
- **Result Flags:** `local_gate_pass = true`, **`beats_v162_across_all_12_slices = true`**, **`0` Rank-1 damage across all tiers (`KEEP1 = True`)**.
- **Weak/Absent Slice Gains (`canopus_absent_212` & `canopus_absent_stable_199`, DC):**
  - `canopus_absent_212` (`n=212`): **`+0.006893 DC`** (`95% CI [+0.00116, +0.01687]`), `0` Rank-1 losses.
  - `canopus_absent_stable_199` (`n=199`): **`+0.007343 DC`** (`95% CI [+0.00112, +0.01818]`), `0` Rank-1 losses.

### B. Remote Commit & Official Kaggle Outcome (`v163_submission_20261214.json`)
- **Verified Smoke Commit (`v1`):** `400` rows (`388` singleton, `12` × 25 candidates), `d2_ok=True`, `all_eight_self_ok=True`, `r1_moved=0`.
- **Official Kaggle Result (`ref 59886566`):** **Public LB = `0.532`** (tied `#1` Public) | **Private LB = `0.371`** (`+0.001` over `v162`).

---

## 5. How to Explain `v163` & Reproduce Locally

> **Concise Explanation Script:** *"`v163` was our conservative, zero-Rank-1-damage upgrade over `v162` (`0.532` Public). We fixed `C2a`'s list displacement bug into a true in-place Rank-1 swap, added self-supervised `DreamsFP D2` (`tan+cos`, `w=0.15`) as a 13th orthogonal ranking channel inside ranks 2–25, and raised `e160` (`0.65`) and log-rank anchoring (`0.45`) while keeping `KEEP1=True`. It passed all 12 NP slices, held `0.532` Public, and edged Private up to `0.371` — before `v164`'s Rank-1 unlocking meta-ranker broke through to `0.391`."*

```powershell
python scripts/validate_v163_gate.py
python scripts/build_v163_kernel.py
python -m pytest -q -p no:cacheprovider tests/test_v163_iter17_d2_swap.py
```

### Known Limitations
- Because `KEEP1 = True` protects rank 1 outside `C2a`, `v163` leaves all rank-1 errors intact on weak molecules (`0.371` Private vs `0.391` on `v164`).
- `DreamsFP D2` (`dreamsfp_d2.pt`) is trained primarily on positive/GeMS spectra without collision-energy conditioning in Cell 41.

---

## 6. Code-Level Details, Hardware Profile & Fail-Safe Guards

1. **Exact Dataset Mounts (`25` Total Datasets + `1` Kernel Source + Competition Data):**
   - Inherits all `24` datasets from `v162` (`cosmorin`) and appends `ahmedberatozer/casmi26-dreamsfp-d2` (`D2_DATASET`) via `build()`.
   - Notebook size check guards against Kaggle's push ceiling (`len(raw) < 1_045_000`).
2. **FP16/BF16 Compute & Memory Lifecycle (`D2_HELPER_BLOCK`):**
   - Automatically selects `torch.bfloat16` on Ampere+ GPUs (`torch.cuda.is_bf16_supported()`), `torch.float16` on older CUDA GPUs, or `torch.float32` on CPU (`build_cpu_ports_v164_v165_v168.py`).
   - Processes `s_items` and `m_items` in chunked batches of `64` inside `@torch.inference_mode()` to keep GPU VRAM flat, then explicitly frees `_d2_net, _ck_d2` and invokes `n5._clear_cache(device)` before subsequent ranker execution.
3. **Resilient Fallback & Self-Test Contract:**
   - If `dreamsfp_d2.pt` is absent or raises a runtime error, Cell 39 catches cleanly (`audit["d2_ok"] = False`), logs `audit["d2_error"]`, and continues seamlessly with the 12-arch `v162` channels.
   - Commit-time self-test (`commit_selftest`) strictly asserts `r1_moved == 0` and `d2_ok is True` on the 4-molecule dry-run benchmark before completing submission packaging.
4. **Comparison With `v162` (#3) and `v164` (#1):**
   - **`v162 -> v163`:** Preserved `0.532` Public LB while adding `+0.001` Private LB (`0.370 -> 0.371`) purely by fixing rank-2 displacement and adding `DreamsFP D2` (`w=0.15`) inside ranks `2–25`.
   - **`v163 -> v164`:** Replacing manual weights (`alpha_jn=0.65, w_log=0.45`) with `Ens52MetaRanker` (`keep1=False`, `margin=0.35`, zero `d_max`) produced the **`+0.020` Private leap (`0.371 -> 0.391`)**.

