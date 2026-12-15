# Model #3 — `v162` Iter17 Control: 12-Arch Ensemble (`0.370` Private / `0.532` Public LB)

- **Rank:** **#3 Best Private Leaderboard Model (`0.370` Private) · Tied #1 Public Leaderboard (`0.532` Public)**
- **Kaggle Kernel:** `abhishek6545/casmi26-v162-iter17-control` (`version 1`, GPU, `is_private=True`, `internet=False`)
- **Pinned Parent Notebook:** `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction` (`24` dataset mounts + `popwenman/casmi26-scorer-train-v80`)
- **Kaggle Submission:** `ref 59848555` (`scriptVersionId=382566714`, submitted `2026-12-14 05:47:59 UTC`)
- **Builder & Validation Files:** [`scripts/build_iter17_kernel.py`](../../scripts/build_iter17_kernel.py), [`scripts/score_iter17_np.py`](../../scripts/score_iter17_np.py), [`scripts/evaluate_iter17_np.py`](../../scripts/evaluate_iter17_np.py), [`tests/test_iter17_control.py`](../../tests/test_iter17_control.py)
- **Receipts:** [`docs/validation/casmi_iter17_combined_20261214.json`](../validation/casmi_iter17_combined_20261214.json), [`docs/validation/v162_official_20261214.json`](../validation/v162_official_20261214.json), [`docs/reports/CASMI_20261214.md`](../reports/CASMI_20261214.md)

---

## 1. Executive Summary & Architectural Importance

`v162` broke our December 6 plateau (**`0.524` -> `0.532` Public, `+0.008`**; **`0.364` -> `0.370` Private, `+0.006`**) and served as our cryptographically pinned **Iter17 Control** (`CODE_SHA = bbe7f570dbf5c138b33e2afedfb49188bb70c9cb2b53bd594b620e52e34810d8`, `INPUT_SHA = 894dd6c3be102263ec885224ef413b015af1f0fc63992b5fde490403ec60c210`) for every late-campaign upgrade (`v163`, `v164`, `v165`, `v168`, `v169`).

Its defining contribution is **unifying 12 diverse neural & forward-fragmentation scorers strictly over ranks 2–25 (`KEEP1 = True`)**, verifying via controlled local replay that multi-architecture ranks 2–25 fusion improves MRR across every tier **with `0` Rank-1 damage** (`docs/reports/CASMI_20261214.md`).

---

## 2. Pipeline Stages Inside `v162` (`41 + 1` Code Cells)

```mermaid
flowchart LR
    A["Cells 0–37\n7-Adduct -1.4ppm + Retrieval + AN2 + ICE/GL + STRAT"] --> B["Cell 38\nGuarded C2a Challenger"]
    B --> C["Cell 39: 12-Model Ranks 2–25 Fusion (KEEP1=True)\n8 Neural Scorers + 4 jnliang e160 (alpha_jn=0.45, w_log=0.31, rrf=0.25)"]
    C --> D["Cell 41: _v162_receipt()\nPrediction-Neutral SHA256 + Audit Verification"]
```

### Stage A — Preserved Frontier Retrieval & Forward Backbone (Cells 0–37)
- Runs the full verified `V66AG` + `NB12` + `e160` + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` weak-group revert backbone.
- Embeds compressed source payloads (`_v66ag_body` lzma/b85 and `_E160_CELL35_Z` zlib/b85) and checks SHA256 integrity of every helper file at build time via `check_cells()`.

### Stage B — Guarded `C2a` Rank-1 Challenger (Code Cell 38)
- Runs conservative same-formula challenger verification (`arm='a'`, library cosine guard `0.825`, swap cap `15`).
- In `v162` verbatim control, `_c2_swap` uses the original upstream move-to-front ordering (later fixed in `v163`/`v164`).

### Stage C — The 12-Model Ranks 2–25 Fusion (`neon17_12arch_fdb`, Code Cell 39)
1. **Eligibility Shielding (`LIB_TAU = 0.80`):** Molecules carrying direct spectral cosine `>= 0.80` (and singleton/2-candidate lists) are skipped cleanly so confident hits stay untouched.
2. **Eight Published Neural Architectures (`models_used` weights summing to `1.00`):**
   - `em_fpformer`: `0.19`
   - `specconv`: `0.15`
   - `cross_attn` (`cross_attn_v3.pt`): `0.10`
   - `isoset_crossattn` (`isoset_crossattn_v2.pt`): `0.07`
   - `molgraph_2d` (`molgraph_2d_v2.pt`): `0.07`
   - `atompeak_bridge` (`atompeak_bridge_v1.pt`): `0.11`
   - `fragdiff_emformer` (`fragdiff_v2.pt`): `0.21`
   - `fragdiff_bridge` (`fragdiff_bridge_v1.pt`): `0.10`
3. **Four Pinned `jnliang e160` Channels:** `v10_fwdfrag`, `v9_fwdfrag`, `cp_xphys`, `v11_isomercross`.
4. **Fusion Mathematics (`KEEP1 = True`):**
   - Mixes normalized 8-arch score with normalized `e160` ensemble at **`alpha_jn = 0.45`**.
   - Adds **Reciprocal Rank Fusion** across all available model columns (`rrf_alpha = 0.25`, `k_rrf = 4.0`).
   - Adds **Log-Rank anchoring** (`w_log = 0.31`) and forces index `0` back to position `0` (`KEEP1 = True`), guaranteeing **zero Rank-1 regressions**.

### Stage D — Prediction-Neutral Integrity Verification (`_v162_receipt`, Code Cell 41)
- Appended by `scripts/build_iter17_kernel.py` without changing a single prediction (`sha256 == _v66ag_artifact['sha256']`).
- Validates column headers `['molecule_id', 'smiles']`, exact ID bijection vs `sample_submission.csv` (`400` rows), non-empty `1..25` candidate strings, and serializes `v162_integrity.json` with `_C2_E160_STATE['_audit']` counts (`errors`, `n_v10_scored`, `n_ice_scored`, `n_gl_scored`).

---

## 3. Isolated Verification & Kaggle Performance

### A. 12-Model Stage Isolated Replay (`1,097` distinct lists / `1,380` tier records, RTX 3050 CUDA `124.74s`, `691 MiB` VRAM)
| Cohort (`n`) | Baseline -> `v162` Stage MRR@25 | Paired Delta `[95% CI]` | R@1 / R@5 / R@25 -> After | Changed | Improved / Worsened | Rank-1 Dmg |
|---|---:|---|---|---|---|---:|
| **DC, all (`612`)** | `.372394 -> .375782` | **`+.003388`** `[.00164, .00537]` | `.3105/.4510/.4902 -> .3105/.4592/.4902` | `494` | `28 / 4` | **`0`** |
| **DC, stable (`580`)** | `.347271 -> .350366` | **`+.003095`** `[.00133, .00515]` | `.2862/.4241/.4638 -> .2862/.4328/.4638` | `468` | `25 / 4` | **`0`** |
| **D1, all (`612`)** | `.858770 -> .862190` | **`+.003420`** `[.00125, .00580]` | `.8007/.9346/.9820 -> .8007/.9330/.9820` | `277` | `31 / 12` | **`0`** |
| **D1, stable (`580`)** | `.856007 -> .859759` | **`+.003752`** `[.00157, .00616]` | `.7983/.9310/.9810 -> .7983/.9310/.9810` | `262` | `31 / 11` | **`0`** |
| **D2, all (`612`)** | `.773712 -> .780195` | **`+.006483`** `[.00410, .00920]` | `.6634/.9085/.9869 -> .6634/.9216/.9869` | `492` | `53 / 8` | **`0`** |
| **D2, stable (`580`)** | `.769581 -> .775957` | **`+.006376`** `[.00385, .00923]` | `.6586/.9052/.9862 -> .6586/.9190/.9862` | `466` | `50 / 8` | **`0`** |

### B. Kaggle Official Results (`ref 59848555`)
- **Commit Run (`2,808.49s`):** Verified `400` rows (`388` singleton + `12` × 25), all 8 neural models & 4 `e160` channels executed cleanly.
- **Leaderboard Result:** **`0.532` Public LB** (`+0.008` over `v156`) / **`0.370` Private LB** (`+0.006` over `v156`).

---

## 4. Reproduction & Known Limitations

```powershell
# 1. Score and evaluate the 12-model ranks 2-25 stage locally
python scripts/score_iter17_np.py
python scripts/evaluate_iter17_np.py

# 2. Rebuild exact control bundle & run parity tests
python scripts/build_iter17_kernel.py
python -m pytest -q -p no:cacheprovider tests/test_iter17_control.py
```

- **Strict Rank-1 Ceiling:** `KEEP1 = True` forbids Cell 39 from promoting a true rank 2–5 isomer into slot 1, capping Private LB at `0.370` until `v164` unlocked rank 1 (`0.391`).
- **Live Mounts:** Underlying Kaggle dataset references resolve at execution time; public `0.532` reflects the complete reproduced pipeline (`41` cells), not just the final tail stage isolated above.

---

## 5. Mounted Asset Manifest & Cryptographic Verification Design

`scripts/build_iter17_kernel.py` was built specifically as an auditable control so downstream changes (`v163`, `v164`, `v165`, `v168`, `v169`) could be attributed cleanly:
1. **Cell-by-Cell Digest Pinning:** Computes SHA256 over every one of the `41` upstream code cells (`CODE_SHA = bbe7f570dbf5c138b33e2afedfb49188bb70c9cb2b53bd594b620e52e34810d8`) and verifies `INPUT_SHA = 894dd6c3be102263ec885224ef413b015af1f0fc63992b5fde490403ec60c210`.
2. **Embedded Source Integrity (`check_cells`):** Decompresses and AST-validates the embedded `_v66ag_body` (lzma/b85), `_E160_CELL35_Z` (zlib/b85), and `assets` dictionary (`analog_core.py`, `analog_fpnet.py`, `analog_gen.py`, `frag_rescore.py`, etc.) at build time without executing untrusted code locally.
3. **24 Dataset Sources + 1 Kernel Source:** Attaches harmonized MassBank/GNPS libraries, `casmi-spectrum-model-v1`, `casmi26-extlib-gnps-full`, `casmi26-fold-safe-fpnet`, `casmi26-fr3to25-clean`, `casmi26-natural-product-knowledge-table`, `casmi26-neon-3neural-scorers`, `casmi26-pubchem-popularity-prior`, `casmi26-attributed-v4g-reproduction-assets`, all `jnliang` (`v7/v9/v10/v11`), `bgunshui/casmi26-scorer-v2-model`, `ishankarnick` (`x1full`, `vt0`, `vtlp`, `vtpid`), `casmi26-iceberg`, `casmi26-glacier`, `metric/rdkit-2026-3-3-wheel`, and `popwenman/casmi26-scorer-train-v80`.

---

## 6. How to Explain `v162` in a Technical Review

> **Summary Script:** *"`v162` is our cryptographically pinned Iter17 `0.532` control (`0.370` Private). Its core contribution over `v156` (`0.524`) is fusing `12` diverse neural and forward-fragmentation models (`8` spectral/graph/bridge PyTorch encoders + `4` `jnliang e160` scorers via RRF and log-rank averaging) exclusively across ranks `2–25` with strict `KEEP1=True`. That yielded `0` Rank-1 damage locally across all `612`-NP slices and lifted Kaggle `+0.008` Public / `+0.006` Private."*

