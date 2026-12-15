# Top 5 Best Models & Techniques Playbook — CASMI 2026 (`MoleculeID-MS`)

**Competition:** Kaggle `enveda-CASMI26-molecule-id-mass-spectra` (CASMI 2026 — MS/MS Molecular Structure Identification)  
**Target:** Rank-ordered Top-25 `;`-joined SMILES per `molecule_id`, scored by **MRR@25** under **RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` → first 14 InChIKey characters**.  
**Snapshot Date:** `2026-12-15` ([final_kaggle_submissions_20261215.json](validation/final_kaggle_submissions_20261215.json))

This document is the canonical step-by-step reference explaining **what techniques were used**, **exactly how each of the Top 5 best models was built**, **why each improvement worked**, and **which approaches were rejected under validation gates**.

---

## 1. Top 5 Best Models (Separate Ranked Ledger)

Ranked by **Private Leaderboard MRR@25** (evaluated on the hidden private test split; Public LB on the visible 125-molecule split is shown alongside for comparison).

| Rank | Model Version & Name | Private LB | Public LB | Kaggle Ref | Builder Script | Core Differentiator |
|---:|---|---:|---:|---|---|---|
| **#1** | **`v164` Iter17 Swap D2 + Ens52 Meta-Ranker** | **`0.391`** | `0.521` | `59887635` | [`scripts/build_v164_kernel.py`](../scripts/build_v164_kernel.py) | 5-fold GBDT `Ens52MetaRanker` (no `d_max` memorization) + in-place `C2a` swap + `DreamsFP D2` (`+0.021` Private over `v162`) |
| **#2** | **`v163` Iter17 Swap D2 Calibrated** | **`0.371`** | **`0.532`** | `59886566` | [`scripts/build_v163_kernel.py`](../scripts/build_v163_kernel.py) | Tied `#1` Public (`0.532`); true in-place `C2a` swap + 13th SSL `DreamsFP D2` (`w_d2=0.15`) + recalibrated `alpha_jn=0.65, w_log=0.45` |
| **#3** | **`v162` Iter17 Control (12-Arch Ensemble)** | **`0.370`** | **`0.532`** | `59848555` | [`scripts/build_iter17_kernel.py`](../scripts/build_iter17_kernel.py) | Tied `#1` Public (`0.532`); `cosmorin` reproduction + all 8 neural architectures + 4 `jnliang e160` scorers + guarded `C2a` + strict `KEEP1` ranks 2–25 fusion |
| **#4** | **`v156` Frontier Replay (`V66AG + AN2 + ICE/GL + STRAT`)** | **`0.364`** | `0.524` | `59421298` / `59421303` | [`scripts/build_sota_submission_kernel.py`](../scripts/build_sota_submission_kernel.py) | `V66AG` (`0.517`) + formula-consensus overlay + `AN2` + guarded `ICEBERG/GLACIER` forward physics + `STRAT` weak-group revert (`v158`/`v159` also `0.364` Private) |
| **#5** | **`v153` / `v154` 47.7M Virtual NP + `TrainRet` / `RR8`** | **`0.358`** | `0.509` / `0.508` | `59316032` / `59316475` | [`scripts/build_v151_to_v155_suite.py`](../scripts/build_v151_to_v155_suite.py) | Clean `v140` anchor line: 47.7M 1-step derivative Virtual NP tier (`VT`) + `E180X 1.1` + monotonic `TrainRet` (`mp>=4`) / calibrated `RR8` |

### Additional Late-Stage CPU Frontier Submissions (Submitted `2026-12-14`, `PENDING` at Close)
| Model | Kaggle Ref | Builder / Port Script | Local Validated Metric & Role |
|---|---|---|---|
| **`v168` SetT79 Strict Rescue CPU** (`v4`) | `59890162` | [`scripts/build_v165_strict_rescue_kernel.py`](../scripts/build_v165_strict_rescue_kernel.py) + [`scripts/build_cpu_ports_v164_v165_v168.py`](../scripts/build_cpu_ports_v164_v165_v168.py) | Combines `SetT79 + Ens52` ordering with unanimous 3-channel `Spec2Mol + Class3` external candidate rescue (`margin=0.30`); `DC 0.4158 -> 0.4828` (`+0.0670`, `41` rank-1 rescues / `0` damage) |
| **`v169` Choice79 CPU** (`v2`) | `59885817` | [`scripts/build_choice79_cpu.py`](../scripts/build_choice79_cpu.py) | D2-disjoint first-choice stack (`2×LGBM + LogReg + MLP + 5×SetTransformer`) over energy groups, differential FPs, & `DreamsFP`; `DC +0.0560 / D2 +0.1052` on 125 reserved NPs |

---

## 2. Step-by-Step Build Steps for Each of the Top 5 Models

If someone asks *"how exactly was Model X built from raw spectra to predictions?"*, trace these steps:

### Model #1: `v164` Iter17 Swap D2 + Ens52 Meta-Ranker (`0.391` Private / `0.521` Public)
1. **Base Backbone (`cosmorin` + Retrieval Pipeline):** Run the 40-cell retrieval, 7-adduct neutralization (`-1.4 ppm` offset, `8.5 ppm` window / `30 ppm` fallback / `±200 Da` analogs), `V66AG` + formula-consensus overlay + `AN2` + guarded `ICEBERG/GLACIER` forward scoring + `STRAT` weak-group revert.
2. **True In-Place `C2a` Swap (Cell 40 fix):** Replace upstream move-to-front displacement (`[chal, lead] + rest`) with a true index swap between rank-1 (`lead`) and challenger (`chal`), avoiding artificial demotion of rank 2 (`scripts/build_v163_kernel.py::patch_cell40_direct_swap`).
3. **8 Published Neural Scorers + 4 `jnliang e160` Channels:** Score active (non-library-shielded, `LIB_TAU >= 0.80`) candidate lists using `em_fpformer (0.19)`, `specconv (0.15)`, `cross_attn (0.10)`, `isoset_crossattn (0.07)`, `molgraph_2d (0.07)`, `atompeak_bridge (0.11)`, `fragdiff_emformer (0.21)`, and `fragdiff_bridge (0.10)`, alongside pinned `v9`/`v10`/`v11`/`cp` `e160` channels.
4. **13th Orthogonal SSL Channel (`DreamsFP D2`):** Load `dreamsfp_d2.pt` (`ahmedberatozer/casmi26-dreamsfp-d2`), compute both Tanimoto (`tan`) and Cosine (`cos`) against candidate Morgan fingerprints, z-score and blend equally (`0.5 * z(tan) + 0.5 * z(cos)`).
5. **Trained 5-Fold GBDT `Ens52MetaRanker` (Key Private LB Driver):**
   - Built via [`scripts/swarm_meta_ranker_cv.py`](../scripts/swarm_meta_ranker_cv.py), [`scripts/swarm_meta_ranker_export_bundle.py`](../scripts/swarm_meta_ranker_export_bundle.py), and packaged into `abhishek6545/casmi26-meta-ranker-v164` (`1.927 MB`, zero `.pkl` files: `ens52_models.json.zlib`, `ens52_linear_mlp.npz`, `meta_ranker_infer.py`).
   - Trained **without `d_max` memorization** so the ranker generalizes to unseen natural products rather than overfitting training library hits.
   - Replaces linear rank-2..25 heuristic scoring on active lists while respecting a rank-1 safety margin (`meta_r1_margin = 0.35`, `keep1 = False` only when confident, preserving all `C2a` and library shields `>= 0.80`).
   - **Verified Local NP Gate (`612` identities):** `DC +0.04052` (`+0.02987` vs `v163`, `39` rank-1 rescues / `3` damages), `D1 +0.04383`, `D2 +0.06655` ([`swarm_meta_ranker_bundle_20261214.json`](validation/swarm_meta_ranker_bundle_20261214.json)) -> **transferred cleanly to `+0.021` Private LB (`0.370 -> 0.391`)**.

### Model #2: `v163` Iter17 Swap D2 Calibrated (`0.371` Private / `0.532` Public)
1. Take **`v162` Iter17 Control** (`build_iter17_kernel.py`).
2. Patch Cell 40 with **in-place `C2a` swap** (instead of move-to-front).
3. Inject **13th SSL channel `DreamsFP D2` (`w_d2 = 0.15`)** into Cell 41 (`neon17`).
4. Recalibrate fusion scalars to **`alpha_jn = 0.65`**, **`w_log = 0.45`**, **`rrf_alpha = 0.25`**, retaining strict `KEEP1 = True` (Rank-1 preserved).
5. Verified across all 12 NP slices in [`v163_d2_swap_gate_20261214.json`](validation/v163_d2_swap_gate_20261214.json) (`scripts/build_v163_kernel.py`, submission `59886566`).

### Model #3: `v162` Iter17 Control (`0.370` Private / `0.532` Public)
1. Start from pinned `cosmorin/how-to-reach-silver-casmi26-0-532-reproduction` (`CODE_SHA = bbe7f570...`).
2. Add Cell 41 **12-model ranks 2–25 ensemble**: 4 pinned `e160` channels + 8 published neural architectures (`alpha_jn = 0.45`, `w_log = 0.31`, `rrf_alpha = 0.25`, `lib_shield_tau = 0.80`, strict `KEEP1 = True`), plus guarded `C2a` ([`CASMI_20261214.md`](CASMI_20261214.md)).
3. Local verification (`612` NP identities): `DC +0.003388`, `D1 +0.003420`, `D2 +0.006483` with **`0` rank-1 damage**; lifted Public LB `+0.008` (`0.524 -> 0.532`) and Private LB `+0.006` (`0.364 -> 0.370`).

### Model #4: `v156` Frontier Replay Champion (`0.364` Private / `0.524` Public)
1. Built via [`scripts/build_sota_submission_kernel.py`](../scripts/build_sota_submission_kernel.py) (frontier replay lineage `V66AG 0.517 -> v156 0.524`, [`v156_v157_scored_results.json`](validation/v156_v157_scored_results.json)).
2. Stacks:
   - `V66AG` core retrieval & spectral ranking
   - Formula-consensus overlay
   - `AN2` analog refinement
   - Guarded `ICEBERG 2.1` + `GLACIER` forward MS/MS prediction (in isolated `RDKit 2025.03.6` runtime to preserve exact kekulization parity)
   - **`STRAT` weak-group revert**: identifies low-confidence weak molecules (`270/400` in visible split without strong direct library hit) and reverts noisy post-overlays back to clean pre-overlay rankings when confidence gates fail.
3. Ablated cleanly in **`v158` (`0.524` Public / `0.364` Private)** and **`v159` (`0.523` Public / `0.364` Private)**.

### Model #5: `v153` / `v154` Clean Anchor Line (`0.358` Private / `0.509` Public)
1. Built via [`scripts/build_v151_to_v155_suite.py`](../scripts/build_v151_to_v155_suite.py) and earlier `v136–v140` lineage (`docs/FINAL_CAMPAIGN_WRAPUP_20261209.md`).
2. Combines:
   - Clean 7-adduct neutral mass resolution (excluding spurious water-loss adducts) & `-1.4 ppm` systematic mass recalibration (`src/core/adducts.py`).
   - Multi-source pool (`COCONUT + ChEBI/LMSD + novel` ~`788K` base structures) expanded by the **47.7M 1-step Virtual NP derivative tier (`casmi26-vt0`)**.
   - `E180X 1.1` synthetic prior calibration (`Enveda-180` manufactured compounds demoted relative to true natural products).
   - Dual-neural ensemble (`v1 + v80`) + Sovereign Match Shield (`LIB_TAU = 0.825`) + either **`TrainRet` monotonic rescue** (`mp >= 4`, `v153 = 0.509 Public / 0.358 Private`) or **calibrated `RR8` isomer reranker** (`V8=BOTH`, rank-1 locked, `alpha=0.50`, `v154 = 0.508 Public / 0.358 Private`).

---

## 3. Core Techniques Used Across the System (Reference Guide)

| Pillar | Technique | Why It Matters & Where Implemented |
|---|---|---|
| **1. Physics & Mass Calibration** | **Clean 7-Adduct Neutralization + `-1.4 ppm` Offset** | Empirical audit across `1.15M` timsTOF spectra showed a `+1.4 ppm` mass bias; frozen windows (`8.5 ppm` main / `30 ppm` fallback / `20 ppm` direct / `±200 Da` analog) recover **93.94%** pool coverage ([`coverage_noncircular_timsTOF.json`](validation/coverage_noncircular_timsTOF.json), [`src/core/adducts.py`](../src/core/adducts.py)). |
| **2. Canonical Scoring Parity** | **RDKit `2026.03.3` Tautomer InChIKey-14** | Exact competition identity (`TautomerEnumerator().Canonicalize()` → first 14 InChIKey chars) prevents duplicate tautomer slots wasting top-25 rank positions; isolated `RDKit 2025.03.6` runtime handles `ICEBERG/GLACIER` safely. |
| **3. Multi-Peak Library Shielding** | **Sovereign Shield (`0.825`) + `K ≥ 10` ExtLib Gate** | Displacing a true rank-1 costs `-0.50` to `-0.67` MRR; `K ≥ 10` matched fragment peaks stops low-peak decoy matches (`v93 = 0.483`). |
| **4. Multi-Architecture Neural Consensus** | **8 PyTorch Scorers + 4 `e160` + `DreamsFP D2` + `FPNet`** | Complementary spectral-to-fingerprint encoders fused via reciprocal rank fusion (RRF), log-rank mixing, and z-score normalization without raw logit-scale blowups. |
| **5. Forward MS/MS Simulation** | **Guarded `ICEBERG 2.1` + `GLACIER` Entropy Matching** | Simulates candidate fragmentation spectra under matched adduct/instrument/5 eV energy buckets and scores entropy similarity (`scripts/score_choice79_forward.py`, `scripts/build_v164_kernel.py`). |
| **6. Unbiased Meta-Ranking (`v164`)** | **`Ens52MetaRanker` (5-fold GBDT, zero `d_max` leakage)** | Dropping memorized library-hit features (`d_max`) stopped in-domain overfitting and produced our highest Private LB jump (**`0.391`**, `+0.021` over control). |
| **7. First-Choice & External Rescue** | **`Choice79`, `SetT79`, & Unanimous `Spec2Mol + Class3`** | Differential fingerprint ranking + Set Transformers (`src/inference/choice79.py`) and strict 3-channel external molecule injection (`margin >= 0.30`) for candidates absent from base libraries (`scripts/build_v165_strict_rescue_kernel.py`). |
| **8. Empirical Validation Doctrine** | **612-Identity NP Gate (`DC / D1 / D2`) + `1.15M` timsTOF Audit** | Rejected legacy synthetic benchmarks (`v4`/`Enveda-180` scored `0.648` local vs `0.314` LB) and enforced *"DC must gain and D1 must not regress"* before kernel deployment (`AGENTS.md`, `scripts/build_np_holdout_benchmark.py`). |

---

## 4. Major Rejected Experiments (Why We Did Not Ship Them)

Preserved in [`docs/experiments.md`](experiments.md), [`docs/CASMI_20261214.md`](CASMI_20261214.md), and [`docs/validation/`](validation/):

1. **Unscaled Additive Residuals (`v31`, `-0.052` LB):** Logit spreads (`0.83`) overwhelmed the deployed posterior std (`0.082`). Guarded permanently by [`tests/test_v31_residual_rule.py`](../tests/test_v31_residual_rule.py).
2. **Naive PubChem Pool Expansion (`v33`, `-0.057` LB) & Slot Injection (`v35`, `-0.061` LB):** Uncurated pool expansion diluted isomer precision.
3. **Late-Stage Additive Stacking (`v151`–`v155`, `0.497`–`0.503`) & `v157` Superset (`0.508` Public / `0.363` Private):** Local `NP250` CV overfit (`+0.013`..`+0.029`) failed to transfer to Kaggle; `v157`'s `+NLC+C1+FCLC+SDR` stages regressed `-0.016` below `v156`.
4. **MIST CANOPUS / Contrastive / Projection / Sparse Fine-Tune (`Dec 12` campaign):** All 6 MIST variants failed the corrected `612`-NP RRF gate (sparse MSG lost `-0.0249 DC / -0.0267 D1`; provenance audit caught `515/612` overlap in training sources; [`casmi_campaign_20261212_final_result.json`](validation/casmi_campaign_20261212_final_result.json)).
5. **Swarm Rejected Channels (`Dec 14`):** `extlib2` (`NIST14`, `-0.00148 DC`), `A3` PubChem fame priors (`10.09x` PMID bias), `formula_consensus` overlay on `v164` (`-0.00258 DC`), and `E1` neural rank-1 override (`-0.00245 DC`) were all dropped by automated ablation ([`swarm_frontier_audit_20261214.json`](validation/swarm_frontier_audit_20261214.json)).

---

## 5. Quick Reproduction & Verification Commands

```powershell
# Rebuild our #1 Private LB model (v164: 0.391 Private)
python scripts/build_v164_kernel.py

# Rebuild #2 (v163: 0.532 Public / 0.371 Private) and #3 (v162: 0.532 Public / 0.370 Private)
python scripts/build_v163_kernel.py
python scripts/build_iter17_kernel.py

# Rebuild frontier v156 (#4) and v168 / v169 CPU deployment builds
python scripts/build_sota_submission_kernel.py --frontier
python scripts/build_v165_strict_rescue_kernel.py
python scripts/build_choice79_cpu.py
python scripts/build_cpu_ports_v164_v165_v168.py

# Verify core kernel integrity, residual guards, and CPU/MetaRanker/StrictRescue suites
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_v31_residual_rule.py
```
