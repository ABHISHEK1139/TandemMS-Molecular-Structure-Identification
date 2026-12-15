# Top 5 Best Models & Techniques Playbook — CASMI 2026 (`MoleculeID-MS`)

**Competition:** Kaggle `enveda-CASMI26-molecule-id-mass-spectra`  
**Scorer Identity:** **MRR@25** over up to 25 `;`-joined SMILES per `molecule_id`, canonicalized under **RDKit `2026.03.3` `TautomerEnumerator().Canonicalize()` → first 14 InChIKey characters**.  
**Final Snapshot:** [`docs/validation/final_kaggle_submissions_20261215.json`](validation/final_kaggle_submissions_20261215.json) (`2026-12-15`)

This hub links to **standalone, full-length technical guides (`~90–160` lines each)** for every Top 5 model, our late CPU frontier runs (`v169` scored, `v168` timed out), all `169` iterations, every core engineering technique, and [**complete dataset & multi-route reproduction instructions**](DATASETS_AND_REPRODUCTION_GUIDE.md) — structured so any reviewer or interviewer can trace exact design steps, hyperparameters, validation gates, and negative-result lessons.

---

## 1. Dedicated Model-by-Model Guides (`docs/models/`, Sorted by Private LB -> Public LB)

| Rank | Model Version (Full Guide) | Score-Sorted Kernel Folder | Private LB | Public LB | Kaggle Ref | Builder Script |
|---:|---|---|---:|---:|---|---|
| **#1** | [**`v164` Iter17 Swap D2 + `Ens52MetaRanker`**](models/01_v164_iter17_swap_d2_ens52.md) | [`01_.../kaggle_v164_kernel`](../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v164_kernel/casmi26-v164-iter17-swap-d2-ens52.ipynb) | **`0.391`** | `0.521` | `59887635` | [`build_v164_kernel.py`](../scripts/build_v164_kernel.py) |
| **#2** | [**`v163` Iter17 Swap D2 Calibrated**](models/02_v163_iter17_swap_d2_cal.md) | [`01_.../kaggle_v163_kernel`](../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v163_kernel/casmi26-v163-iter17-swap-d2-cal.ipynb) | **`0.371`** | **`0.532`** | `59886566` | [`build_v163_kernel.py`](../scripts/build_v163_kernel.py) |
| **#3** | [**`v162` Iter17 Control (12-Arch Ranks 2–25)**](models/03_v162_iter17_control.md) | [`01_.../kaggle_v162_kernel`](../kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v162_kernel/casmi26-v162-iter17-control.ipynb) | **`0.370`** | **`0.532`** | `59848555` | [`build_iter17_kernel.py`](../scripts/build_iter17_kernel.py) |
| **#4** | [**`v126–v134` `APRIOR + UNIQ 1.1 + E270`**](models/08_v126_to_v134_aprior_uniq_zenith.md) | [`02_.../kaggle_v134_kernel` (`9` kernels)](../kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel/casmi26-apex-sota-v134-aprior-uniq-smax040.ipynb) | **`0.368`** | `0.499`/`0.498` | `58775134` | [`build_v131_to_v135_suite.py`](../scripts/build_v131_to_v135_suite.py) |
| **#5** | [**`v123–v125` `FR 3–25` + `20 Anchors` + `UNIQ`**](models/09_v123_to_v125_fr325_anchors.md) | [`02_.../kaggle_v125_kernel` (`3` kernels)](../kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel/casmi26-apex-sota-v125-grand-sota-zenith.ipynb) | **`0.367`** | `0.492` | `58591145` | [`build_v122_to_v125_suite.py`](../scripts/build_v122_to_v125_suite.py) |
| **#6 (Pub #2)** | [**`v156` / `v158` Frontier Replay (`V66AG+AN2+STRAT`)**](models/04_v156_frontier_replay.md) | [`03_.../kaggle_v156_kernel`](../kernels/03_frontier_private_0.360_to_0.364/kaggle_v156_kernel/casmi26-v156-frontier-524-replay.ipynb) | **`0.364`** | `0.524` | `59421298`/`59604345` | [`build_sota_submission_kernel.py`](../scripts/build_sota_submission_kernel.py) |
| **Pub Milestone** | [**`v153` / `v154` 47.7M Virtual NP + `TrainRet`/`RR8`**](models/05_v153_v154_virtual_np_anchor.md) | [`04_.../kaggle_v153`](../kernels/04_strong_private_0.355_to_0.359/kaggle_v153_kernel/casmi26-sota-v153-trainret-mp4-monotonic.ipynb) / [`v154`](../kernels/04_strong_private_0.355_to_0.359/kaggle_v154_kernel/casmi26-sota-v154-rr8-lock1-alpha050.ipynb) | **`0.358`** | `0.509`/`0.508` | `59316032`/`59316475` | [`build_v151_to_v155_suite.py`](../scripts/build_v151_to_v155_suite.py) |
| **CPU Frontier** | [**`v169` (`0.346`/`0.466`) & `v168` (`TIMEOUT`)**](models/06_v168_v169_pending_cpu_frontier.md) | [`05_.../v169`](../kernels/05_baseline_private_0.290_to_0.354/kaggle_v169_cpu_bounded_kernel/casmi26-v169-choice79-cpu.ipynb) / [`07_.../v168`](../kernels/07_pending_and_unsubmitted/kaggle_v168_strict_cpu_kernel/casmi26-v168-sett79-strict-cpu.ipynb) | `0.346` / `TIMEOUT` | `0.466` / `TIMEOUT` | `59885817`/`59890162` | [`build_choice79_cpu.py`](../scripts/build_choice79_cpu.py), [`build_v165_strict_rescue_kernel.py`](../scripts/build_v165_strict_rescue_kernel.py) |
| **All `165` Kernels** | [**Complete `v1–v169` Catalog & Score Tiers**](models/07_complete_v1_to_v169_campaign_catalog.md) | [**`kernels/README.md` (`7` Score Tiers)**](../kernels/README.md) | `0.083 -> 0.391` | `0.099 -> 0.532` | `185` retained | [`validation/`](validation/) |

---

## 2. Dedicated Technique Deep-Dives (`docs/techniques/`)

| Chapter | Core Systems & Concepts Documented |
|---|---|
| [**`01_physics_retrieval_and_mass_calibration.md`**](techniques/01_physics_retrieval_and_mass_calibration.md) | Clean 7-adduct neutralization, `-1.4 ppm` timsTOF shift, `8.5 / 30 / 20 ppm / ±200 Da` frozen search windows, `RDKit 2026.03.3` vs `2025.03.6` runtime isolation, `1.15M` timsTOF `93.94%` coverage proof, and `47.7M` Virtual NP pool (`vt0`). |
| [**`02_neural_consensus_and_forward_physics.md`**](techniques/02_neural_consensus_and_forward_physics.md) | 8 published neural encoders (`em_fpformer` .. `fragdiff_bridge`), `4 jnliang e160` scorers, 13th SSL `DreamsFP D2` (`tan+cos`), `FPNet` 6-model bank, conditional `MS2DeepScore` shield, and guarded `ICEBERG 2.1 + GLACIER` forward MS/MS matching. |
| [**`03_meta_ranking_guards_and_external_rescue.md`**](techniques/03_meta_ranking_guards_and_external_rescue.md) | Zero-`d_max` `Ens52MetaRanker` (`5`-fold `GroupKFold`, `4` model families, `0.35` R1 margin), `Choice79`/`SetT79` differential fingerprint SetTransformers, `Sovereign Shield (0.80–0.825)`, `K >= 10` ExtLib gating, in-place `C2a` swap, `STRAT` weak revert, and unanimous `Spec2Mol + Class3` rescue (`v168`). |
| [**`04_validation_doctrine_and_rejected_ablations.md`**](techniques/04_validation_doctrine_and_rejected_ablations.md) | Exposure of synthetic `v4`/`Enveda-180` (`0.648` local vs `0.314` LB) and `NP250` traps, the `612`-identity NP gate (`DC/D1/D2/DX`), and full negative-result records (`v31`, `v33`, `v35`, `v141–v155`, `v157`, `MIST` ×6, `extlib2`, `A3`, `E1`). |

---

## 3. Master Quick-Verify Commands

```powershell
# Rebuild Top #1 Private LB model (v164: 0.391 Private) and Top #2 / #3 models (0.532 Public)
python scripts/build_v164_kernel.py
python scripts/build_v163_kernel.py
python scripts/build_iter17_kernel.py

# Verify Top-5 builders, CPU ports, Choice79, Strict Rescue, and residual invariants
python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v163_iter17_d2_swap.py tests/test_iter17_control.py tests/test_v168_strict_rescue.py tests/test_cpu_ports_v164_v165_v168.py tests/test_choice79.py tests/test_isomer_choice.py tests/test_mist_frontier.py tests/test_v31_residual_rule.py
```
