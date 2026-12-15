# Complete Campaign Catalog — All 169 Iterations (`v1`–`v169`) & `245` Validation Receipts

While [`01`–`06`](README.md) examine our Top 5 Private Leaderboard models (`v164`, `v163`, `v162`, `v156`, `v153/v154`) and the final Dec 14 CPU submissions (`v168`/`v169`) in deep architectural detail, this catalog documents **all remaining `158` kernel versions in [`kernels/history/`](../../kernels/history/)**, the **`v160–v161` MIST audit line**, the **`v165–v167` Swarm SetT79/FIORA/Class3 line**, and all **`245` JSON validation receipts** archived under [`docs/validation/`](../validation/).

---

## 1. Chronological Map Across All 12 Engineering Waves (`v1` -> `v169`)

| Wave | Folders in `kernels/` | Primary Engineering Theme | Milestone Result |
|---|---|---|---|
| **Wave 1 (`v5–v29`, `27` dirs)** | `kaggle_v5_kernel` .. `kaggle_v29_kernel` + `v23_train`, `v25_nh4`, `v26_neg` | Baseline physics filtering, NH4/NEG adduct routing, `v23` Peak Graph, `v25` 36-feature monotonic GBDT | `v1–v9`: `0.119` Public -> pre-ranker foundation |
| **Wave 2 (`v30–v40`, `11` dirs)** | `kaggle_v30_kernel` .. `kaggle_v40_kernel` (+ `b423`, `v33b`) | 31-feature bagged GBDT + `MS2DeepScore` shield (`v30`), ChEBI/LMSD + `E2R2` (`v32`), residual & PubChem ablations | `v30`: **`0.314`** · `v32`: **`0.451`** Public |
| **Wave 3 (`v41–v49`, `9` dirs)** | `kaggle_v41_control` .. `kaggle_v49_kernel` | Pool-refresh control (`v41`), multi-peak shields, `v44` Pub477 Shield, multi-energy & Depth-3 cleavage consensus | `v44`: **`0.477`** Public |
| **Wave 4 (`v50–v69`, `20` dirs)** | `kaggle_v50_kernel` .. `kaggle_v69_kernel` | Unclamped Depth-3, `DocPrior`, orthogonal RRF (`v55`), NP calibration, neutral-loss, vendor suppression, RDKit tautomer dedup (`v66`), 5-Gate (`v67`), Neural Ensemble (`v68–v69`) | `v55`: **`0.478`** Public |
| **Wave 5 (`v70–v89`, `21` dirs)** | `kaggle_v70_kernel` .. `kaggle_v89_kernel` (+ `v86b`) | Conditional library/Class-3 fusion (`v72–v75`), `Reranker v2.1` (`v78–v80`), same-formula tournament (`v82`), stepped-CE & deep ExtLib (`v85–v89`) | `v85`: **`0.482`** Public |
| **Wave 6 (`v90–v115`, `26` dirs)** | `kaggle_v90_kernel` .. `kaggle_v115_kernel` | Sovereign Shield (`v90`), spectral coherence (`v91`), **$K \ge 10$ ExtLib rescue (`v93`)**, `Reranker v2.2` (`v95/v103/v109`), `Frag25` (`v97–v99`), bipartite/dual-spectrum/hub-damped networks (`v105–v115`) | `v93`: **`0.483`** Public |
| **Wave 7 (`v116–v135`, `20` dirs)** | `kaggle_v116_kernel` .. `kaggle_v135_kernel` | Train retrieval (`v116`), `MEGx` NP prior (`v117`), `RR3` Isomer Transformer (`v118`), `FRIGID` DeNovo (`v119`), `20` Train Anchors (`v122`), `FR 3-25` (`v123`), `UNIQ` + `APRIOR` (`v124–v135`), LOTUS | Zenith `0.498–0.500` bridge |
| **Wave 8 (`v136–v150`, `15` dirs)** | `kaggle_v136_kernel` .. `kaggle_v150_kernel` | **47.7M 1-Step Virtual NP (`VT`) + `E180X 1.1` (`v136–v140`)**; isolated `Dreams D2` + `Spec2Mol-NP` (`v141–v150`) diagnosis | **`v136–v140`: `0.509` Public** (`v141–150`: `0.462–0.502`) |
| **Wave 9 (`v151–v159`, `9` dirs)** | `kaggle_v151_kernel` .. `kaggle_v159_kernel` | Isolated `VT`/`Main`/`TrainRet`/`RR8` suite (`v151–v155`), **#4 `v156` Frontier Replay (`V66AG+AN2+ICE/GL+STRAT`)**, `v157` superset check, `v158–v159` STRAT | **`v153`: `0.358`/`0.509`** · **`v156`: `0.364`/`0.524`** |
| **Wave 10 (`v160–v161`, audited)** | Builders in `scripts/build_mist_frontier_kernel.py` + `audit_*` | Strict-EMA MIST CANOPUS-aug (`v161`) & legacy MIST (`v160`) offline NP gate + runtime parity probe | **All 6 MIST variants REJECTED** (`515/612` overlap; `DC -.009 to -.025`) |
| **Wave 11 (`v162–v164`, Top 3)** | `kernels/final_submissions/kaggle_v162..v164` | **#3 `v162` Control**, **#2 `v163` Swap+D2**, **#1 `v164` `Ens52MetaRanker` (zero `d_max`)** | **`v162/163`: `0.532` Pub** · **`v164`: `0.391` Priv (`#1`)** |
| **Wave 12 (`v165–v169`, Swarm/CPU)** | `scripts/build_v165..v167`, `final_submissions/kaggle_v168..v169` | `SetT79 D2E1` (`v165`), `FIORA OS` (`v166`), `Class3` pool rescue (`v167`), unanimous **`v168` Strict Rescue CPU**, **`v169` Choice79 CPU** | `v169`: `0.346`/`0.466` · `v168`: `PENDING` (`+0.067` local DC) |

---

## 2. Deep Notes on Key Intermediate & Companion Families (`v160–v161`, `v165–v167`)

### A. `v160` & `v161` — MIST Audits & Mandatory Kaggle Runtime Probe (`Dec 12`)
- **Builders:** [`scripts/build_mist_frontier_kernel.py`](../../scripts/build_mist_frontier_kernel.py), [`scripts/build_mist_runtime_probe_kernel.py`](../../scripts/build_mist_runtime_probe_kernel.py), [`scripts/package_mist2026_runtime.py`](../../scripts/package_mist2026_runtime.py).
- **What Was Built:** Tested `CANOPUS-aug` MIST (`v161`), legacy fine-tuned MIST (`v160`), sparse full-encoder MSG fine-tuning (`train_mist2026_sparse_encoder.py`), frozen-encoder contrastive projection (`experiment_mist2026_projection.py`), and an isolated Kaggle probe (`casmi26-mist2026-actual-runtime-parity-probe` matching CUDA reference within `5.499e-7`).
- **Why Not Submitted for Final Scoring:** Auditing the raw data exposed that the historical `timsTOF 400` cohort was `100% Enveda-180` drug-like molecules, `515 / 612` NP identities appeared in MIST training data, and all 6 RRF integration arms failed the `612`-NP gate ([`casmi_campaign_20261212_final_result.json`](../validation/casmi_campaign_20261212_final_result.json)). `kaggle_v160_kernel/` & `kaggle_v161_kernel/` remain gitignored; only audited scripts, tests (`tests/test_mist_frontier.py`), and `23` validation JSONs are archived.

### B. `v165`, `v166`, `v167` — Swarm Candidate Families Behind `v168` (`Dec 14`)
Recorded verbatim in [`docs/validation/v165_v167_campaign_20261214.json`](../validation/v165_v167_campaign_20261214.json):
1. **`v165` (`casmi26-v165-sett79-d2e1-multitier`, [`scripts/build_v165_kernel.py`](../../scripts/build_v165_kernel.py)):**
   - Multi-tier `SetT79` + `Ens` ranker (`abhishek6545/casmi26-meta-ranker-v165`, max OOF parity diff `6.91e-7`).
   - 612-NP gate: `DC .37239 -> .41570 (+0.04331)`, `D1 .85877 -> .90488 (+0.04611)`, `D2 .77371 -> .84742 (+0.07370)`.
   - Retained as the parent ranker inside **`v168` Strict Rescue**, after public-panel projection showed `-0.012` when unconditionally replacing rank 1 without unanimous rescue gating.
2. **`v166` (`casmi26-v166-multimodal-c3-fiora-sett`, [`scripts/build_v166_kernel.py`](../../scripts/build_v166_kernel.py)):**
   - Added `FIORA OS v1` (`ahmedberatozer/casmi26-fiora-os-v1`) + `Spec2Mol-NP` + `SetT79`: `DC +0.04188` (`6` R1 dmg), `D2 +0.07308` (`11` R1 dmg). Rejected vs `v165` due to higher damage and `~5s/mol` GPU cost.
3. **`v167` (`casmi26-v167-class3-pool-rescue`, [`scripts/build_v167_kernel.py`](../../scripts/build_v167_kernel.py)):**
   - Tested broad Class-3 contrastive pool rescue (`class3_dual_contrast_net.pt`, `Spec2Mol-NP`, `PubChemLite`): broad pool insertion harmed precision (`v167_broad` rejected), whereas tightening it via [`scripts/build_v167_strict_kernel.py`](../../scripts/build_v167_strict_kernel.py) into **`v168` SetT79 Strict Rescue (`max_add=1`, `margin >= 0.30`, unanimous 3-channel win)** delivered `+0.06699 DC` (`41/0` rescues/dmg).

---

## 3. Complete Inventory of the `245` Validation Receipts & Saved Bundles

Every experiment, push audit, parity verification, and leaderboard snapshot across the repository is preserved in [`docs/validation/`](../validation/) (`245` JSON files) alongside `4` lightweight runtime bundles in `bundles/`:

| Archive Category | Count | Representative Files & What They Prove |
|---|---:|---|
| **Historical `v1–v159` Receipts** | `131` | `v50..v159` submissions, `v66_v67_results.json`, `v85_extlib_overlay.json`, `v116..v155` ablation benchmarks, `coverage_noncircular_timsTOF.json` (`1.15M` spectra), negative results (`v31`, `v33`, `phase42`). |
| **`v160–v169` & Swarm Campaign** | `62` | `v162..v169` push receipts, commit verifications, `v163_d2_swap_gate_20261214.json`, `v165_v167_campaign_20261214.json`, `v168_strict_rescue_20261214T192734Z.json`, `v169_offline_lock_20261214.json`, `v169_forward_sensitivity_20261214.json`. |
| **`Dec 12–15` Diagnostics & CPU** | `29` | `final_kaggle_submissions_20261215.json`, `swarm_meta_ranker_bundle_20261214.json`, `swarm_frontier_audit_20261214.json`, `swarm_class3_contrastive_20261214.json`, `swarm_fiora_adjudication_20261214.json`, `timstof_training_feasibility_20261212.json`. |
| **`MIST` Audits & Runtime Probes** | `23` | `casmi_campaign_20261212_final_result.json`, `mist2026_20261212_*`, `mist_finetune_*`, `mist_zeroshot_feasibility_20261209.json`. |
| **Compact Saved `bundles/`** | `4` dirs | `v164_ens52/` (`1.93 MB` #1 weights + `meta_ranker_infer.py`), `choice79_v169/` (`3.27 MB`), `v25_gbdt36/` (`384 KB`), `v165_v167_infer/` (`75 KB`). |

---

## 4. Verification Status of Archived Code & Builders

- All `158` `kernels/history/` notebooks and all `5` `kernels/final_submissions/` packages are AST-parsed and covered by the versioned test suites in `tests/` (`44` kernel-path & core suites verified `0` failures in commit `af850d4`).
- For complete instructions on restoring heavy multi-GB Kaggle weights (`fp_models/`, `class3_dual_contrast_net.pt`, `spec2mol_np_best.pt`, `parquets`) on a blank PC, see [`docs/RESUME_AND_RECOVERY_GUIDE.md`](../RESUME_AND_RECOVERY_GUIDE.md).
