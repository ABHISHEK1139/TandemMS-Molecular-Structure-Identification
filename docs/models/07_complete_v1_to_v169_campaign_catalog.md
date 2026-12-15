# Complete Campaign Catalog — All 169 Iterations (`v1`–`v169`) & `269` Validation Receipts

While [`01`–`09`](README.md) examine our Top 5 Private Leaderboard models (`v164`, `v163`, `v162`, `v126–v134`, `v123–v125`), our Public milestones (`v156`/`v158`, `v153`/`v154`), and the final Dec 14 CPU submissions (`v168`/`v169`) in deep architectural detail, this catalog documents **all `163` score-sorted kernel directories in [`kernels/`](../../kernels/README.md)**, the **`v160–v161` MIST audit line**, the **`v165–v167` Swarm SetT79/FIORA/Class3 line**, and all validation receipts archived under [`docs/validation/`](../validation/) (including the full `185`-submission score ledger in [`all_kaggle_submissions_scored_20261215.json`](../validation/all_kaggle_submissions_scored_20261215.json)).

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
| **Wave 7 (`v116–v135`, `20` dirs)** | `kaggle_v116..v135` across [`02_zenith`..`05_baseline`](../../kernels/README.md) | Train retrieval (`v116`), `MEGx` NP prior (`v117`), `RR3` Isomer Transformer (`v118`), `FRIGID` DeNovo (`v119`), `20` Train Anchors (`v122`), `FR 3-25` (`v123–v125` **`0.367` Priv**), `APRIOR + UNIQ + E270` (`v126–v134` **`0.368` Priv**) | **`#5`: `0.367`/`0.492` (`v123–125`) · `#4`: `0.368`/`0.499` (`v126–134`)** |
| **Wave 8 (`v136–v150`, `15` dirs)** | `kaggle_v136..v150` across [`04_strong`..`07_unsub`](../../kernels/README.md) | **47.7M 1-Step Virtual NP (`VT`) + `E180X 1.1` (`v136–v140`)**; isolated `Dreams D2` + `Spec2Mol-NP` (`v141–v150`) diagnosis | **`v138`: `0.359`/`0.509`** (`v141–150`: `0.344–0.358` Priv) |
| **Wave 9 (`v151–v159`, `9` dirs)** | `kaggle_v151..v159` across [`03_frontier`..`04_strong`](../../kernels/README.md) | Isolated `VT`/`Main`/`TrainRet`/`RR8` suite (`v151–v155`), **#6 `v156` Frontier Replay (`V66AG+AN2+ICE/GL+STRAT`)**, `v157` superset, `v158–v159` STRAT | **`v153`: `0.358`/`0.509`** · **`v156`/`v158`: `0.364`/`0.524`** |
| **Wave 10 (`v160–v161`, audited)** | Builders in `scripts/build_mist_frontier_kernel.py` + `audit_*` | Strict-EMA MIST CANOPUS-aug (`v161`) & legacy MIST (`v160`) offline NP gate + runtime parity probe | **All 6 MIST variants REJECTED** (`515/612` overlap; `DC -.009 to -.025`) |
| **Wave 11 (`v162–v164`, Top 3)** | [`kernels/01_rank1_to_3_private_0.370_to_0.391/`](../../kernels/01_rank1_to_3_private_0.370_to_0.391/) | **#3 `v162` Control**, **#2 `v163` Swap+D2**, **#1 `v164` `Ens52MetaRanker` (zero `d_max`)** | **`v162`: `0.370`/`0.532` · `v163`: `0.371`/`0.532` · `v164`: `0.391`/`0.521` (`#1`)** |
| **Wave 12 (`v165–v169`, Swarm/CPU)** | [`05_.../v169`](../../kernels/05_baseline_private_0.290_to_0.354/kaggle_v169_cpu_bounded_kernel/) & [`07_.../v168`](../../kernels/07_pending_and_unsubmitted/kaggle_v168_strict_cpu_kernel/) | `SetT79 D2E1` (`v165`), `FIORA OS` (`v166`), `Class3` pool rescue (`v167`), unanimous **`v168` Strict Rescue CPU**, **`v169` Choice79 CPU** | `v169`: `0.346`/`0.466` · `v168`: `TIMEOUT` (`+0.067` local DC) |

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

## 3. Complete Inventory of the `269` Validation Receipts & Saved Bundles

Every experiment, push audit, parity verification, and leaderboard snapshot across the repository is preserved in [`docs/validation/`](../validation/) (`269` JSON files) alongside `4` lightweight runtime bundles in `bundles/`:

| Archive Category | Count | Representative Files & What They Prove |
|---|---:|---|
| **Historical `v1–v159` Receipts** | `131` | `v50..v159` submissions, `v66_v67_results.json`, `v85_extlib_overlay.json`, `v116..v155` ablation benchmarks, `coverage_noncircular_timsTOF.json` (`1.15M` spectra), negative results (`v31`, `v33`, `phase42`). |
| **`v160–v169` & Swarm Campaign** | `62` | `v162..v169` push receipts, commit verifications, `v163_d2_swap_gate_20261214.json`, `v165_v167_campaign_20261214.json`, `v168_strict_rescue_20261214T192734Z.json`, `v169_offline_lock_20261214.json`, `v169_forward_sensitivity_20261214.json`. |
| **`Dec 12–15` Diagnostics & CPU** | `29` | `final_kaggle_submissions_20261215.json`, `swarm_meta_ranker_bundle_20261214.json`, `swarm_frontier_audit_20261214.json`, `swarm_class3_contrastive_20261214.json`, `swarm_fiora_adjudication_20261214.json`, `timstof_training_feasibility_20261212.json`. |
| **`MIST` Audits & Runtime Probes** | `23` | `casmi_campaign_20261212_final_result.json`, `mist2026_20261212_*`, `mist_finetune_*`, `mist_zeroshot_feasibility_20261209.json`. |
| **Compact Saved `bundles/`** | `4` dirs | `v164_ens52/` (`1.93 MB` #1 weights + `meta_ranker_infer.py`), `choice79_v169/` (`3.27 MB`), `v25_gbdt36/` (`384 KB`), `v165_v167_infer/` (119.6 MiB). |

---

## 4. Verification Status of Archived Code & Builders

- All `163` score-sorted items in [`kernels/README.md`](../../kernels/README.md) (`01_rank1_to_3_private_0.370_to_0.391` .. `07_pending_and_unsubmitted`) are AST-parsed and covered by the versioned test suites in `tests/`.
- For complete instructions on restoring heavy multi-GB Kaggle weights (`fp_models/`, `class3_dual_contrast_net.pt`, `spec2mol_np_best.pt`, `parquets`) on a blank PC, see [`docs/RESUME_AND_RECOVERY_GUIDE.md`](../RESUME_AND_RECOVERY_GUIDE.md).

---

## 5. Detailed Lineage Breakdown: Why Each Early Wave Existed

If explaining the full evolution from baseline `0.119` to final `0.391` Private / `0.532` Public:
1. **Waves 1–2 (`v1–v40`, `0.119 -> 0.451` Public):**
   - `v1–v29`: Established clean adduct parsing (`NH4`, `NEG` in `v25–v26`) and the first `36`-feature monotonic GBDT (`bundles/v25_gbdt36/`).
   - `v30` (`0.314`): Introduced the `31`-feature bagged GBDT + conditional `MS2DeepScore` shield (`min_direct=0.50`) and uncovered the `AnalogIndex` silent-zero trap.
   - `v32` (`0.451`): Expanded the pool with `ChEBI/LMSD` additions, `E2R2` runner-up hedging, and high-margin PubChem consensus — jumping `+0.137` Public.
   - Negative ablations preserved in `v31` (unscaled residual `-0.052`), `v33` (uncurated PubChem `-0.057`), `v35` (slot injection `-0.061`), and `v36–v41` (pool-refresh shift decomposition `774,943 -> 788,589`).
2. **Waves 3–5 (`v41–v89`, `0.451 -> 0.482` Public):**
   - Introduced **Sovereign Match Shield (`LIB_TAU = 0.825`)** (`v44 = 0.477`), **Depth-3 cleavage physics**, **orthogonal RRF (`v55 = 0.478`)**, **DocPrior & NP vendor suppression**, **RDKit `2026.03.3` canonical tautomer dedup (`v66`)**, **5-Gate leader promotion (`v67`)**, **Reranker v2.1 (`v78–v80`)**, and **deep external library consensus (`v85 = 0.482`)**.
3. **Wave 6 (`v90–v115`, `0.482 -> 0.492` range):**
   - **`v93` (`0.483` Public):** Solved low-cosine decoy admission by enforcing **`K >= 10` matched fragment peaks** down to `TAU_GOLD = 0.78`.
   - Explored `Reranker v2.2` (`v95/v103`), `Frag25` fragment re-scoring (`v97–v99`), bipartite/dual-spectrum/hub-damped architectures (`v105–v115`).
4. **Waves 7–8 (`v116–v150`, `0.492 -> 0.509` Public / `0.358` Private):**
   - **`v116–v135`:** Added non-e180 `train.parquet` retrieval (`v116`), `MEGx` NP priors, `RR3` isomer transformer (`v118`), `UNIQ` dispute resolution, `APRIOR` label-rate prior, and `LOTUS` natural product taxonomy (`0.498–0.500` Zenith bridge).
   - **`v136–v140` (`0.509`):** Integrated the **47.7M 1-step Virtual Natural Product tier (`casmi26-vt0`)** + **`E180X 1.1`** synthetic classifier (`AUC = 0.9999`) + Dual-Neural `v1+v80`.
   - **`v141–v150` (`0.462–0.502`):** Isolated `s2m_ct`, `pc_runner` dilution, and `neural_ok.all()` dropout regressions cleanly.
5. **Waves 9–12 (`v151–v169`, `0.509 -> 0.532` Public · `0.358 -> 0.391` Private):**
   - **`v151–v155`:** Confirmed stack saturation at `0.509` (`#5` `v153`/`v154` `0.358` Private).
   - **`v156–v159`:** Forked `V66AG` + overlay + `AN2` + guarded `ICEBERG/GLACIER` + `STRAT` -> **`v156 = 0.524` Public / `0.364` Private (`#4`)**.
   - **`v160–v161`:** Audited & rejected 6 MIST integrations (`Dec 12` gate).
   - **`v162–v164`:** Pinned `Iter17` 12-arch (`v162 = 0.532/0.370`, `#3`) -> fixed `C2a` swap + `DreamsFP D2` (`v163 = 0.532/0.371`, `#2`) -> replaced manual weights with **zero-`d_max` 5-fold `Ens52MetaRanker` (`v164 = 0.391` Private / `0.521` Public, `#1`)**.
   - **`v165–v169`:** Built `SetT79`, `FIORA OS`, `Class3` rescue, `v168` strict unanimous rescue (`TIMEOUT` on hidden CPU rerun, retained), and `v169` `Choice79` CPU (`0.346` Private / `0.466` Public).

---

## 6. How to Trace Any Single Historical Model in 10 Seconds

To inspect exact source code, cell hyperparams, and evaluation provenance for any version `vN`:
1. **Notebook & Metadata:** Look up `kaggle_v<N>_kernel` directly by score tier in [`kernels/README.md`](../../kernels/README.md) (`kernels/01_...` through `kernels/07_...`).
2. **Builder Script:** Search `scripts/build_*v<N>*` or inspect [`docs/reports/FINAL_CAMPAIGN_WRAPUP_20261209.md`](../reports/FINAL_CAMPAIGN_WRAPUP_20261209.md) and [`docs/reports/CASMI_20261214.md`](../reports/CASMI_20261214.md).
3. **Validation JSON Receipt:** Look up `docs/validation/*v<N>*` (or [`docs/validation/final_kaggle_submissions_20261215.json`](../validation/final_kaggle_submissions_20261215.json) for scored Public & Private results).
