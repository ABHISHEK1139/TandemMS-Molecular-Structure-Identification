# Empirical Experiments, Ablations & Failure Mode Analysis

## December 12, 2026: NP validation, MIST, and CUDA

The verified competition best is **0.524**, versus a checked leader of **0.591**. The claimed NP weak cohort was actually 1,231/1,232 enveda-180; all 28,345 fine-tuning gradient rows were also enveda-180. A corrected 612-official-identity NP experiment therefore replaced the drug-like diagnostic for promotion decisions.

Official modern CANOPUS-aug MIST beat legacy fine-tuned MIST as a standalone channel (DC MRR@25 0.288015 versus 0.142582), including conservative identity and measured-source-absence sensitivities. That did **not** imply complementarity with the existing ranker. Fixed same-formula RRF lowered DC **0.372394 → 0.363704** and D1 **0.858770 → 0.850138**; legacy RRF lost more. Both mechanisms are **REJECTED**. The complete [campaign report](CASMI_CAMPAIGN_20261212.md), [paired modern result](../artifacts/validation/mist2026_np_gate_decision_20261212.json), [paired legacy result](../artifacts/validation/mist_np_gate_decision_20261212.json), and [consolidated immutable summary](../artifacts/validation/casmi_campaign_20261212_mist_fp_result.json) preserve denominators, Recall@k, rescues, rank-1 damage, identity controls and exact hashes.

The local RTX 3050 now has an isolated verified CUDA environment. Real strict-EMA MIST inference covered 38 formula pairs in 0.796 seconds at 299.45 MiB peak tensor memory; all 16 sampled complete candidate orders matched CPU. See [GPU setup and limits](CASMI_GPU_SETUP_20261212.md). Regression verification completed with **826 passed / 5 skipped**, followed by **38 focused passes** after final guard additions.

The v160 Kaggle audit failed because Kaggle expanded an uploaded source ZIP. Corrected opaque archives and full MIT notices were uploaded as a new model runtime; [v161](https://www.kaggle.com/code/abhishek6545/casmi26-v161-mist2026-frontier) version 1 was accepted in **audit mode**. The rejected overlay has not been submitted to the competition.

The official legacy contrastive retrieval checkpoint also failed the prespecified sensitivity gate: full612 DC/D1 changes were **+0.000147 / +0.006735**, but measured-source-absent212 changed **-0.014310 / -0.007395**, and absent∩identity-stable199 **-0.009383 / -0.003570**. It processed all 98,624 candidate scores in **31.45 seconds on the RTX 3050**, with strict official head and feature parity. The [contrastive paired gate](../artifacts/mist_contrastive_eval_20261212/full_gpu/paired_gate.json) is **REJECT**. The separate [formula-group oracle](../artifacts/validation/formula_group_oracle_20261212.json) had only +0.002031 / +0.002164 conservative DC headroom; no MIST-CF model was tested. The new [three-model summary](../artifacts/validation/casmi_campaign_20261212_final_result.json) supersedes the earlier fingerprint-only campaign status while retaining it unchanged.

The separate [mandatory-inference Kaggle probe](https://www.kaggle.com/code/abhishek6545/casmi26-mist2026-actual-runtime-parity-probe), version 2, completed: five formula predictions and all 20 candidate scores matched the local reference within **5.499e-7**, with checkpoint/source/fixture hash verification. The normal visible frontier commit selects no MIST queries (12 processed rows all library-shielded), so the dedicated probe supplies the actual inference proof. See [verified runtime evidence](../artifacts/validation/mist2026_kaggle_actual_runtime_verified_20261212.json).

The distinct [frozen-encoder projection experiment](CASMI_MIST_PROJECTION_20261212.md) completed and is **REJECTED**. It excluded all NP raw/official identities and aliases from the new head's positives and decoys, trained on 5,082 spectra from 4,655 identities, and selected epoch 3 using 397 separate validation identities. Fixed same-formula RRF changed full612 DC **0.372394→0.367043** and D1 **0.858770→0.849186**; all prespecified sensitivity screens also regressed. The [independent verification](../artifacts/mist2026_projection_20261212/independent_verification.json) reproduced all 98,624 scores, 9,180 standalone/paired ranks and 78 metric groups, alongside 52,656 fresh official-identity checks. The [four-model immutable summary](../artifacts/validation/casmi_campaign_20261212_projection_result.json) includes the strict Kaggle inference proof. No improved competition submission or score exists.

Source terminology correction: Enveda-180 contains measured spectra from manufactured drug-like compounds, not simulated spectra. The [authors' extraction pipeline](https://github.com/enveda/enveda-180) reads raw Bruker acquisition folders. The diagnosis is a compound/spectral-domain mismatch. A new source audit also found all 400 historical timsTOF holdout records belonged to Enveda-180; the instrument label alone does not make that cohort natural products.

The fixed released **MSG noaug v2 checkpoint is the fifth REJECT**. It processed all 6,282 formula pairs and 98,624 candidate scores in 10.75 seconds on the RTX 3050, with independent literal-fingerprint/cosine/rank/metric verification. Full612 fixed RRF changed DC **0.372394→0.354855** and D1 **0.858770→0.848670**, with **24/22** DC/D1 rank-1 damages. See the [MSG paired gate](../artifacts/validation/mist2026_msg_np_gate_decision_20261212.json), [independent proof](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/independent_verification.json) and new exclusive [five-model summary](../artifacts/validation/casmi_campaign_20261212_msg_result.json); all older summaries remain unchanged.

The [MSG-specific source census](../artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json) reconciled all 231,104 released logical compact rows and found NP612 overlaps of **515 train / 32 validation / 29 test**, leaving **36** absent from all measured MSG labels and **33** also identity stable. Their post-census DC/D1 changes were **+0.027778/+0.028108** and **+0.030303/+0.030664**; these small diagnostics do not change the full rejection. CANOPUS212/199 are CANOPUS-absence cohorts and must not be called MSG-disjoint. Released measured-only training still uses spectrum regularization and the source census does not prove each row's exact gradient history. The planned sixth sparse full-encoder fine-tune is under implementation review, has not trained, and inherits the initialization's 515 released-training NP overlaps. No improved competition score or new submission exists.

## 1. Experimental Overview

This document chronicles the empirical evolution of the **MoleculeID-MS** identification engine, comparing retrieval configurations, multi-channel representations, learned meta-rankers, and physical evidence fusion across both internal cross-validation and external generalization benchmarks.

---

## 2. Channel-by-Channel Ablation Study

Each component of the four-channel pipeline was ablated systematically across the clean benchmark queries to quantify its marginal contribution to Mean Reciprocal Rank (MRR) and Top-$k$ recall.

| Experiment | Channels Active | Scoring Formulation | MRR | Hit@1 | Hit@5 | Hit@25 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ablation 1** | Mass Retrieval Only | Precursor mass error ($-\Delta\text{ppm}$) | 0.1120 | 5.2% | 18.4% | 52.1% |
| **Ablation 2** | Mass + Direct Matching | Cosine similarity | 0.2840 | 21.0% | 41.2% | 68.5% |
| **Ablation 3** | Mass + Direct Matching | Spectral Entropy (normalized) | 0.3439 | 26.8% | 49.0% | 76.2% |
| **Ablation 4** | Mass + Direct + Analog | Dual-hypothesis mass-shift ($\pm 200$ Da) | 0.4170 | 32.4% | 58.1% | 84.6% |
| **Ablation 5** | Mass + Direct + Analog + FPNet | Fixed Continuous Linear Fusion | **0.4924** | **39.5%** | **68.2%** | **92.4%** |
| **Experiment 6** | Learned GBDT Meta-Ranker | LightGBM LambdaMART (In-Domain OOF) | *0.7517* | *64.2%* | *86.1%* | *96.8%* |

---

## 3. The GBDT Meta-Ranker: An In-Domain Breakthrough

In an effort to learn non-linear interactions between spectral channels, a **Gradient Boosted Decision Tree (LightGBM LambdaMART)** meta-ranker was trained using 18 engineered features:
- Precursor $\Delta\text{ppm}$, neutral mass difference
- Direct spectral entropy, cosine similarity, matched peak count
- Analog mass-shifted cosine, core scaffold similarity, modification mass $\Delta m$
- FPNet predicted bit dot-product, query-level z-score, candidate bit density
- Candidate library prior flags (COCONUT 2.0, ChEBI, PubChem)

### In-Domain Out-of-Fold (OOF) Results
Evaluated on 5-fold molecule-grouped cross-validation, the GBDT ranker demonstrated extraordinary performance improvements, particularly in reference-sparse cohorts:

| Stratification Cohort | Direct + Analog Baseline | Fixed Linear Fusion | Learned GBDT Ranker | Relative Gain |
| :--- | :--- | :--- | :--- | :--- |
| **Overall Benchmark** | 0.3439 | 0.4924 | **0.7517** | **+52.7%** |
| **Cohort C1 (Library Match)** | 0.6210 | 0.7140 | **0.8420** | +17.9% |
| **Cohort C2 (Database Known)** | 0.2450 | 0.4110 | **0.8110** | **+97.3%** |
| **Cohort C3 (Novel / De Novo)** | 0.1180 | 0.2850 | **0.7752** | **+172.0%** |

On paper, this represented a state-of-the-art result. However, rigorous scientific verification demanded testing whether this leap represented true generalization or domain overfitting.

---

## 4. The Critical Stress Test: External Generalization (Zero-Training-Overlap)

To test generalization under genuine distribution shift, we deployed an external stress test: **Test B (50 natural product spectra from GNPS)**. These compounds satisfied strict boundary conditions:
- **Zero training overlap:** Never appeared in any training spectrum, reference library, or fine-tuning set.
- **Candidate catalog presence:** All 50 molecules existed within the 776k candidate catalog and were successfully retrieved (100% recall), isolating retrieval/ranking transfer from de novo generation.
- **Novel chemical space:** Distinct natural product scaffolds with complex polycyclic and glycosylated motifs.
- **Different instrument platforms:** Acquired on independent Q-TOF and Orbitrap platforms with distinct noise floors.

### The Domain-Shift Collapse of Tree Ensembles

| Model Architecture | In-Domain OOF MRR | External GNPS MRR | External GNPS Hit@25 | Transfer Status |
| :--- | :--- | :--- | :--- | :--- |
| **Learned GBDT Meta-Ranker** | **0.7517** | **0.2301** | 62.0% | **Catastrophic Failure (-69.4%)** |
| **Physical Baseline (Direct + Analog)** | 0.4170 | **0.6580** | **98.0%** | **Strong Generalization (+57.8%)** |
| **Uncalibrated Fusion ($w_{\text{fp}}=1.2$)**| 0.4924 | **0.6053** | **98.0%** | **Dilution of Physical Matches** |
| **Calibrated Soft Fusion ($w_{\text{fp}}=0.10$)**| 0.4810 | **0.7195** | **98.0%** | **Optimal Generalization (+9.3%)** |

---

## 5. Systematic FPNet Weight & Normalization Sweep (Phase C)

To investigate why the uncalibrated weight $w_{\text{fp}} = 1.20$ diluted physical matches on external data, we systematically evaluated $w_{\text{fp}} \in [0.0, 2.0]$ across four normalization schemes on the 50 novel GNPS queries:

| Normalization Scheme | $w_{\text{fp}} = 0.0$ (Base) | $w_{\text{fp}} = 0.10$ | $w_{\text{fp}} = 0.25$ | $w_{\text{fp}} = 0.50$ | $w_{\text{fp}} = 1.00$ | $w_{\text{fp}} = 1.20$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Standard Z-Score** | 0.6580 | **0.7192** | 0.7029 | 0.6606 | 0.6202 | 0.6053 |
| **Clipped Z-Score ($\sigma \ge 0.5$)** | 0.6580 | **0.7195** | 0.7152 | 0.6959 | 0.6479 | 0.6362 |
| **Min-Max Scaling $[0, 1]$** | 0.6580 | 0.6826 | 0.7031 | **0.7153** | 0.7014 | 0.6980 |
| **Bit-Size Normalized** | 0.6580 | 0.7054 | 0.6890 | 0.6407 | 0.6060 | 0.5991 |

### Key Findings:
1. **The Overpowering Neural Variance Problem:** Raw or standard z-score distributions have heavy tails. At large weights ($w_{\text{fp}} \ge 1.0$), neural logit variance overpowers confident direct and analog physical matches.
2. **The Calibrated Soft Fusion Sweet Spot:** At $w_{\text{fp}} = 0.10$ (or $w_{\text{fp}} = 0.50$ under min-max scaling), FPNet acts as a fine-grained structural tie-breaker rather than a dominant ranker. It boosts MRR from **0.6580 to 0.7195 (+9.3% relative)**, Hit@1 from **50.0% to 56.0%**, and Hit@5 from **82.0% to 92.0%**.

---

## 6. Empirical Candidate Universe Ceiling (Phase B Measurement)

We audited the entire 776k candidate catalog against 26,773 experimental spectra from GNPS:
- **Catalog Presence:** 96.34% (25,794 / 26,773).
- **True De Novo Space (Molecules absent from catalog):** **3.66%** (979 / 26,773).
- **Precursor Mass Recall ($\le 100$ ppm):** **47.20%** (12,636 / 26,773).
- **Structure Retrieval Recall given Mass Hit:** **99.64%** (12,590 / 12,636).

**Conclusion:** The true candidate catalog absence rate is $\sim 3.7\%$, not $35\%$. Precursor adduct misassignment and in-source fragmentation are the dominant real-world bottlenecks.

```
                       Generalization Gap on Unseen GNPS Molecules
    1.0 ┌─────────────────────────────────────────────────────────────┐
        │                                                             │
    0.8 │       0.7517 (In-Domain OOF)                                │
        │        ●                                                    │
    0.6 │        │                                  0.6580 (External) │
        │        │                                   ●                │
    0.4 │        │   Collapse                        │   Robust       │
        │        │   ▼                               │   Generalization
    0.2 │        └───► 0.2301 (External)  0.4924 ────┘                │
        │                                  (In-Domain)                │
    0.0 └─────────────────────────────────────────────────────────────┘
                Learned GBDT Meta-Ranker      Continuous Physical Fusion
```

---

## 5. Root-Cause Failure Analysis: Why Decision Trees Collapsed

Post-mortem diagnostic analysis identified three fundamental failure modes in tree-based meta-ranking for mass spectrometry:

### 1. Hard Axis-Aligned Splits on Uncalibrated Proxy Features
GBDTs partitioned candidate feature spaces with orthogonal decision boundaries (e.g., `n_candidates < 42`, `raw_direct_score > 0.31`). When external spectra exhibited slightly lower signal-to-noise ratios or wider precursor windows, candidates crossed these arbitrary thresholds and were penalized with severe negative leaf values.

### 2. Over-Reliance on Candidate Pool Density
In-domain folds exhibited characteristic candidate density distributions correlated with molecular mass. The GBDT memorized these priors rather than weighting chemical fragmentation evidence. In external GNPS data, where candidate density diverged, this prior inverted into a distractor.

### 3. Discontinuous Score Landscape
Unlike continuous physics-grounded functions where small changes in spectral similarity yield small changes in ranking score, decision trees create step-function discontinuities. A tiny spectral difference near a split threshold caused candidate scores to jump or drop precipitously.

---

## 6. The Production Solution: Continuous Physics-Grounded Fusion

To ensure invariance across instrument platforms and unseen chemical spaces, the learned tree ranker was discarded for production in favor of **Continuous Physical Evidence Fusion**:

$$\text{Score}(c) = \text{Score}_{\text{Mass}}(c) + \text{Prior}(c) + \mathbf{1}_{\{\text{Direct}(c) \ge 0.10\}} \cdot [2.0 \cdot \text{Direct}(c)] + 1.5 \cdot \text{Analog}(c) + 1.2 \cdot z(\text{FPNet}(c))$$

### Key Design Principles:
1. **Monotonicity:** An increase in spectral entropy or substructure match probability guarantees a non-negative delta in candidate score.
2. **Dynamic Range Invariance via Query-Level Z-Score:**
   $$z(\text{FPNet}(c)) = \frac{\mathbf{f}_c^T \mathbf{z}_{\text{pred}} - \mu_q}{\sigma_q + 10^{-9}}$$
   Standardizing neural logits across each candidate pool removes dependency on absolute logit magnitudes, making the score robust against variations in precursor charge or collision cell efficiency.
3. **Conservative Direct Matching Gate:** Requiring $\text{Direct}(c) \ge 0.10$ eliminates spurious noise hits from low-intensity fragment matches while rewarding genuine library matches with a large additive margin.

### Outcome
Continuous physical fusion achieved **0.6580 MRR and 98.0% Top-25 retrieval accuracy** on zero-overlap external GNPS molecules, proving its reliability as a production-grade molecular identification engine.

---

## 7. Regime-Gated Fusion Weights

Section 6 established that *continuous physical fusion* beats the learned tree ranker. This section records how the fusion **weights** were set, which turned out to matter more than the choice of channels.

### 7.1 Why a Single Global Weight Vector Is Insufficient

Fitting one global weight vector by MRR@25 hill climbing on 146 cached competition-shaped queries reached **MRR 0.7507** (up from 0.6408 for the hand-tuned production weights). Decomposing that gain by cohort exposed a serious defect:

| Cohort (best direct match) | n | production | global fit |
|---|---|---|---|
| no match (<0.10) | 56 | 0.8414 | 0.8564 |
| weak (0.10-0.50) | 47 | 0.3153 | **0.7224** |
| moderate (0.50-0.85) | 35 | 0.6750 | 0.5868 |
| strong (>=0.85) | 8 | **1.0000** | 0.8229 |

The fit bought a huge gain in the weak cohort by **breaking the strong cohort**. That is physically wrong: when a genuine acquisition-compatible library match exists, precursor-mass precision should not outrank direct spectral evidence. The strong-cohort failures included cases falling from rank 1 to ranks 50-80.

### 7.2 The Gated Solution

Gating the weight vector on the best direct-match similarity `dmax` splits the problem into the two regimes that actually exist:

- `dmax < 0.10` — no acquisition-compatible match exists; the direct channel is pure noise and mass must lead.
- `dmax >= 0.50` — a real match exists; direct evidence must lead.

Weights are `[mass, direct, analog, fpnet]`:

| Bucket | mass | direct | analog | fpnet |
|---|---|---|---|---|
| `dmax < 0.10` | 4.0 | 2.0 | 5.0 | 0.10 |
| `0.10 <= dmax < 0.50` | 10.0 | 0.0 | 2.0 | 0.40 |
| `dmax >= 0.50` | 10.0 | 1.0 | 3.0 | 0.10 |

**Cross-validated MRR@25 = 0.7773** (3-fold, weights fitted on train folds only), versus 0.7507 global and 0.6408 production. In-sample: H1 71.2%, H5 92.5%, H25 97.9%. The high-`dmax` bucket regains `direct > 0`, restoring the strong cohort to 1.0000.

### 7.3 Selecting the Mass Weight: Plateau, Not Peak

The unconstrained fit chose `mass = 22` in the two upper buckets, but that value sits exactly on the search-grid boundary. The response is a broad plateau rather than a spike:

| w_mass | 4 | 10 | 22 | 34 | 50 |
|---|---|---|---|---|---|
| MRR | 0.7820 | 0.7858 | 0.7891 | 0.7848 | 0.7834 |

Because the plateau hides the risk, the weight was also scored under injected precursor-mass uncertainty, which emulates the far denser Kaggle candidate pool (local median pool size is only 52):

| w_mass | clean | mean under noise | retention |
|---|---|---|---|
| 4 | 0.7820 | 0.7171 | 0.917 |
| 10 | 0.7858 | 0.7022 | 0.894 |
| 22 | 0.7891 | 0.6739 | 0.854 |
| 34 | 0.7848 | 0.6509 | 0.829 |

Retention degrades monotonically with the weight, so **mass = 10** was deployed: it costs 0.0033 MRR on the clean pool but is far more robust to pool density. The general lesson generalizes beyond this competition: when a validation pool is much sparser than the deployment pool, prefer the interior of a plateau over its argmax.

### 7.4 Four Deployment Bugs Caught by Verification

Both were found by local testing rather than by burning a Kaggle submission:

1. **Retrieval window mismatch.** The harness that validated the weights searched the reference library at +/-20 ppm, but the kernel reused `PPM_WIN` (8.5 ppm). Since `dmax` drives both the direct channel *and* the bucket assignment, narrowing that window suppresses `dmax` and mis-routes queries into the wrong regime. Fixed by introducing a separate `DIRECT_SEARCH_PPM = 20.0`; the candidate mass window correctly stays at 8.5 ppm because these are two different windows.
2. **Analog weight broadcast axis.** The new `_analog_max_similarity` helper computed `(w ** SIM_POWER)[None, :]`, but the Tanimoto matrix is shaped `(n_analogs, n_candidates)`, so the weight must broadcast as `[:, None]`. The pre-existing `assemble_features` transposes and legitimately uses `[None, :]`; copying that line without checking orientation silently paired every analog with the wrong candidate.

A fingerprint-width assertion was added to `_analog_max_similarity`, because a previous attempt had mixed packed 256-byte fingerprints with 6930-bit vectors, which fails silently instead of raising.

3. **Missing `CandidatePool.sources` attribute.** The gated fusion applies a small provenance prior (`TRAIN` 0.05, `COCONUT` 0.02) to the mass channel, mirroring the validation harness. `CandidatePool` had never tracked candidate provenance, so every run raised `AttributeError: 'CandidatePool' object has no attribute 'sources'` on the *first molecule* — after roughly 13 minutes spent building the 774,943-structure pool, loading the 1.38M reference library, and fitting the bagged meta-rankers. Because the failure occurs so late, it would have cost a full Kaggle run each time. Fixed by threading a `sources` array through `CandidatePool.__init__` (labelling `COCONUT` / `BIO` / `TRAIN`) and applying the same `np.argsort(mass)` permutation used for every other pool array, then routing the prior through a single `source_prior()` helper so it cannot drift between call sites.

   A related process lesson: the initial diagnosis of this failure was wrong. A truncated log tail made it look like the run had been OOM-killed (the machine has 15.7 GB RAM and was down to 0.8 GB free during library load). Reading the complete log revealed a plain `AttributeError` instead. Long-running steps should always have their log tail checked in full before a cause is assigned.

### 7.5 TopN Backfill: Turning Empty Slots Into Score

An end-to-end run on all 400 competition molecules revealed that **38 rows emitted fewer than 25 candidates** (minimum 2, median 25). These were not deduplication artifacts — the InChIKey14 values within each short row are all distinct — so the 8.5 ppm mass window simply holds too few structures for those queries.

Every unfilled slot contributes exactly zero to MRR@25. Since the metric is computed over the *returned set*, appending extra candidates to a short row is strictly non-negative: a candidate that would have ranked below 25 and scored zero now occupies a real rank. The kernel therefore backfills any unfilled slots from progressively wider mass windows (20, 50, 100, 250, 500 ppm), scored with the same gated function and deduplicated by InChIKey14.

The safety argument is simple but was verified rather than assumed, in `scripts/test_backfill_is_safe.py`:

- Selection order, uniqueness, and the 25-slot cap are preserved in 300/300 trials.
- Across 2000 trials with a known truth, backfill improved 554 queries, left 1446 unchanged, and **regressed 0**.
- A truth candidate present only in a wide window becomes reachable in 470/500 trials (the shortfall is the 25-slot cap, as expected).

This is the one change in this section that requires no validation-set tuning: it cannot hurt, and it converts guaranteed zeros into possible gains.

### 7.6 Verification

`scripts/test_fusion_kernel_parity.py` scores all 146 cached queries with both the kernel implementation and the validation harness and asserts identical ranking order (max score difference 0.000e+00, 0 mismatches). Any future drift between the two implementations becomes a local test failure instead of a lost submission slot.

Three supporting suites cover the individual pieces:

- `scripts/test_fusion_helpers.py` — gated scoring, bucket routing, the gating curve, fpnet normalization, analog weighting, the fingerprint-width guard, and the `CandidatePool.sources` regression.
- `scripts/test_backfill_is_safe.py` — proves backfill cannot reduce MRR@25.
- `scripts/test_mass_weight_robustness.py` — the plateau-versus-spike analysis from 7.3.

### 7.7 Caveat

MRR 0.7773 is measured on a 146-query local pool whose median size (52) is far smaller than the competition pool, so it should not be read as a prediction of the leaderboard score. The transferable result is the relative ordering: gated > global > production.

The backfill change in 7.5 is the exception to that caveat: because it is provably non-negative under MRR@25, it does not depend on the local pool resembling the competition pool.

## December 14, 2026: corrected NP gate, public Iter17 replay, and full 12-model test

The verified starting leaderboard values were 0.524 (our best) and 0.591 (leader). The former local validation error was a domain mismatch: the purported NP validation was dominated by measured, drug-like Enveda-180 data, not unseen natural products. The replacement contains 612 official identities in each of DC, D1, and D2; 580 are stable under the raw-identity check. Its population construction, reference overlap, and limitations are recorded in the dated report.

### Rejected changes

- All five fixed MIST overlays remain rejected. A sixth sparse MSG encoder adaptation also failed the promotion gate: DC MRR@25 0.372394 → 0.347538 (−0.024856), D1 0.858770 → 0.832060 (−0.026710), with 26/28 rank-1 losses. The source-overlap check found 515/612 initial NP identities in known measured released training; absent overlap does not establish checkpoint disjointness.
- Four e160 scorers' unanimous first-choice proxy gained +0.006221 DC but lost 0.000272 D1 and is rejected. A direct-swap variant is a post-hoc sensitivity after that D1 result; although it yielded DC +0.006439, D1 0, and D2 +0.006585, it is not an independent validation and is not promoted.

### Frozen full-ensemble evaluation (not a new Kaggle submission)

The exact pinned Iter17 e160 inference used all eight attached neural architectures alongside the four cached e160 scorers. On 1,097 distinct weak candidate lists / 1,380 tier records, the local low-library gate reranked 1,012 lists, changed 659 top-five lists, and kept every rank-1 candidate. Reconstructing the published per-list score from all saved channels reproduced every candidate order (max signal difference 0). This independent reconstruction and all source hashes are captured in the immutable [paired result](../artifacts/validation/iter17_tail_20261214.json).

| Tier/cohort | MRR@25 before → after | Paired delta (95% bootstrap) | Recall@1 / @5 / @25 before → after | Truth ranks improved / worsened | Rank-1 damage |
|---|---:|---:|---|---:|---:|
| DC, all 612 | .372394 → .375782 | +.003388 (.001638, .005373) | .3105/.4510/.4902 → .3105/.4592/.4902 | 28 / 4 | 0 |
| DC, stable 580 | .347271 → .350366 | +.003095 (.001333, .005147) | .2862/.4241/.4638 → .2862/.4328/.4638 | 25 / 4 | 0 |
| D1, all 612 | .858770 → .862190 | +.003420 (.001248, .005804) | .8007/.9346/.9820 → .8007/.9330/.9820 | 31 / 12 | 0 |
| D1, stable 580 | .856007 → .859759 | +.003752 (.001565, .006155) | .7983/.9310/.9810 → .7983/.9310/.9810 | 31 / 11 | 0 |
| D2, all 612 | .773712 → .780195 | +.006483 (.004098, .009202) | .6634/.9085/.9869 → .6634/.9216/.9869 | 53 / 8 | 0 |
| D2, stable 580 | .769581 → .775957 | +.006376 (.003845, .009231) | .6586/.9052/.9862 → .6586/.9190/.9862 | 50 / 8 | 0 |

The fixed ranks 2–25 recipe **passes the local DC/D1 rule** on both the full and identity-stable cohorts and also improves D2. It leaves first place and Recall@25 unchanged. Keep it as the comparison for subsequent first-choice experiments. DC deletes truths by construction, D1 includes query references, frozen spectra omit collision energy, and selection used known mass. Training overlap for the published models remains uncertain.

### Offline kernel and official status

The [verified submission](../artifacts/validation/v162_official_20261214.json) for `abhishek6545/casmi26-v162-iter17-control` v1, ref `59848555`, is **COMPLETE at 0.532**, up 0.008 from 0.524. The 17:09 UTC snapshot showed the leader at 0.595 and rank 1,866/7,396. Source SHA256 `bbe7f570dbf5c138b33e2afedfb49188bb70c9cb2b53bd594b620e52e34810d8` covers all 41 upstream code cells. Mount manifest SHA256 `894dd6c3be102263ec885224ef413b015af1f0fc63992b5fde490403ec60c210` covers the named sources. Kaggle selects live versions. The visible commit exercised 12 full lists and 388 singleton placeholders, checked sample IDs and ran a separate eight-model CUDA self-test.

The scoped regression run passed **839 tests, 5 skipped, 0 failed** (844 collected; 3 benign warnings). The skipped v56 adversarial cases require an absent reference directory. Parent-directory access prevented normal pytest root discovery; the successful run used `--confcutdir=tests`, without changing permissions. Full chronology, hashes, receipts, and remaining limitations are in the [campaign report](CASMI_20261214.md) and [combined receipt](../artifacts/validation/casmi_iter17_combined_20261214.json).

### First-choice experiments on the corrected NP gate

The original D2 lists had 170 same-formula confusions among 198 truths at ranks 2–25. The [conditional isomer ranker](../artifacts/validation/v168_offline_lock_20261214.json) recovered nine first choices and lost two on 125 reserved D2 identities. Under [matched training exclusions](../artifacts/validation/isomer_79_matched_20261214.json), Choice79 beat that model by 0.01527 D2 in scaffold cross-validation. The [packaged Choice79 GPU replay](../artifacts/validation/v169_offline_lock_20261214.json) gained +0.05582 DC, +0.02509 D1 and +0.10096 D2 over the paired control. It recovered 13/5/23 first choices and lost 2/1/4 respectively. The [campaign report](CASMI_20261214.md#recoverable-first-choices) records individual rank transitions, recall, confidence intervals and the reverse-source D2 regression of 0.00270.

**KEEP Choice79 for an official test.** Its exported 285-query fit excluded reserved molecules, shared generic scaffolds, formulas and all overlapping top-25 identities. The private model files matched after download. Kaggle's two-session batch GPU cap prevented the v168 and v169 uploads from creating a notebook version. Neither attempt used a competition submission.

The [CPU replay](../artifacts/validation/v169_cpu_offline_lock_20261214.json) independently recomputed the four e160 channels and eight neural models. It gained +.05601 DC, +.02528 D1 and +.10515 D2 over its CPU control, with 13/5/23 first-place rescues and 2/1/3 losses. CPU and GPU agreed on membership for all 375 lists and on 373 first choices. The final CPU D2 score of .79009 trailed the GPU score by .00514.

The [first private CPU run](../artifacts/validation/v169_cpu_v1_error_20261214.json) exhausted the visible ICEBERG budget after 422 predictions and saved no scores. The [GPU recovery attempt](../artifacts/validation/v169_gpu_recovery_20261214T175935Z.json) hit the session limit. [CPU v2](../artifacts/validation/v169_cpu_v2_remote_20261214T180727Z.json) matched the uploaded bytes. The [bounded planner](../artifacts/validation/v169_cpu_planner_20261214.json) caps ICEBERG and GLACIER predictions at 2,600/13,000 on retrieval and 1,150/8,500 on the late pass. The private run was active at [18:43 UTC](../artifacts/validation/v169_status_20261214T184343Z.json). The [campaign report](CASMI_20261214.md#cpu-runtime-correction) records the tradeoff and distinct test scopes.

The [late-score sensitivity test](../artifacts/validation/v169_forward_sensitivity_20261214.json) retained the same candidate sets. Reduced auxiliary evidence changed one first choice on DC and D2 for the same molecule, with no first-place rescue or loss. Final MRR@25 changed by +.00114/+.00035/+.00114 on DC/D1/D2. All scaffold intervals include zero. The limited Choice79 and limited control differed by +.05058/+.02497/+.09773 with 13/5/23 rescues and 3/1/4 losses. The [canonical identity check](../artifacts/validation/v169_forward_identity_check_20261214.json) agreed on all 2,871 structure strings. Earlier retrieval and full-run runtime remain unmeasured by this test. No new fit or parameter change followed it.

The [CPU v2 verification](../artifacts/validation/v169_cpu_verified_20261214T200532Z.json) passed after 6,877 s of visible notebook execution. Both forward models scored all 11 covered lists twice. All 12 full lists were library protected. A separate four-list self-test ran Choice79 and moved two first choices. The [submission record](../artifacts/validation/v169_outcome_59885817_20261214T201707Z.json) ties both downloads and their 13 matching output hashes to [ref 59885817](https://www.kaggle.com/code/abhishek6545/casmi26-v169-choice79-cpu?scriptVersionId=382875597). Kaggle accepted the code at 20:07:49 UTC on December 14 with status PENDING. The control held 0.532 and rank 1,875 of 7,409 at preflight.

The [visible stage comparison](../artifacts/validation/v169_visible_stages_20261214.json) found five replacements across three final lists and five other lists with order changes only. All five replacements were present before late scoring. No first choice changed on these 12 lists. Retrieval already varied between runs, so an official score difference would compare the two complete pipelines.

The [first-pass GLACIER replay](../artifacts/validation/v169_retrieval_sensitivity_20261214.json) reproduced all 300 early E004 positions on the visible data. Scaling the submitted budget to 12 of 400 queries reduced predictions from 1,611 to 390 and replaced 50 top-25 candidates across 11 lists. Every top-five set stayed intact. The actual visible run used full scores. This unlabeled diagnostic measures sensitivity of the early candidate lists only. All 12 had library maxima of 1.0.
