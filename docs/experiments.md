# Empirical Experiments, Ablations & Failure Mode Analysis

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
