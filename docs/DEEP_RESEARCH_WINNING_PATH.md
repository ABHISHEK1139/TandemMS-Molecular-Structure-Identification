# CASMI 2026 — Deep Research: the Winning Path

> **2026-12-12 correction:** This is a historical hypothesis document. Its leader score, public-method ceiling, Class-2 inference from weak-library scores, and older FRIGID/GEMS comparisons are not current evidence. The live leader is 0.591; our verified best remains 0.524. The weak MIST cohort is 1,231/1,232 enveda-180, and the cached “NP” holdout has no pure NP-source queries. FRIGID retracted older encoders/results because synthetic molecules were selected using test formulas. Use [the primary-source update](CASMI_EXTERNAL_RESEARCH_20261212.md) and the fresh paired NP experiment for decisions. No model tested here has demonstrated 0.60 on Kaggle.

**Compiled:** 2026-12-09 · **Deadline:** 2026-12-14 23:59 (5 days) · **Prize:** $50,000, 1st = $16,000

---

## 0. Executive summary

Our score is **0.524** (rank 568 of 6,996; the `competitions list` endpoint reports userRank 1826, which is stale).
The leader is **0.575**. The public frontier is saturated at **0.524–0.526**.

The gap is **not** data, **not** candidate coverage, and **not** ranking heuristics. It is
**top-1 discrimination between same-formula isomers on library-unmatched natural products**.

Three independent lines of evidence converge on this:

1. Our own non-circular coverage audit: **93.94%** of true structures are already inside the
   candidate pool; only **3.9%** of errors are "structure absent from every catalogue".
2. The harmonic mean rank of the correct structure among covered queries is **~1.965** —
   the truth sits at rank 2, not rank 30. There is nothing to recover by widening the window.
3. The competition's own error taxonomy: **65% of audited errors are constitutional/regio
   isomers**, and the single largest failure mode (33%) is a decoy with a *mid-strength* library
   hit (d_max 0.30–0.81) displacing a truth with none.

**Therefore the only route to 0.575 is a better spectrum→structure discriminator, not another
reranker.** Everything below is an assessment of which discriminator is both strongest and
legally usable inside this competition.

---

## 1. The arithmetic — what "+0.05" actually means

From `docs/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md` (measured on 1,154,969 timsTOF spectra):

| Quantity | Value |
|---|---|
| Test cohort Class-1 (d_max ≥ 0.90, library match exists) | ~16% |
| Class-1 MRR (already saturated) | 0.940 |
| Class-1 contribution to global score | 0.1504 |
| **Class-1 maximum remaining headroom** | **+0.0096** |
| Test cohort Class-2 (d_max < 0.90, no usable library match) | ~84% |
| Class-2 MRR at our 0.524 | ≈ (0.524 − 0.1504)/0.84 ≈ **0.445** |
| Class-2 MRR needed for 0.575 | ≈ (0.575 − 0.1504)/0.84 ≈ **0.506** |

Translated into molecules on the 400-molecule test set:

- moving one molecule from rank 2 → rank 1 gains 0.5/400 = **+0.00125** MRR
- moving one from rank 3 → rank 1 gains 0.667/400 = **+0.00167** MRR
- **+0.051 therefore requires ≈ 30–40 molecules promoted from rank 2/3 to rank 1**

All 30–40 must come from Class-2. **Any change that touches Class-1 rank 1 is pure downside** —
this is exactly how v31 lost −0.052 by letting neural residuals displace authentic library matches.

**Design constraint that follows:** the new discriminator must be **gated on d_max < 0.90** so
that Class-1 rank-1 is bit-for-bit untouched.

---

## 2. State of the art, with numbers

### 2.1 De-novo / search-based (library-free)

| Method | Benchmark | Hit@1 | Hit@10 | Notes |
|---|---|---|---|---|
| **GEMS** (arXiv 2610.23617) | NPLIB1 (803 spectra) | **29.64%** | **50.81%** | learned 2-switch bond-edit search over isomer graph |
| GEMS | MassSpecGym (17,556) | 30.22% | 41.33% | |
| FRIGID | NPLIB1 | 25.03% | 33.37% | strongest prior baseline |
| GEMS (oracle fingerprint ranking, diagnostic only) | NPLIB1 | **56.66%** | — | upper bound if fingerprints were perfect |

**The critical reading of that last row:** ranking by *true* fingerprints would give 56.7% Hit@1,
but the best real system achieves 29.6%. The bottleneck is **spectrum → fingerprint prediction
quality**, not the ranking step. Any effort spent on cleverer ranking over a weak fingerprint
predictor is misallocated.

GEMS also reports **+2.24 Hit@1** (NPLIB1) from using ICEBERG to rerank only the top-10 — a small
but real gain, and it confirms simulated spectra help at the margin but are not the main lever.

**Availability:** GEMS code and checkpoints are **not released** ("upon publication").
Runtime is excellent (~3.3 min for 803 spectra), so if it were available it would be a strong fit.
It is not. **GEMS is not an option this week.**

### 2.2 Representation-learning route

"Separability Is Not Alignability" (arXiv 2610.37979, NeurIPS 2026 RPS workshop) audits the
foundation-model route on MassSpecGym with contamination-free encoders. Its headline finding:

> "What ultimately addresses data scarcity is not architectural: **simulated spectra surpass
> frozen geometry**."

They pretrain on spectra of **5.9 M leakage-audited molecules simulated by GLACIER and FraGNNet**,
then fine-tune on 25 k measured spectra. This is the strongest published evidence that
**GLACIER-simulated pretraining** is the highest-yield use of the data we already have.

### 2.3 Fingerprint-prediction + candidate ranking (the classical route)

| Tool | Status | Licence / compliance | Fit |
|---|---|---|---|
| **CSI:FingerID / SIRIUS 5** | mature, widely used | ⚠️ trained with NIST-derived data historically → **compliance risk** under the host's NIST ban | high accuracy, legal risk |
| **MIST** (`mist_nplib1.pt`, samgoldman97/mist) | public weights + code | trained on CANOPUS/NPLIB1 (MassSpecGym lineage, NIST excluded); **participants list it as permitted** | **best legal option** |
| DreaMS, MS-GPT, WSP, FIORA | public | claimed permitted by participants | alternative embeddings |

MIST featurizes a spectrum as a **collection of chemical (sub)formulae + intensities** (a formula
transformer), not binned peaks, and outputs a **4096-bit Morgan fingerprint**. Inference is cheap.
This is the piece our pipeline lacks: it currently fuses spectral-similarity scorers and simulated
spectra, but does not predict a fingerprint and score candidates by fingerprint agreement.

---

## 3. Rules and compliance — the constraint most teams are ignoring

Official host ruling (discussion 750330, David Healey):

- **Non-commercial open licences (e.g. CC-BY-NC) are now PERMITTED.** The restriction was removed.
- **Proprietary / not-freely-available data is FORBIDDEN.**
- **NIST is explicitly banned — including derivatives and model weights.**
- The host **reserves the right to audit and remove** non-compliant solutions.

Consequences:

1. **CSI:FingerID/SIRIUS is a compliance risk**, because its training data includes NIST-derived
   spectra. This is precisely the subject of the live thread *"Provenance & Reproducibility of
   Widely-Used Third-Party Datasets (Potential Commercial / NIST Data Risk)"* (discussion 764288)
   and *"A shake-up, or not a shake-up"* (765419).
2. **MIST (`mist_nplib1.pt`) is the safest strong option**, and multiple teams already disclose it.
3. **ICEBERG 2.1 / GLACIER** are used by us and by the whole frontier; participants claim they were
   permitted by host ruling in discussion 761105 (not reproduced on the page we read). Our kernel
   sources them from public Kaggle datasets, which is the normal path.
4. **A leaderboard shake-up is plausible.** If NIST-derived assets are purged, scores across the
   top of the board will move. Our current stack is comparatively clean, which is a quiet advantage.

**Action item:** file our own External Data & Pretrained Model Disclosure before the deadline.
This is now a standing requirement — dozens of teams have posted one.

---

## 4. What the 0.575 teams most plausibly do differently

Ranked by evidence strength:

1. **A trained spectrum→fingerprint model used to rank same-formula candidates** (MIST/DreaMS-class),
   gated to Class-2. This is the only mechanism with a published accuracy profile (~30% Hit@1 on
   library-free natural products) that is large enough to explain +0.05.
2. **GLACIER-simulated pretraining on a large structure corpus** (5.9 M molecules), which the
   NeurIPS workshop paper shows beats frozen-embedding alignment.
3. **Structure-level search/refinement** (GEMS-style bond edits) — plausible for the very top, but
   the code is unreleased, so it would have to be reimplemented.

What they almost certainly do **not** do: more reranker stages, more score-fusion weights, or a
bigger candidate library. v157 proved the first is actively harmful (−0.016).

---

## 5. Recommended plan for the remaining 5 days

### Stage 1 — MIST fingerprint reranker (highest value, ~1 day)
- Download `mist_nplib1.pt` + code, run inference **locally** on the visible test spectra.
- For each molecule: predict 4096-bit Morgan fingerprint; take same-formula candidates from the
  existing pool; score each by Tanimoto / Bernoulli agreement with the predicted fingerprint.
- **Gate: only act when d_max < 0.90** (Class-2). Class-1 rank-1 untouched by construction.
- Measure locally with the **NP holdout (D-tiers)** — a *mechanism* question ("does fingerprint
  agreement put the truth at rank 1 more often?"), which the doctrine says transfers. Do **not**
  trust an ordering-only local delta.
- Success criterion before spending a submission: **≥ +0.02 MRR@25 on D2/D3** with Class-1 rank-1
  unchanged.

### Stage 2 — package and submit
- Upload weights as a private Kaggle dataset; add to kernel metadata.
- Insert one cell that runs after the existing pipeline and before STRAT; it may only **reorder
  within the same molecular formula** and only for gated molecules.
- Submit once. Compare against 0.524.

### Stage 3 — only if Stage 1 shows real signal
- Fine-tune MIST on `train.parquet` (3.0 GB, allowed) rather than using it zero-shot. The domain gap
  between CANOPUS drug-like data and timsTOF natural products is the main weakness.

### Explicitly rejected
- More frontier variants (≤0.002, noise).
- Widening the ICE/GL window beyond top-25 — the truth is at rank 2, not rank 30.
- Re-tuning fusion weights — saturated, and local CV is anti-predictive.

---

## 6. Honest risk assessment

| Risk | Severity | Mitigation |
|---|---|---|
| MIST is out-of-domain for timsTOF natural products; zero-shot fingerprint quality poor | **high** | measure on NP holdout first; fine-tune on `train.parquet` if needed |
| 5-day deadline, GPU queue 1–12 h per run | **high** | build and validate locally; submit once, not iteratively |
| Notebook is at the 1 MB source limit | medium | ship weights as a dataset, not inline |
| Compliance (NIST derivatives) | medium | use MIST, not CSI:FingerID; file disclosure |
| Local validation anti-predictive | medium | only accept *mechanism* measurements (recall/rank shifts), never ordering deltas |

**Realistic outcome:** Stage 1 is the only path with a chance of reaching 0.55+. Probability of
actually taking 1st place in 5 days is low — the top two teams have 369 and 400 submissions of
accumulated tuning plus, evidently, a working discriminator. A defensible target is **0.54–0.56
and a top-50 finish**, which would still be a large improvement on rank 568.

---

## 7. Sources

- `docs/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md` — Class-1/Class-2 decomposition, 93.94% coverage,
  harmonic-mean-rank arithmetic (internal, measured on 1,154,969 timsTOF spectra)
- arXiv 2610.23617 — GEMS, learned search over isomer graphs (NPLIB1 / MassSpecGym numbers)
- arXiv 2610.37979 — *Separability Is Not Alignability*, NeurIPS 2026 RPS workshop
- github.com/samgoldman97/mist — MIST weights and featurization (morgan4096 output)
- github.com/coleygroup/ms-pred — ICEBERG 2.1 pretrained weights
- Kaggle discussion 750330 — host ruling on external data / NIST ban
- Kaggle discussion 764288, 765419 — provenance and shake-up threads
- Kaggle leaderboard snapshot 2026-12-06 — top 0.575, 10 teams ≥ 0.55
