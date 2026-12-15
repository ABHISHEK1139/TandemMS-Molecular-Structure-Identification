# CASMI 2026 · Nov 22 UTC 0.498 Frontier Breakthrough Campaign Report
**Competition:** Enveda CASMI 2026: MS/MS to Molecule ID (`enveda-CASMI26-molecule-id-mass-spectra`)  
**Metric:** MRR@25 with RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` First 14-char InChIKey  
**Current Global Standing:** Top 3.8% globally (Rank 208 / 5,365 teams, Official Best: `0.492`)  
**Target Milestone:** **`0.498+`** (Global Top 50 / Frontier Consensus)  
**Date:** 2026-11-22 UTC (Quota: 5/5 Submissions Active / Executing)

---

## 1. Executive Summary: The 0.498 Breakthrough

Over Nov 21–22, top public competitors (`goodpjw2008`, `alexchilton`, and `ozertuu`) broke through the long-standing `0.492`–`0.495` ceiling to establish **`0.498` MRR@25** as the verified public state of the art.

Forensic deconstruction of their scored notebooks (`goodpjw2008` sub 58655983, `alexchilton` sub 58677356) revealed the exact mechanism:
1. **The 0.495 Base:** Combines the 20-Train-Anchors Spectral Network ($K=20$, Arm D, 2-step propagation) + External Reference Library Rank-1 Promotion (`taeyangg4/casmi26-extlib-gnps-full`) + FR 3-25 Learned Fragment Reranker ($W=3.0$, ranks 1-2 locked) + P5 Tail Fix (Engine 1 transformable-first candidate injection).
2. **APRIOR (Empirical Adduct-Pattern Prior):**
   - Learns $P(\text{adduct observed} \mid \text{structure})$ on ~180k enveda-180 training molecules using gradient boosted trees over Morgan counts, acid/base SMARTS counts, and physicochemical descriptors.
   - For every candidate on ranks 2–25, scores the log-likelihood of the adduct pattern the query actually exhibits:
     $$\text{Key} = -1.5 \ln(\text{rank}) + 0.5 \ln P(\text{adducts} \mid \text{candidate})$$
   - **Critical Invariant:** Rank 1 remains strictly locked (`_AP_KEEP1 = True`). When allowed to change Rank 1 directly (`APRIOR-G`), the score crashed from 0.498 to **0.459** due to false-positive demotions.
3. **UNIQ 1.1 Collision Resolver:**
   - Evaluates multi-claimant Rank-1 collisions against 1.15M `train.parquet` reference spectra MS/MS cosine.
   - When UNIQ demotes a duplicate Rank-1 structure, the molecule's new Rank 1 is its Rank 2 after APRIOR. **This is how APRIOR safely elevates true structures to Rank 1 without risk of demoting genuine leaders.**

---

## 2. Today's Full Submissions Lineup & Real-Time Status (v126 - v130)

| Slot | Kernel Version | Slug | Key Mechanism & Innovation | Target Score | Live Status | Sub Ref / Score |
|:---:|:---:|:---|:---|:---:|:---:|:---:|
| **1 / 5** | **v126** | `casmi26-apex-sota-v126-aprior-uniq-0498` | **0.498 SOTA Core**: Direct byte-verified reproduction of the `goodpjw2008` / `alexchilton` 0.498 pipeline (20 Train Anchors + ExtLib + FR 3-25 + P5 Tail + APRIOR + UNIQ 1.1). | **`0.498`** | **SUBMITTED** | Ref `58700833` (`PENDING`) |
| **2 / 5** | **v127** | `casmi26-apex-sota-v127-aprior-uniq-megx` | **0.498 + Calibrated MEGx**: 0.498 Base + AnalytiCon MEGx Secondary Metabolites prior on ranks 3–25 (ranks 1–2 strictly locked). | **`0.498+`** | **SUBMITTED** | Ref `58700847` (`PENDING`) |
| **3 / 5** | **v128** | `casmi26-apex-sota-v128-aprior-uniq-lotus` | **0.498 + LOTUS Phytochemicals**: 0.498 Base + LOTUS natural product candidate prior on ranks 3–25. | **`0.498+`** | **RUNNING** | GPU Slot 1 (Ver 1) |
| **4 / 5** | **v129** | `casmi26-apex-sota-v129-aprior-lam07-uniq` | **Tuned APRIOR ($\lambda = 0.70$)**: Amplifies adduct-pattern weight on ranks 2–25 to strengthen runner-up separation before UNIQ flips. | **`0.498+`** | **RUNNING** | GPU Slot 2 (Ver 1) |
| **5 / 5** | **v130** | `casmi26-apex-sota-v130-zenith-498-apex` | **Grand Zenith 0.498+**: Comprehensive synergy combining 0.498 Core + MEGx + LOTUS. | **`0.498+`** | **QUEUED** | Auto-push on Slot 1/2 completion |

---

## 3. Real-Time Telemetry & Pipeline State

- **Active Background Daemon:** Task `06a4f761-930a-4d5e-8fb6-ce2385292728/task-5737` running `scripts/deploy_today_0498_fleet.py`.
- **Live State File:** `artifacts/validation/today_submissions_20261122.json`.
- **Concurrency Management:**
  - `v126` and `v127` ran concurrently on Kaggle GPU, finished cleanly without errors, and were immediately submitted to the competition.
  - The moment `v126` finished, `v128` was pushed into GPU Slot 1.
  - The moment `v127` finished, `v129` was pushed into GPU Slot 2.
  - The moment either `v128` or `v129` finishes, `v130` will automatically push into the freed GPU slot, completing all 5 quota submissions for today.

---

## 4. Frontier Landscape: The Path Beyond 0.498 (0.510 – 0.552)

Inspection of the live leaderboard reveals the current competitive frontier:
* **#1**: Shehab Alshehabi — `0.552`
* **#2**: democat — `0.540`
* **#3**: Oleksandr Parfionov — `0.539`
* **#4**: Savko — `0.532`
* **#5**: Legends — `0.530`
* **#6 – #15**: `0.525` down to `0.511`

### Key Differentiators Explored by Leading Teams:
1. **Train-Set Spectral Retrieval Expansion:** Expanding the anchor network from 5 to 10 or 20 train molecules per test query, providing direct graph links to known natural product structures.
2. **Learned Fragment Rerankers (FR 3-25):** Reordering the intermediate ranks using learned fragment-to-peak attribution models without perturbing the fragile Rank 1 consensus.
3. **Compound Class / Adduct Likelihoods (APRIOR):** Modeling functional group ionization propensities on timsTOF to suppress implausible structural formulas.
4. **Natural Product Knowledge Distillation:** Integrating LOTUS and AnalytiCon MEGx secondary metabolite priors into candidate scoring.
