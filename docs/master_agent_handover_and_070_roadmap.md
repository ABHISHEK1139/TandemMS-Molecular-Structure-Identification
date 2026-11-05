# CASMI 2026: Master Engineering Brief, Forensic Failure Analysis, & 0.70 MRR@25 Roadmap

**Document Type:** Master Agent Handover & Technical Specification  
**Author:** Antigravity AI Engineering Team (Google DeepMind Pair Programming)  
**Target Audience:** Advanced Autonomous AI Agents & Lead Researchers  
**Date:** November 1, 2026  
**Competition:** Enveda CASMI 2026 — Molecule ID From Mass Spectra (`enveda-CASMI26-molecule-id-mass-spectra`)  
**Current Baseline SOTA:** **`0.478 MRR@25`** (v55, Ref `57847184`)  
**In-Flight Submission:** **`v56`** (Ref `57860942`, Status: `SCORING`)  
**Frontier Target:** Top 10 Cutoff = **`0.486`**, Top 1 = **`0.521`** (*Savko*)  
**Long-Term Research Target (North Star):** **`0.700 MRR@25`**

---

## 1. Executive Summary & Project Brief

### 1.1 The Challenge
The CASMI 2026 competition requires predicting the 2D molecular structures of small molecules detected in complex natural product biological extracts using tandem mass spectrometry (MS/MS).
- **Test Set:** 400 natural product molecules collected on Bruker timsTOF mass spectrometers.
- **Metric:** **MRR@25** (Mean Reciprocal Rank over the top 25 candidate predictions per molecule).
  $$\text{MRR@25} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i} \quad (\text{with } \frac{1}{\text{rank}_i} = 0 \text{ if } \text{rank}_i > 25)$$
- **Scorer Identity:** Canonicalized using RDKit `2026.03.3`:
  $$\text{SMILES} \longrightarrow \text{TautomerEnumerator().Canonicalize()} \longrightarrow \text{InChIKey[:14]}$$
  Only the first 14 characters of the InChIKey (the skeletal/connectivity block, invariant to stereochemistry, tautomerism, and charge states) determine correctness.

### 1.2 Performance Trajectory & Standing
- Our team (`ABHISHEK KUMAR`, account `abhishek6545`) advanced from the legacy `0.314` baseline to `0.468` (v47) $\to$ `0.477` (v44) $\to$ **`0.478`** (v55, current official team record).
- Distance to Top 10 is currently only **`+0.006` to `+0.008`** (a net promotion of just 1 to 2 molecules to Rank 1).
- The leaderboard leader sits at **`0.521`** (Savko).
- The North Star target is **`0.700 MRR@25`**, which demands addressing the fundamental Class-2 natural product identification bottleneck rather than hyperparameter tuning.

---

## 2. Hard Invariants & Non-Negotiable Rules

Any successor agent modifying the pipeline **MUST** adhere to the following verified constraints:

1. **Working Python Environment:**
   - **Interpreter:** Must use `C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe` (Python 3.12 with NumPy 2.1.3, RDKit, PyTorch).
   - **DO NOT USE:** `C:\Users\ak612\AppData\Local\Programs\Python\Python312\python.exe` (this is a bare runtime lacking numpy/pytest; executing here will fail silently with `ModuleNotFoundError`).
2. **Kaggle Execution Constraints:**
   - Runs offline (`enable_internet: false`). RDKit is installed by globbing `/kaggle/input/**/rdkit-*.whl` (`2026.03.3`).
   - Standard GPU: Nvidia Tesla T4. Time budget: ~7.5 hours guard, but scoring runs take ~2.5–3 hours.
3. **Retrieval Geometry Is Frozen:**
   - 8.5 ppm precursor mass window / 30 ppm fallback / 20 ppm direct / $\pm 200$ Da analog window / $+1.4$ ppm offset.
   - Ground truth capture on timsTOF under 4.25 ppm half-width is **93.9%** (median 95 candidates/molecule). Narrowing the window drops coverage; expanding it floods distractors. Do not modify retrieval geometry.
4. **Single Source of Truth:**
   - The master kernel generator is `scripts/build_sota_submission_kernel.py` (or versioned builders `scripts/build_vNN_kernel.py`).
   - Edit the generator script, never the generated code inside `kaggle_submission_kernel/`.
5. **No Hallucinated Candidate Injection:**
   - Injecting unreferenced outside candidates into reserved slots degrades score (measured in v33/v35: $-0.061$). Candidates must be confined to the verified in-pool universe.

---

## 3. The Forensic Failure Registry (What Failed & Why)

Every negative result in this campaign was documented with mathematical and chemical post-mortems. Successor agents must review this registry before proposing modifications:

```mermaid
flowchart TD
    subgraph Failures ["Documented Failures & Rejections"]
        F1["v50 (0.473 vs 0.477): Unclamped Physical Margin 0.060<br/>Root Cause: Coarse bond cleavage promoted false fragments to Rank 1"]
        F2["v51 (0.476 vs 0.477): Heavy DocPrior w_pop=0.14<br/>Root Cause: Synthetic reagents outscored rare natural products"]
        F3["v53 (0.475 vs 0.477): Unconditional Analog Boost<br/>Root Cause: Low-similarity analogs (T < 0.70) injected decoy isomer bias"]
        F4["v54 (0.473 vs 0.477): Multi-eV Consensus >= 0.75<br/>Root Cause: Low vs high eV fragmentation variance caused rigid rejections"]
        F5["ICEBERG & GLACIER Re-ranking (Phase 4.2: Rejected)<br/>Root Cause: Accuracy on top confusions was ~25% (chance level)"]
        F6["BRICS De Novo Recombination (Phase 4.3: Rejected)<br/>Root Cause: Oracle reconstructability was 0/23 (0.0% ceiling)"]
        F7["v35 Slot-Reserved Tail Injection (0.253 vs 0.314)<br/>Root Cause: Dilution of high-probability candidate slots"]
        F8["v31 Posterior Residuals (0.262 vs 0.314)<br/>Root Cause: Scale-variant residuals disrupted calibrated logits"]
    end
```

### Detailed Breakdown of Critical Failures:

#### 1. Unclamped Physical Promotion (v50: Scored 0.473, Delta: -0.004)
- **Hypothesis:** Lowering the MetFrag physical promotion threshold from `margin >= 0.095` to `margin >= 0.060` would allow more in-silico fragmentation rescues into Rank 1.
- **Why It Failed:** Untrained in-silico bond cleavage (MetFrag-lite) counts heavy-atom fragment mass matches without bond dissociation energy (BDE) barriers or rearrangement penalties. For structural isomers sharing similar functional groups, false fragment matches occur frequently by chance. At margin 0.060, noisy physical contenders displaced true molecules from Rank 1, causing immediate LB regression.
- **Rule Established:** The conservative promotion clamp (`margin >= 0.095, oldmargin >= 0.028, votes >= 0.70, nmargin >= 0.23, supports >= 1`) is an **absolute invariant**.

#### 2. Documentation Prior Inversion (v51: Scored 0.476, Delta: -0.001)
- **Hypothesis:** Re-weighting ranks 2–25 using PubChem literature citation and patent counts (`w_pop = 0.14`) would downweight rare spurious chemical decoys.
- **Why It Failed:** In `pool_popularity.csv` (710,701 pool structures), general popularity `pop` reaches up to **23.65**, driven by commercial synthetic reagents, pharmaceutical standards, and industrial solvents. At `w_pop = 0.14`, a common chemical received up to $+0.165$ bonus—almost equal to the entire dynamic span from Rank 2 to Rank 25 ($0.164$). However, CASMI 2026 instances are **100% natural products** (secondary plant/fungal metabolites), which typically have very few literature citations (`pop` ~ 1.0–2.0). The heavy prior penalized true novel natural products while rewarding common synthetic reagents.
- **Rule Established:** Synthetic documentation prior must be tiny (`w_pop <= 0.03`), whereas natural product registry presence (`w_np` for COCONUT/LOTUS/NPAtlas) must be weighted significantly higher (`w_np >= 0.08`).

#### 3. Unconditional Analog Feature Propagation (v53: Scored 0.475, Delta: -0.002)
- **Hypothesis:** For queries without reference spectra (Class-2), boosting the analog channel across all unreferenced candidates would propagate donor structural knowledge.
- **Why It Failed:** Analog scoring peaks on near-duplicates of the donor analog. Unless the donor analog has very high structural similarity ($T_{\text{analog}} \ge 0.70$), analog propagation transfers structural bias toward distractors, flooding ranks 2–10 with irrelevant scaffolds.
- **Rule Established:** Analog guidance must be strictly gated by top analog similarity ($T_{\text{analog}} \ge 0.70$).

#### 4. Rigid Multi-Collision Energy Verification (v54: Scored 0.473, Delta: -0.004)
- **Hypothesis:** Requiring candidates to demonstrate consistent fragmentation agreement ($\ge 0.75$) across low (10 eV), medium (20 eV), and high (40 eV) collision slices would eliminate false positives.
- **Why It Failed:** At 10 eV, spectra are dominated by intact precursors with few fragments; at 40 eV, molecules undergo deep secondary fragmentation. Imposing a rigid 75% consensus threshold across wildly different fragmentation regimes rejected genuine candidates and triggered fallback to inferior orders.
- **Rule Established:** Hard multi-slice gating introduces excessive variance; soft reciprocal rank fusion across channels is strictly superior.

#### 5. Forward Simulator Re-Ranking: ICEBERG 2.1 & GLACIER (Phase 4.2: Rejected)
- **Hypothesis:** Using pre-trained deep forward MS/MS simulators (ICEBERG 2.1 and GLACIER from Coley Group) to re-score candidates via entropy similarity against query spectra would resolve same-formula isomer ties.
- **Why It Failed:** In oracle benchmarking on random decoys, ICEBERG/GLACIER achieved ~70% top-1 accuracy. However, when tested on the ranker's **actual top confusions** (pre-filtered near-miss isomers with identical formulas and similar functional groups), forward scores preferred the truth only **7–8 out of 29 times (~25%, near chance level)**. Furthermore, 17% of test molecules had unrepresented adducts/polarities (`[M-H]-`), receiving null predictions. Net impact on hard holdout was within noise (+0.002) while damaging D1.
- **Rule Established:** Forward MS/MS simulators trained on general GNPS data cannot distinguish fine natural product structural isomers.

#### 6. De Novo Class-3 Fragment Recombination: BRICS (Phase 4.3: Rejected)
- **Hypothesis:** Recombining retrosynthetic BRICS fragments extracted from seed natural products would synthesize novel structures for queries missing from the candidate pool.
- **Why It Failed:** In an oracle ceiling test—where the generator was handed the ground-truth molecule's *own* BRICS fragment set—it reconstructed **0 out of 23 molecules (0.0% ceiling)**. 21/23 never assembled because at least one essential fragment was missing from the vocabulary; the remaining 2 produced invalid valencies.
- **Rule Established:** Combinatorial library-seeded fragment recombination has a 0.0% ceiling for natural product discovery. Reaching Class-3 requires constrained generative graphs or formula-directed enumeration, not BRICS assembly.

---

## 4. The Proven Foundations (What Worked & The Golden Invariants)

The current SOTA score of **`0.478`** is built upon six foundational pillars that must be preserved:

```mermaid
flowchart LR
    C1["Cell 1: Golden RRF<br/>w_top=0.25, w_mid=0.75, rescue=0"] --> C8["Cell 8: Unaltered Neural Head<br/>combined.mean(0) scan aggregation"]
    C8 --> C10["Cell 10: Calibrated Depth-3<br/>max_breaks=3, w3=0.30<br/>margin >= 0.095, oldmargin >= 0.028"]
    C10 --> C15_Shield["Cell 15: Sovereign Match Shield<br/>lib_max >= 0.90 protected"]
    C15_Shield --> C15_RRF["Cell 15: Orthogonal RRF<br/>MetFrag + Neural + Physical + NP Prior"]
    C15_RRF --> C15_Dedup["Cell 15: Full-Pool InChIKey14 Dedup<br/>Formula-gated slot reclaim"]
```

### 1. Golden Reciprocal Rank Fusion (Cell 1)
- `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)`.
- Deviating from this (e.g. testing `w_mid=0.80` in v45) regressed the score by $-0.005$.

### 2. Unaltered Mean Neural Head (Cell 8)
- Candidate scan representations must use unweighted mean aggregation: `combined.mean(0)`.
- Attempting $\sqrt{N_{\text{peaks}}}$ scan weighting in v46 degraded performance by $-0.009$.

### 3. Calibrated Depth-3 Bond Cleavage (Cell 10)
- MetFrag-lite fragment enumeration allowing up to 3 simultaneous bond breaks (`max_breaks=3, w3=0.30`).
- Strict Conservative Promotion Clamp:
  $$\text{margin} \ge 0.095, \quad \text{oldmargin} \ge 0.028, \quad \text{votes} \ge 0.70, \quad \text{nmargin} \ge 0.23, \quad \text{supports} \ge 1 \text{ or } \text{simulator\_vote} \ge 1$$
- Replaces coarse 2-break baseline, enabling resolution of fused/polycyclic rings while protecting against noisy contenders.

### 4. Sovereign Match Shield (Cell 15)
- For queries where the candidate evidence demonstrates an authentic reference library hit:
  $$\text{library\_max} \ge 0.90$$
- In-silico physical bond cleavage and secondary rankers are strictly forbidden from overriding the library hit. This protects the ~16% Class-1 queries at ~0.94 MRR.

### 5. Multi-Channel Orthogonal Rank Fusion (Cell 15, v55/v56)
- Reciprocal rank fusion across Ranks 2–25 combining:
  1. MetFrag fragment consensus rank ($br$): $1.0 / (3.0 + br)$
  2. Neural scan representation rank ($nr$): $0.75 / (3.0 + nr)$
  3. Parallax physical simulation rank ($pr$): $w_{\text{phys}} / (3.0 + pr)$ with $w_{\text{phys}} = 0.20$
  4. Natural product registry prior: $w_{\text{np}} = 0.09$ (COCONUT, LOTUS, NPAtlas)
  5. Spectral library prior: $w_{\text{spec}} = 0.07$ (GNPS, MoNA, MassBank)
  6. Damped popularity prior: $w_{\text{pop}} = 0.03$

### 6. Full-Pool InChIKey14 Skeletal Deduplication & Slot Reclaim (Cell 15, v56)
- Evaluates canonical InChIKey14 for all predictions. Duplicate skeletons waste slots.
- When duplicates are detected, slots are reclaimed by cascading across `(submission_CUSTOM.csv, submission_V2.csv, submission_V1.csv, submission_V0.csv, submission_baseline0465.csv)`.
- Prioritizes formula-matching candidates (`mol_formula(s) == mol_formula(leader)`), ensuring all 25 returned slots are unique, formula-consistent, in-pool structures.

---

## 5. Mathematical & Structural Anatomy of the Gap

### 5.1 The Competition Mixture Model
Performance across the test population is governed by a two-regime mixture:
$$\text{Overall MRR} = p(\text{Class 1}) \cdot \text{MRR}_{\text{Class 1}} + p(\text{Class 2}) \cdot \text{MRR}_{\text{Class 2}}$$

From empirical measurement on held-out timsTOF natural products:
- **Class-1 (Library Match $\ge 0.90$):** $p(\text{Class 1}) \approx 0.16$ (64 of 400 molecules).
  - Current Sovereign Match Shield achieves: $\text{MRR}_{\text{Class 1}} \approx 0.940$.
  - Contribution to LB: $0.16 \times 0.940 \approx \mathbf{0.1504}$.
- **Class-2 (No Reference Spectrum in Library):** $p(\text{Class 2}) \approx 0.84$ (336 of 400 molecules).
  - Current SOTA (v55 @ 0.478):
    $$\text{MRR}_{\text{Class 2}} = \frac{0.478 - 0.1504}{0.84} \approx \mathbf{0.390}$$

### 5.2 Quantifying the Gap to Top 1 (0.521) and North Star (0.700)

| Benchmark Target | Overall MRR@25 | Class-1 MRR (16%) | Implied Class-2 MRR (84%) | Required Class-2 Gain | Mean Rank of Correct Answer |
|---|:---:|:---:|:---:|:---:|:---:|
| **Current Team Best (v55)** | `0.478` | `0.940` | `0.390` | Baseline | ~2.9 |
| **Top 10 Cutoff** | `0.486` | `0.940` | `0.400` | $+0.010$ | ~2.7 |
| **Frontier Leader (Savko)** | `0.521` | `0.940` | `0.441` | $+0.051$ | ~2.0 |
| **Intermediate Horizon** | `0.600` | `0.950` | `0.533` | $+0.143$ | ~1.6 |
| **North Star Target** | **`0.700`** | **`0.960`** | **`0.650`** | **$+0.260$** | **~1.3** |

### 5.3 Truth Capture vs. Candidate Ranking Reality
A critical breakthrough in our analysis (overturning the flawed synthetic DC proxy) was verifying truth capture on **1,154,969 timsTOF training instances**:
- At our deployed 4.25 ppm window, **93.9% of true structures are present in the candidate pool** (median 95 candidates).
- **Conclusion:** The bottleneck is **NOT CANDIDATE ABSENCE** (coverage is ~94%). The bottleneck is **ISOMER AND STEREOISOMER DISCRIMINATION** among the ~95 candidates in the window!
- In Class-2, the correct molecule is almost always in the top 95, but sits around rank 3 to 8. Moving from `0.478` to `0.521` requires improving mean rank from ~2.9 to ~2.0. Reaching `0.700` requires improving mean rank to ~1.3.

---

## 6. The Master Technical Roadmap to 0.70 MRR@25

```mermaid
flowchart TD
    subgraph Phase1 ["Phase 1: Top 10 Infiltration (LB 0.484 - 0.495)"]
        P1_1["NP-Calibrated Priors (w_np=0.09, w_pop=0.03, w_spec=0.07)"]
        P1_2["Full-Pool Cascading InChIKey14 Deduplication"]
        P1_3["High-Similarity Gated Analog Guidance (T >= 0.70 only)"]
    end

    subgraph Phase2 ["Phase 2: Frontier Parity (LB 0.500 - 0.525)"]
        P2_1["Substructure & Functional Group Masked Gating"]
        P2_2["Neutral Loss Mass & Adduct-Shift Matching"]
        P2_3["Contrastive Precursor-Conditioned Fingerprint Re-ranking"]
    end

    subgraph Phase3 ["Phase 3: The 0.70 Frontier (LB 0.550 - 0.700)"]
        P3_1["Physics-Informed Fragmentation Trees (SIRIUS / CSI Paradigm)"]
        P3_2["Graph Neural Network Dynamic MS/MS Simulation"]
        P3_3["Stereocenter & Polycyclic Connectivity Scoring"]
    end

    Phase1 --> Phase2
    Phase2 --> Phase3
```

---

### Phase 1: Top 10 Infiltration (Score: 0.484 – 0.495)
*Objective: Promote 2–4 test molecules to Rank 1; eliminate wasted slots across ranks 2–25.*

1. **Deploy Full-Pool InChIKey14 Deduplication (v56 in-flight):**
   - Cascades through all variant pools (`CUSTOM`, `V2`, `V1`, `V0`, `Baseline`) with formula matching.
   - Reclaims redundant isomer slots with distinct high-confidence in-pool structures.
2. **Calibrated Natural Product Provenance Priors:**
   - Eliminate synthetic reagent distortion by clamping `w_pop = 0.03`.
   - Boost verified natural product database entries (`w_np = 0.09`).
3. **Similarity-Gated Analog Guidance:**
   - Filter analog propagation: activate *only* when the top analog has structural Tanimoto similarity $T_{\text{analog}} \ge 0.70$. When $T < 0.70$, zero out the analog channel to prevent decoy flooding.

---

### Phase 2: Frontier Parity & Class-2 Elevation (Score: 0.500 – 0.525)
*Objective: Match and surpass Savko (0.521); lift Class-2 MRR from 0.390 to 0.445.*

1. **Neutral Loss Spectral Alignment:**
   - Diagnostic fragments often fail in natural products due to glycosylation, methylation, and acetylation. Neutral loss spectra ($\Delta m/z = m/z_{\text{precursor}} - m/z_{\text{fragment}}$) capture loss of standard natural product moieties:
     - Water loss ($-18.0106$ Da)
     - CO loss ($-27.9949$ Da)
     - Hexose / Glucose loss ($-162.0528$ Da)
     - Deoxyhexose / Rhamnose loss ($-146.0579$ Da)
     - Glucuronic acid loss ($-176.0321$ Da)
   - Candidates possessing substructures capable of releasing these specific neutral losses receive score boosts.
2. **Substructure-Conditioned Gating:**
   - Use the 6-model FPNet ensemble to predict MACCS/Morgan fingerprint probabilities.
   - If a core natural product scaffold feature (e.g. flavonoid flavone core, indole alkaloid ring, steroid cyclopentanophenanthrene) has predicted posterior $P > 0.90$, filter candidates in ranks 2–10 to enforce scaffold presence.
3. **Multi-Adduct Consistency:**
   - When multiple spectra exist for the same molecule under different adducts (e.g. $[M+H]^+$ and $[M+Na]^+$), enforce cross-adduct candidate consistency. A candidate must explain peaks across both adduct channels.

---

### Phase 3: The 0.70 North Star Frontier (Score: 0.550 – 0.700)
*Objective: Systematic Class-2 structural elucidation; lift Class-2 MRR to 0.650.*

1. **Physics-Informed Fragmentation Trees (CSI:FingerID / SIRIUS Paradigm):**
   - Coarse bond cleavage counts only masses. Fragmentation tree computation determines the hierarchical decomposition graph:
     $$\text{Precursor} \longrightarrow \text{Intermediate Fragment} \longrightarrow \text{Secondary Ion}$$
   - Penalize fragmentation steps that violate chemical valence rules, mass deficit conservation, or require unphysical multi-center rearrangements.
2. **Learned Graph Neural Network (GNN) MS/MS Simulation:**
   - General simulators (ICEBERG/GLACIER) fail on natural product isomer near-misses.
   - Train an E(3)-equivariant or directed message passing neural network (D-MPNN) conditioned specifically on natural product scaffolds (COCONUT/LOTUS) to predict peak intensities for candidates in the 4.25 ppm window.
3. **Collision Energy Trajectory Modeling:**
   - Instead of static peak matching, model the intensity breakdown curve: as CE increases from 10 to 40 eV, precursor intensity decays exponentially while low-mass fragments rise. Candidate structures whose theoretical bond strengths match the experimental breakdown curve receive top-rank promotion.

---

## 7. Submission Operational Guide for Successor Agents

### 7.1 Key Commands
```powershell
# Set official interpreter (MANDATORY)
$PY = 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe'

# 1. Regenerate kernel
& $PY scripts\build_sota_submission_kernel.py

# 2. Run invariant unit tests
& $PY -m pytest -q -p no:cacheprovider tests\test_v31_residual_rule.py tests\test_hard_holdout.py

# 3. Push kernel to Kaggle
kaggle kernels push -p kaggle_submission_kernel

# 4. Monitor execution & submit
& $PY scripts\monitor_and_submit_v56.py
```

### 7.2 Pre-Push Checklist
- [ ] Working Python interpreter verified (`WindowsApps\python.exe`).
- [ ] All notebook code cells pass AST syntax validation (`ast.parse()`).
- [ ] SHA-256 integrity hashes for Cell 10 `_physical` and `_post` match.
- [ ] Cell 1 invariant preserved: `CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)`.
- [ ] Cell 8 invariant preserved: `combined.mean(0)`.
- [ ] Cell 15 Sovereign Match Shield preserved: `lib_max >= 0.90`.
- [ ] InChIKey14 deduplication validated on 400 sample rows (0 duplicate keys in top 25).
- [ ] Unit tests pass: `pytest -q -p no:cacheprovider tests`.
- [ ] Daily quota verified: Kaggle allows 5 submissions per day (resets 00:00 UTC).

---

## 8. Artifact Ledger & Repository Index

- `docs/master_agent_handover_and_070_roadmap.md` — This master handover document.
- `docs/experiments.md` — Detailed historical phase ledger (Phases 1 through 5).
- `docs/architecture.md` — Architectural diagrams and data flow specifications.
- `docs/validation.md` — Holdout tier validation framework and leakage controls.
- `artifacts/validation/v55_submission.json` — Evaluated 0.478 team record.
- `artifacts/validation/v56_submission.json` — In-flight submission record (auto-updated by background monitor).
- `scripts/build_sota_submission_kernel.py` — Master kernel builder.
- `scripts/monitor_and_submit_v56.py` — Automated Kaggle GPU monitoring and submission daemon.
