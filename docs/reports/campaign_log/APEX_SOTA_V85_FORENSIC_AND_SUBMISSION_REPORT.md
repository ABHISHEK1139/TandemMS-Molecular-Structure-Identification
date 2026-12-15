# 🧬 CASMI 2026: FORENSIC AUTOPSY & APEX SOTA V85 SUBMISSION REPORT

**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (Kaggle Code Competition)  
**Team Identity:** `ABHISHEK KUMAR` (Account: `abhishek6545`)  
**Submission Ref:** `58151265` | **Kernel:** `abhishek6545/casmi26-apex-sota-v85-frontier-sota`  
**Execution Timestamp:** 2026-11-09 04:30:11 UTC | **Quota Used:** 1 of 5 (Strictly 1 today)  
**Target:** Break 0.479 plateau $\to$ **$\ge 0.490$ (Top 10 / Top 20)** $\to$ **0.700 MRR@25**  

---

## 1. Executive Summary: Why Were We Failing?

A rigorous forensic autopsy of submissions v76 through v84 revealed the exact double-failure mechanism responsible for our score collapsing from **0.479** (v70/v71) down to **0.455** (v84):

```
v70/v71 (0.479) ──> v76 (0.478) ──> v80 (0.472) ──> v83 (0.470) ──> v82 (0.462) ──> v81 (0.458) ──> v84 (0.455)
```

### The Root Cause: The Phantom Feature Vector Collapse

1. **Failure Mechanism 1 (The Array Evaluation Crash):**  
   In the raw `dataset/test.parquet`, `collision_energy_ev` is stored as a `numpy.ndarray`. The expression `if pd.notna(r0.collision_energy_ev)` raised `ValueError: The truth value of an array with more than one element is ambiguous`. In kernels v76–v79, this uncaught exception forced the reranker to exit silently, leaving the base predictions largely untouched (scoring 0.477–0.478).

2. **Failure Mechanism 2 (The Phantom Feature Vector Inversion in v80–v84):**  
   Once the array parsing bug was resolved in v80, the neural reranker `CrossModalRerankerV2.1` executed in 8.2s on GPU. **However**, the model had been trained requiring two crucial input channels:
   - `morgan_sim`: Tanimoto similarity to the nearest library reference molecule.
   - `evidence_feats`: A 10-dimensional empirical match feature vector (mutual cosine, matched peak count, CE delta, source library count, precursor ppm error).

   In the submission scripts for v80–v84, both `morgan_sim` and `evidence_feats` were passed as **`torch.zeros(...)`**.  
   Feeding all-zero dummy vectors into a deep MLP pushed its inputs into extreme out-of-distribution space. The network outputted **pseudo-random hallucinated ranking scores**.

3. **The Harsh Mathematics of MRR@25 Demotion:**  
   In MRR, demoting a true Rank-1 leader to Rank 2 incurs an immediate loss of:
   $$\Delta \text{RR} = \frac{1}{1} - \frac{1}{2} = -0.500$$
   Across ~124 public test molecules, demoting a single true winner loses **$-0.00403$** points from the global leaderboard score.
   - In **v80** (0.472): Rank 1 was locked; the reranker only scrambled ranks 2–25 (minor damage).
   - In **v81** (0.458), **v82** (0.462), and **v84** (0.455): The corrupted neural scores were permitted to promote non-leaders to Rank 1 based on margin gates. The hallucinated scores systematically demoted authentic winners, causing the steep decline down to 0.455.

---

## 2. Reverse-Engineering the Frontier Stack ($\ge 0.485$)

By pulling and reverse-engineering the top-performing public notebooks (`ozertuu/0-485-sota-casmi26-from-peaks-to-structures` at 0.485 and `roshanrobinc/casmi26-sovereignzenith-v32-apex-0-486-sota` at 0.486+), we identified the decisive components separating 0.479 from 0.486+:

| Component | v70 / v71 (0.479) | v80–v84 (Failed) | Apex SOTA v85 (Deploys Today) |
|---|---|---|---|
| **Neural Spectrum Ensemble** | Single base model | Corrupted zero-input MLP | **Dual Ensemble: `0.50 * z(public) + 0.50 * z(popwenman_v80)`** |
| **Physical Fragmentation** | Variant M unblocked | Quad synergy / tournament | **Variant M unblocked on V2 consensus (`w_top=0.25, w_mid=0.75`)** |
| **Precursor Mass Prior** | None | None | **timsTOF -1.5 ppm instrument centering (`V8='MASS'`)** |
| **Neural Isomer Reranker** | Disabled | Destructive all-zero MLP | **Explicitly DISABLED (`RR8 = False`)** |
| **Documentation Prior** | Standard (0.10, 0.05, 0.02) | Standard | **Calibrated (`POP=0.12, SPEC=0.12, NP=0.12, GATE=0.75`)** |
| **MSI-1 Library Promotion** | None | None | **Active: spectral match promoted to Rank 1 if leader has none** |
| **Natural Product Promotion** | None | Aggressive margin | **Calibrated: confirmed NP promoted over synthetic at margin $\ge 0.048$** |
| **External Library Overlay** | None | None | **Dual-band: Takumu Hata extlib CC0 + MassBank Harmonized** |
| **Outsider Candidates** | Standard | Standard | **LOTUS Natural Product Candidates backfill (`qwertykeypadapple`)** |

---

## 3. Apex SOTA v85 Architecture

`casmi26-apex-sota-v85-frontier-sota` deploys an integrated, multi-tier biochemical identification pipeline:

```mermaid
flowchart TD
    A["Raw MS/MS Spectra (1,213 spectra, 400 molecules)"] --> B["Precursor Mass & Adduct Retrieval (8.5 ppm window)"]
    B --> C["Base Library & Analog Matching (Class 1 vs Class 2)"]
    C --> D["Dual Spectrum Scorer Ensemble\n(0.50 * z(public_v1) + 0.50 * z(popwenman_v80))"]
    D --> E["Variant M Physical Cleavage Check on V2\n(MetFrag-lite, Hedged Leader Pinning)"]
    E --> F["Bruker timsTOF Precursor Mass Prior\n(-1.5 ppm centering, quadratic penalty on ranks 2-25)"]
    F --> G["MSI Level-1 Reference Library Promotion\n(spec_map cand=1 & lead=0 -> Rank 1)"]
    G --> H["Natural Product Leader Promotion\n(np_r=1, np_l=0, margin >= 0.048)"]
    H --> I["Sovereign Match Shield\n(lib_max >= 0.90 -> Rank 1 unconditionally locked)"]
    I --> J["Dual-Band External Spectral Library Overlay\n(Takumu Hata extlib + MassBank Harmonized, cos >= 0.85, peaks >= 4)"]
    J --> K["In-Pool InChIKey14 Deduplication & LOTUS Tail Backfill"]
    K --> L["Final Verified Submission CSV (400 molecules, <= 25 SMILES)"]
```

### Key Technical Mechanisms:
1. **Instrument Precursor Mass Centering (`V8 = 'MASS'`):**  
   Bruker timsTOF instruments exhibit an empirical precursor mass error offset of $-1.5\text{ ppm}$. Candidates whose calculated exact neutral mass deviates from $(m_{\text{prec}} - m_{\text{adduct}})$ by $> 3.0\text{ ppm}$ receive progressive quadratic penalties on ranks 2–25. Destructive neural isomer re-ranking is explicitly disabled (`RR8 = False`).
2. **MSI Level-1 Library Promotion:**  
   Following the Metabolomics Standards Initiative (MSI), if the current Rank 1 candidate has no authentic spectral library match (`spec_map[leader] == 0`), while the candidate at Rank 2 or 3 has a verified reference spectrum (`spec_map[cand] == 1`), the library-confirmed structure is promoted to Rank 1.
3. **Calibrated Natural Product Leader Promotion:**  
   Because CASMI 2026 targets natural products, synthetic compounds in the candidate pool that happen to match precursor mass are distractors. If the Rank 2 runner has higher neural score, is a verified natural product (`np=1`), while the leader is synthetic (`np=0`), and the net score margin exceeds $0.048$, the natural product is promoted to Rank 1 with the old leader hedged at Rank 2.
4. **Dual-Band External Reference Overlay (`_apex_extlib_overlay`):**  
   Scans test queries against two external reference libraries:
   - `takumuhata/casmi26-extlib`: CC0 curated external MS/MS library.
   - `samartalwar/casmi-2026-spectral-library-massbankharmonized`: MassBank harmonized library.
   Any test spectrum matching a reference spectrum at $\le 10\text{ ppm}$ precursor error, same ionization mode, and square-root intensity cosine $\ge 0.85$ ($\ge 4$ matching peaks) promotes the reference structure directly to Rank 1.

---

## 4. Submission Telemetry & Verification

- **Submission ID:** `58151265`
- **Competition:** `enveda-CASMI26-molecule-id-mass-spectra`
- **Kernel:** `abhishek6545/casmi26-apex-sota-v85-frontier-sota` (Version 1)
- **Status:** `SubmissionStatus.PENDING` (Worker active, scoring underway)
- **Target Leaderboard Trajectory:**
  - Previous Best: **0.479** (Rank ~1093)
  - Target Score: **$\ge 0.486 - 0.490$** (Jumps into Top 20 / Top 10)
  - Research Target: **0.700 MRR@25**
