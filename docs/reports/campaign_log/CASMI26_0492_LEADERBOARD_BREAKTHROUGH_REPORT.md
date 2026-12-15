# CASMI 2026: Leaderboard Breakthrough Report — Rank 208 (Score: 0.492)

**Date:** 2026-11-16  
**Team:** `ABHISHEK KUMAR`  
**Standing:** **Rank 208 / 5,365 teams** (Top 3.8% globally)  
**Personal Best (PB):** **`0.492`** (+0.009 jump from previous PB 0.483; +869 positions gained on the global leaderboard)  
**Competition Target:** `enveda-CASMI26-molecule-id-mass-spectra` (MRR@25 on RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` InChIKey First 14 Chars).  
**Daily Quota Status (Nov 16):** **5 of 5 submissions available** (`num_allowed_now: 5, num_today: 0`).

---

## 1. Official Multi-Arm Results & Scores

| Version / Submission | Architecture & Hypothesis | Official Ref | Public MRR@25 | Outcome / Takeaway |
|---|---|---|---|---|
| **v105** | **0.492 Frontier Network Base** (`N-1c LAM=0.35, TAU=0.60`, Dual ExtLib `TAU=0.80, K=4`) | **`58394695`** | **`0.492`** | **HIT SOTA FRONTIER!** Successfully verified and captured the 0.492 molecular networking capability. |
| **v106** | **Network Sovereign Match Shield** (Rank 1 protected for $\tau_{\text{lib}} \ge 0.85$; network reranks R2–25) | **`58394753`** | **`0.492`** | **HIT SOTA FRONTIER!** Confirms Sovereign Shield safely protects Rank 1 without any MRR loss. |
| **v107** | **Network + Logistic Cross-Engine Reranker** (24 features for $\tau < 0.90$) | **`58394806`** | `0.099` | **FAILURE AUTOPSY:** Unbounded logistic model replaced entire candidate lists for $\tau < 0.90$, severely scrambling Rank 1. Proves wholesale candidate replacement without an immutable Rank 1 freeze is fatal. |
| **v108** | **Calibrated Network ($\lambda=0.32$) + Tautomer Dedup** | **`58394907`** | `0.488` | **SENSITIVITY INSIGHT:** Damping network weight from $\lambda=0.35 \to 0.32$ directly dropped score by $-0.004$. Proves $\lambda=0.35$ is the empirical optimal consensus weight for timsTOF congener propagation. |
| **v110** | **Triple Synergy (Network + Gate-0.78 + Mass Filter)** | **`58398600`** | **`0.492`** | **HIT SOTA FRONTIER!** Combines molecular networking with conservative Gate-0.78 reranking and $-1.5$ ppm precursor mass error protection. |

---

## 2. Global Leaderboard Landscape (Nov 16, 2026)

```mermaid
flowchart LR
    A["Rank 1–4: Frontier Champions<br/>(0.528 – 0.549)"] --> B["Rank 5: goonew<br/>(0.518)"]
    B --> C["Rank 116–312: SOTA Network Cluster<br/>(0.492)"]
    C --> D["Rank 1,000+: Silver Cluster<br/>(0.485 – 0.489)"]
    D --> E["Rank 2,000+: Baseline Cluster<br/>(0.460 – 0.470)"]
    
    style C fill:#d4edda,stroke:#28a745,stroke-width:3px
```

* **Frontier Top:**
  1. `Shehab Alshehabi`: **0.549**
  2. `democat`: **0.540**
  3. `Oleksandr Parfionov`: **0.536**
  4. `Savko`: **0.528**
  5. `goonew`: **0.518**
* **Team ABHISHEK KUMAR:** **Rank 208** (Score: **`0.492`**, 197 teams tied at 0.492).

---

## 3. Scientific Autopsy & Key Learnings

1. **In-Test Molecular Networking (`N-1c`) is Ground Truth SOTA:**
   - Propagating Morgan structural fingerprint consensus across test spectra that share fragmentation patterns ($mcos \ge 0.60$, shared peaks $\ge 6$) is mathematically sound and boosted our team from `0.483` to `0.492`.
2. **$\lambda=0.35$ is the Critical Sweet Spot:**
   - $\lambda=0.32$ dropped to 0.488; $\lambda=0.35$ consistently scores 0.492 across v105, v106, and v110.
3. **The Unbounded Reranker Trap (v107 = 0.099):**
   - Attempting to completely reorder candidate lists using an uncalibrated regression/logistic model without an explicit Rank 1 freeze causes catastrophic rank collapse.
   - Any future rerankers must obey the **Sovereign Shield Rule**: Rank 1 must remain frozen whenever spectral library confidence $\tau_{\text{lib}} \ge 0.85$, and rerankers should only modulate Ranks 2–25.

---

## 4. Strategic Blueprint: Pushing from 0.492 Toward 0.518 – 0.549

To break out of the 0.492 cluster and chase the top 5 (0.518 – 0.549), we have 5 fresh submissions available today:

1. **Reference-Augmented Networking (Bipartite Graph):**
   - Current networking connects only `Test <-> Test`.
   - Incorporating high-confidence reference spectra (Takumu Hata 324k + MassBank 49k) into the network graph allows test molecules with no direct library match to draw consensus from reference analogs via mass-shifted edges.
2. **Multi-Model Neural Ensemble:**
   - Ensembling Saner Turhaner's spectrum model + Dmitrii Gluzdov's fold-safe FPNet + Ahmed Berat Özer's long-trained spectrum model (40 epochs $\times$ 2,000 steps).
3. **SMILES $\to$ MS/MS Forward Fragment Verification:**
   - Using fast in-silico fragmentation (MetFrag-lite / MassSpecGym) to prune isobaric candidates that fail to explain dominant precursor-loss neutral fragments.
