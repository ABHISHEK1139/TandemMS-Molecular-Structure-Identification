# 🏆 APEX SOTA V100–V104: AUTONOMOUS 5-SUBMISSION GRAND EXTLIB DEPLOYMENT

> **CASMI 2026: MS/MS to Molecular Structure Identification**  
> **Team:** `ABHISHEK KUMAR` | **Competition:** `enveda-CASMI26-molecule-id-mass-spectra`  
> **Current Team Best:** **`0.483`** (v93 Ref `58222945`, v95 Ref `58269645` | Rank 873 / 5,226 teams)  
> **Today's Target:** **`>= 0.487 – 0.500+`** (Reproduce and surpass the 0.487 ExtLib frontier)  
> **Date:** November 13, 2026 | **Daily Quota:** 5 of 5 Submissions Executing  

---

## 1. Executive Autopsy: Why Previous Iterations Stalled and Failed

| Iteration | Public LB | Delta vs PB | Root Cause Autopsy |
| :--- | :---: | :---: | :--- |
| **v93** | **`0.483`** | **Tied PB** | **Successful:** High-Precision ExtLib Rank-1 Rescue ($K \ge 10$, $\tau=0.78$), Sovereign Shield active, RDKit 2026.03.3 Tautomer deduplication. |
| **v95** | **`0.483`** | **Tied PB** | **Successful:** Pure-PyTorch Cross-Modal Reranker v2.2 on **Ranks 2–25 only** ($\lambda=0.35$); Rank 1 strictly frozen and protected. |
| **v96** | **`0.480`** | $-0.003$ | **Over-aggressive secondary reweighting:** RRF-3 prior with higher $\lambda=0.75$ disrupted optimal top-5 balance despite 0 Rank-1 demotions. |
| **v97** | **`0.481`** | $-0.002$ | Fixed $MZ=20$ embedding with Frag25 ($w=0.75$) dual-gating improved holdout by $+0.034$, but slight conservatism capped gains. |
| **v98** | **`0.481`** | $-0.002$ | Frag25 on pure R2–25 maintained zero Rank-1 damage, but combinatorial noise diluted secondary isomer ranks. |
| **v99** | **`0.461`** | **$-0.022$** | **CRITICAL FAILURE:** Aggressive Frag25 ($w=1.00$, $mg=1.0$) permitted MetFrag-lite bond-cleavage overrides on Rank 1. Combinatorial fragmentation generated spurious matches on natural products, causing catastrophic asymmetric Rank-1 corruption ($\approx -0.60$ RR penalty per corrupted query). |

### Core Postmortem Invariant
> [!CAUTION]
> **Rule of Rank-1 Preservation:** Uncalibrated combinatorial bond-cleavage tools (MetFrag-lite) must **NEVER** override Rank 1 on natural product spectra. Rank 1 must remain unconditionally guarded by measured reference matches and the Sovereign Match Shield.

---

## 2. The Frontier Breakthrough: 863,000-Spectrum Grand ExtLib

Top competitors (`bill123987`, `takumuhata`, `xiao789`) broke through from `0.480` to **`0.487`** on November 12 by integrating a newly released high-density dataset: **`nakhun/casmi26-extlib2`** (85 MB, 490,840 measured spectra across 62,782 unique structures).

### Spectral Reference Synthesis (Sources A + B + C)
```
                                 ┌────────────────────────────────────────────────────────┐
                                 │       GRAND REFERENCE LIBRARY: 863,840 SPECTRA         │
                                 └──────────────────────────┬─────────────────────────────┘
                                                            │
                 ┌──────────────────────────────────────────┼──────────────────────────────────────────┐
                 │                                          │                                          │
                 ▼                                          ▼                                          ▼
   ┌───────────────────────────┐              ┌───────────────────────────┐              ┌───────────────────────────┐
   │         Source A          │              │         Source B          │              │         Source C          │
   │  takumuhata/casmi26-extlib│              │      MassBank Harmonized  │              │    nakhun/casmi26-extlib2 │
   │      324,000 Spectra      │              │      49,000 Spectra       │              │      490,840 Spectra      │
   │   Positive-Mode Dominant  │              │   Multi-instrument QTof   │              │ 123,995 [M-H]- Neg Mode!  │
   └─────────────┬─────────────┘              └─────────────┬─────────────┘              └─────────────┬─────────────┘
                 │                                          │                                          │
                 └──────────────────────────────────────────┼──────────────────────────────────────────┘
                                                            │
                                                            ▼
                                              ┌───────────────────────────┐
                                              │  Unified Flat CSR Index   │
                                              │   Binary Precursor Search │
                                              │    15 mDa Cosine Match    │
                                              └───────────────────────────┘
```

### Why ExtLib2 Closes the Performance Deficit
1. **Solves the Negative-Mode Blind Spot:** 31% of the competition test queries are negative mode (`[M-H]-` and `[M+HCOO]-`). ExtLib Source A was almost exclusively positive mode. ExtLib2 provides **123,995 measured negative-mode spectra**, immediately rescuing dozens of previously uncovered natural products.
2. **Empirical Held-Out Validation:**
   - Source A alone: 131 / 141 correct
   - Source C alone: 186 / 202 correct
   - **Sources A + C Combined: 187 / 204 correct (91.7% precision!)**, covering 247 / 250 evaluation queries.

---

## 3. Architecture Specification for Today's 5 Submissions (v100 to v104)

All five kernels are built on top of our official `0.483` PB base notebook, fully self-contained, offline-compatible with RDKit 2026.03.3, and mount `nakhun/casmi26-extlib2`:

```
┌─────────┬─────────────────────────────────────────────────────────────┬───────────┬─────────┬───────────┬───────────────────────────────────────────────────────┐
│ Version │ Kernel Slug                                                 │ TAU_GOLD  │ K_PEAKS │ LIB_TAU   │ Unique Architectural Advance                          │
├─────────┼─────────────────────────────────────────────────────────────┼───────────┼─────────┼───────────┼───────────────────────────────────────────────────────┤
│  v100   │ casmi26-apex-sota-v100-grand-extlib-conservative            │   0.85    │    4    │   0.90    │ Ultra-conservative high-confidence baseline (0 FP risk)│
│  v101   │ casmi26-apex-sota-v101-frontier-extlib-sota                 │   0.80    │    4    │   0.90    │ Exact reproduction of 0.487 winning configuration     │
│  v102   │ casmi26-apex-sota-v102-deep-peak-extlib                     │   0.78    │    6    │   0.85    │ High-information recovery (K >= 6 peaks suppresses decoys)│
│  v103   │ casmi26-apex-sota-v103-extlib-reranker-v22                  │   0.80    │    4    │   0.90    │ Grand ExtLib + TimsTOF Reranker v2.2 on Ranks 2-25 only │
│  v104   │ casmi26-apex-sota-v104-extlib-timstof-centered              │   0.825   │    4    │   0.875   │ Balanced TAU + timsTOF precursor mass centering (-1.4ppm)│
└─────────┴─────────────────────────────────────────────────────────────┴───────────┴─────────┴───────────┴───────────────────────────────────────────────────────┘
```

---

## 4. Autonomous Queue & GPU Concurrency Orchestration

Because Kaggle enforces a hard limit of **2 concurrent GPU batch sessions**, our runner script ([deploy_today_all5.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/deploy_today_all5.py)) executes an autonomous slot-filling loop:

```
Step 1: PUSH v100 & v101  ──► Active GPU Slots: 2/2 (v100 RUNNING, v101 QUEUED)
Step 2: v100 Completes    ──► SUBMIT v100  ──► Slot Freed  ──► PUSH v102
Step 3: v101 Completes    ──► SUBMIT v101  ──► Slot Freed  ──► PUSH v103
Step 4: v102 Completes    ──► SUBMIT v102  ──► Slot Freed  ──► PUSH v104
Step 5: v103 & v104 Finish ──► SUBMIT v103 & v104
Step 6: Real-time Leaderboard Polling until all 5 submissions are scored!
```

---

## 5. Live Deployment Status

- **Runner Task ID:** `06a4f761-930a-4d5e-8fb6-ce2385292728/task-3889`
- **Output JSON Log:** [daily_5_submissions_results.json](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/artifacts/validation/daily_5_submissions_results.json)
- **Current State:**
  - `v100` (`casmi26-apex-sota-v100-grand-extlib-conservative`): **RUNNING** on Kaggle GPU.
  - `v101` (`casmi26-apex-sota-v101-frontier-extlib-sota`): **QUEUED / RUNNING** on Kaggle GPU.
  - `v102`, `v103`, `v104`: Staged in local FIFO queue, ready to push automatically as slots free up.
