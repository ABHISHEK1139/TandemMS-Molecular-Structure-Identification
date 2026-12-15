# CASMI 2026: All 5 Daily Submissions Officially Registered

**Date:** 2026-11-15  
**Team:** ABHISHEK KUMAR (Current PB: **`0.483`**, Rank 1,077 / 5,331 teams)  
**Competition Target:** `enveda-CASMI26-molecule-id-mass-spectra` (MRR@25 on RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` InChIKey First 14 Chars).  
**Daily Quota Status:** **`5 of 5 Submissions Used (0 Remaining Now)`** — 100% Locked In.

---

## 1. Today's 5 Deployed Experiments (v105 to v110)

| # | Submission ID | Architectural Innovation & Hypothesis | Kaggle Kernel Slug | Official Submission Ref | Kaggle Scoring Status |
|---|---|---|---|---|---|
| **1** | **v105** | **0.492 Frontier Network Base**<br/>Exact reproduction of verified SOTA (`N-1c LAM=0.35, TAU=0.60`, Dual ExtLib `TAU=0.80, K=4`) | `casmi26-apex-sota-v105-frontier-network-0492` | **`58394695`** | **PENDING** (Hidden Test Scoring) |
| **2** | **v106** | **Network Sovereign Match Shield**<br/>Protects Rank 1 for $\tau_{\text{lib}} \ge 0.85$; molecular network re-ranks Ranks 2–25 only | `casmi26-apex-sota-v106-network-sovereign-shield` | **`58394753`** | **PENDING** (Hidden Test Scoring) |
| **3** | **v107** | **Network + Logistic Cross-Engine Reranker**<br/>24-feature logistic reranker for ambiguous spectra (`lib_max < 0.90`) | `casmi26-apex-sota-v107-network-learned-reranker` | **`58394806`** | **PENDING** (Hidden Test Scoring) |
| **4** | **v108** | **Calibrated Network + Tautomer Dedup**<br/>Tuned $\lambda=0.32$ + RDKit 2026.03.3 tautomer deduplication | `casmi26-apex-sota-v108-network-calibrated` | **`58394907`** | **PENDING** (Hidden Test Scoring) |
| **5** | **v110** | **Triple Synergy (Network + Gate-0.78 + Mass Filter)**<br/>Fuses In-Test Molecular Networking ($\lambda=0.35$), conservative Gate-0.78 logistic model, and timsTOF $-1.5$ ppm precursor mass outlier protection | `casmi26-apex-sota-v110-triple-synergy` | **`58398600`** | **PENDING** (Hidden Test Scoring) |

---

## 2. Autonomous Monitoring Status

The autonomous daemon monitor (`scripts/monitor_all_5_submissions.py`, task id `task-4381`) is running in the background:
- Polling Kaggle's scoring pipeline every 60 seconds for all 5 submission refs (`58394695`, `58394753`, `58394806`, `58394907`, `58398600`).
- Writing real-time status and final public scores into `artifacts/validation/v105_to_v110_results.json`.
- Kaggle quota check confirmed: `num_allowed_now: 0, num_today: 5`.
