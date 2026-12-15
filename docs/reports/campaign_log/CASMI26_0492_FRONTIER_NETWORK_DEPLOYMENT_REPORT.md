# 🚀 CASMI 2026: 0.492+ FRONTIER MOLECULAR NETWORK BREAKTHROUGH & DEPLOYMENT

> **Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (CASMI 2026)  
> **Team:** `ABHISHEK KUMAR` | **Team PB:** **`0.483`** (Rank 1,077 / 5,331 teams)  
> **Leaderboard Frontier:** Top is **`0.549`** (Shehab Alshehabi) | Public SOTA is **`0.492`** (63 teams tied)  
> **Date:** November 15, 2026 | **Today's Daily Quota:** 5 of 5 Submissions Active  

---

## 1. Competition Reconnaissance & Major Shifts (Nov 13–15)

Over the past 48 hours, the competition witnessed a decisive breakthrough on the public leaderboard:
- **Leaderboard Top:** Moved from `0.541` to **`0.549`** (`#1: Shehab Alshehabi: 0.549`, `#2: democat: 0.540`, `#3: Oleksandr Parfionov: 0.536`).
- **Public SOTA Jump (`0.484 -> 0.487 -> 0.492`):**
  - Nov 10: `guhongbin v589-alex0484-extlib`: `0.487`
  - Nov 13: `analyticaobscura casmi-2026` (introduced `N-1c` molecular network rerank, $\lambda=0.25$): `0.488`
  - Nov 15: `rogersjohnson casmi26-l4-lam035` and `alexchilton 0.492`: raised network weight $\lambda \to 0.35$ and broke through to **`0.492`**!
  - 63 teams have now surged into the top 120 sharing `0.492`.

---

## 2. Reverse-Engineering the 0.492 Winning Mechanism: In-Test Molecular Networking (`N-1c`)

The breakthrough that moved the leaderboard from `0.487` to `0.492` is **NOT** another hyperparameter tune or post-hoc heuristic—it is **In-Test Molecular Networking**:

### The Core Biological / Spectral Principle
In natural products mass spectrometry, complex secondary metabolites often occur in homologous series, biosynthetic pathways, or structural families (e.g. flavonoid glycosides, diterpenes, alkaloids). 
1. Two test molecules that share common structural scaffolds produce highly correlated MS/MS spectra under precursor mass shifts $\Delta m = m_A - m_B$.
2. **`_n1c`** builds an empirical spectral similarity network across the test queries using **modified cosine similarity** ($mcos \ge 0.60$, shared peaks $n \ge 6$, mass shift tolerance 10 mDa).
3. When test molecule $A$ is spectrally linked to neighbor test molecule $B$, candidate structures of $A$ receive structural consensus support from the top-5 candidates of $B$ via Morgan Fingerprint (radius=2, 2048-bit) Tanimoto similarity weighted by $w^4$:
   $$\text{NetworkScore}(c_i) = \sum_{B \in \text{Neighbors}(A)} w_{AB}^4 \sum_{j=1}^5 p_j \cdot \text{Tanimoto}(\text{FP}(c_i), \text{FP}(c_{B,j}))$$
4. Final candidate order is fused via:
   $$z(-\log(\text{Rank})) + \lambda \cdot z(\text{NetworkScore})$$

### The Single-Knob Empirical Sweep
From Alex Chilton's 59-arm systematic audit:
- $\lambda = 0.00$: `0.487`
- $\lambda = 0.15$: `0.487`
- $\lambda = 0.25$: `0.488`
- **$\lambda = 0.35$: `0.492` ($+0.005$ gain!)**
- $\lambda = 0.50$: `0.484` (over-smoothing congener decoys)

---

## 3. Today's 5 Submissions Architecture (v105 to v109)

All 5 kernels have been built using [build_v105_to_v109_kernels.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/build_v105_to_v109_kernels.py) and AST-validated:

```
┌─────────┬─────────────────────────────────────────────────────────────┬──────────┬─────────┬───────────┬────────────────────────────────────────────────────────┐
│ Version │ Kernel Slug                                                 │ LAM (λ)  │ TAU (τ) │ LIB_TAU   │ Architectural Objective & Innovation                   │
├─────────┼─────────────────────────────────────────────────────────────┼──────────┼─────────┼───────────┼────────────────────────────────────────────────────────┤
│  v105   │ casmi26-apex-sota-v105-frontier-network-0492                │   0.35   │   0.60  │   0.90    │ High-fidelity reproduction of verified 0.492 SOTA base │
│  v106   │ casmi26-apex-sota-v106-network-sovereign-shield             │   0.35   │   0.60  │   0.90    │ Freezes Rank 1 for lib_max>=0.85; reranks R2-25 only   │
│  v107   │ casmi26-apex-sota-v107-network-learned-reranker             │   0.35   │   0.60  │   0.90    │ 0.492 Base + 24-feature logistic cross-engine reranker │
│  v108   │ casmi26-apex-sota-v108-network-lam032-calibrated            │   0.32   │   0.60  │   0.90    │ Calibrated LAM=0.32 + RDKit 2026.03.3 Tautomer Dedup   │
│  v109   │ casmi26-apex-sota-v109-network-reranker-v22                 │   0.35   │   0.60  │   0.90    │ 0.492 Base + timsTOF Pure-PyTorch Cross-Modal Reranker │
└─────────┴─────────────────────────────────────────────────────────────┴──────────┴─────────┴───────────┴────────────────────────────────────────────────────────┘
```

---

## 4. Live Autonomous Orchestration Status

- **Runner Script:** [deploy_v105_to_v109.py](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/scripts/deploy_v105_to_v109.py)
- **Active Background Task:** `task-4091`
- **Slot 1:** `v105` (`casmi26-apex-sota-v105-frontier-network-0492`) is **RUNNING** on Kaggle GPU.
- **Slot 2:** `v106` (`casmi26-apex-sota-v106-network-sovereign-shield`) is **RUNNING** on Kaggle GPU.
- **Queue Pipeline:** As `v105` and `v106` finish their fast-commit run, they will be submitted immediately to Kaggle, and `v107`, `v108`, and `v109` will automatically take their GPU slots until all 5 submissions are registered.
- **Live Output Tracking:** [v105_to_v109_results.json](file:///c:/Users/ak612/OneDrive/Desktop/kaggle/kaggle%20chemistry/artifacts/validation/v105_to_v109_results.json)
