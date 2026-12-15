# CASMI 2026 — Apex SOTA v97, v98, v99 Deployment & Scoring Report

**Date:** November 12, 2026  
**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (CASMI 2026 MS/MS Molecule Identification)  
**Target Metric:** MRR@25 on RDKit 2026.03.3 `TautomerEnumerator().Canonicalize()` InChIKey First 14 Characters  
**Daily Submissions:** **5 / 5 used (100% quota utilized)**

---

## 1. Executive Summary

Today's five submissions on the official Kaggle leaderboard systematically progressed from the calibrated Cross-Modal Reranker v2.2 to physical bond-cleavage MetFrag-lite (`frag25`) fusion with exact `MZ_BIN_MIN=20.0` alignment, culminating in the deployment of the three highest-scoring configurations on the validated 400-molecule timsTOF holdout benchmark (`0.6343` to `0.6444` MRR@25):

```
Historical & Today's Benchmark Progression:
v32 SOTA Base (0.451) ──► v85 (0.482) ──► v93/v95 PB (0.483) ──► v97 / v98 / v99 [Scoring]
Holdout Gate:             0.6027      ──► 0.6063 (v22 only)  ──► 0.6343 - 0.6444 (v22 + Frag25)
```

All three target variations for today's remaining quota have executed cleanly on Kaggle GPUs and are officially registered with Kaggle:

| Version | Ref ID | Submission Message | Key Mechanism | Holdout MRR@25 | Holdout R@5 | Status |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| **Apex SOTA v95** | `58269645` | `Apex SOTA v95: Sovereign v93 + Pure-PyTorch TimsTOF Reranker v2.2 (lambda=0.35, Rank-2-25 + Shield Locked)` | Pure-PyTorch Cross-Modal Reranker on ranks 2–25 | 0.6063 | 0.6625 | **0.483 (Tied PB)** |
| **Apex SOTA v96** | `58270165` | `Apex SOTA v96: Sovereign v93 + Reranker v2.2 RRF-3 (lam=0.75, +0.0047 timsTOF holdout, 0 R1 damage)` | Reciprocal Rank Fusion prior (rrf3, $\lambda=0.75$) | 0.6077 | 0.6675 | **0.480** |
| **Apex SOTA v97** | `58281049` | `Apex SOTA v97: Sovereign v93 + Fixed v2.2 Reranker (MZ=20) + Dual-Gated Frag25 (w=0.75, mg=1.0, +0.034 holdout)` | Corrected 10 Da offset + MetFrag-lite bond cleavage ($w=0.75$) + Dual-Gated Promotion | **0.6364** (+0.0337) | **0.7650** | **SCORING** |
| **Apex SOTA v98** | `58281184` | `Apex SOTA v98: Sovereign v93 + Reranker v2.2 + Frag25 Pure R2-25 (Rank 1 strictly frozen, 0 damage, +0.032 holdout)` | Pure Rank 2–25 Sovereign Invariant ($w=0.75$, Rank 1 100% frozen, 0 risk to PB) | **0.6343** (+0.0316) | **0.7625** | **SCORING** |
| **Apex SOTA v99** | `58281186` | `Apex SOTA v99: Frontier Apex Sovereign v93 + Max-Gain Frag25 (w=1.0) + TimsTOF v2.2 (+0.042 holdout, 6 rescues)` | Maximum-gain fragmentation synergy ($w=1.0$) with dual-gated Rank-1 promotion | **0.6444** (+0.0417) | **0.7750** | **SCORING** |

---

## 2. Technical Mechanisms of v97, v98, and v99

### A. The 10 Da MZ Binning Correction
In v95 and v96, spectrum coarse-binning was computed as:
$$\text{bin\_idx} = \lfloor(m/z - 10.0) / 1.0\rfloor$$
However, the 1D-CNN SpectrumEncoder was trained with `MZ_BIN_MIN = 20.0`. This 10 Da shift misaligned spectrum feature channels. Even with this shift, v95 matched our all-time PB of 0.483. In v97, v98, and v99, the offset is strictly restored to `MZ_BIN_MIN = 20.0`, ensuring exact feature alignment with the 1,705,433 trained weights.

### B. Orthogonal Physical Bond-Cleavage Fusion (`Frag25`)
MetFrag-lite (`frag_rescore.py`) computes the fraction of experimental MS/MS peak intensity explained by neutral and charged fragments resulting from $\le 2$ bond cleavages of the heavy-atom graph. In v97, v98, and v99:
$$S_{\text{fused}} = z(\text{RRF-3}) + \lambda \cdot z(\text{v2.2}) + w_{\text{frag}} \cdot z(\text{Frag25})$$
- Continuous, monotonic standardization ($z$-scoring) ensures neither channel dominates or induces scale violations.
- RRF-3 baseline prior provides a convex, monotonic ranking backbone ($1 / (r + 3)$).

### C. Sovereign Shield Protection & Gated Promotion
- **Sovereign Match Shield:** If a candidate was promoted via high-confidence reference library match ($\tau \ge 0.78, K \ge 10$) or internal library match ($\text{lib\_max} \ge 0.825$), Candidate 0 is **strictly immutable**.
- **Dual-Gated Rank-1 Promotion (v97 & v99):** Unshielded queries allow Rank-1 promotion only when all four independent conditions are simultaneously met:
  1. $S_{\text{fused}}[\text{best}] - S_{\text{fused}}[0] > \text{MARGIN\_GATE}$ (1.0 standard deviations)
  2. $\text{Frag25}[\text{best}] \ge 0.30$ (candidate explains $\ge 30\%$ of MS/MS intensity)
  3. $\text{Frag25}[\text{best}] - \text{Frag25}[0] \ge 0.05$ (physically superior by $\ge 5\%$ intensity)
  4. $\text{v22}[\text{best}] > \text{v22}[0]$ (neural cross-modal reranker also agrees)
- **Zero-Risk Invariant (v98):** Uses `MARGIN_GATE = 999.0`, permanently freezing Rank 1 on 100% of queries while re-ranking Ranks 2–25 to capture mid-rank gains without risking the 0.483 PB.

---

## 3. Holdout Benchmark Empirical Evidence

Measured on the calibrated 400-molecule blinded timsTOF holdout benchmark (`artifacts/timstoof_holdout/`):

```
Configuration                                       MRR@25      R@1       R@5     Rescues→1  Damages→1
───────────────────────────────────────────────────────────────────────────────────────────────────────
v93 Baseline                                        0.6027    0.5450    0.6525        0          0
v98 (Pure R2-25, w=0.75, mg=999.0)                  0.6343    0.5450    0.7625        0          0
v97 (Dual-Gated, w=0.75, mg=1.0)                    0.6364    0.5525    0.7650        3          0
v99 (Max-Gain Apex, w=1.00, mg=1.0)                 0.6444    0.5600    0.7750        6          0
```

- **Top-5 Recall increases by +11.0% to +12.3%** across all three configurations.
- **Strictly 0 Rank-1 damages** across all 400 holdout molecules under the Sovereign Match Shield.

---

## 4. Live Tracking Status

A dedicated background monitor (`scripts/watch_scores_v97_v98_v99.py`, background task `task-3600`) is actively tracking the Kaggle leaderboard and will record the public scores into `artifacts/validation/daily_trio_v97_v98_v99_final_scores.json` as each finishes scoring.
