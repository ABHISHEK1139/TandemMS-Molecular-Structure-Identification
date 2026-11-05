# MASTER SESSION HANDOVER & CONTINUATION SPECIFICATION
## CASMI 2026: MS/MS Intelligent Molecular Identification
**Competition:** `enveda-CASMI26-molecule-id-mass-spectra` (Kaggle Code Competition)  
**Primary Goal:** Reach Kaggle Leaderboard Top 10 (< Rank 10, **$\ge 0.490$ MRR@25**)  
**Long-term Research Target:** **0.700 MRR@25** (North Star for true natural product identification)  
**Team Identity:** `ABHISHEK KUMAR`, Account: `abhishek6545`  
**GitHub Repository:** [`MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra`](https://github.com/ABHISHEK1139/MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra.git) (Branch: `main`)  
**Working Directory:** `C:\Users\ak612\OneDrive\Desktop\kaggle chemistry`  
**Canonical Python Interpreter:** `C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe` ($PY) — Python 3.12, NumPy 2.1.3, RDKit 2026.03.3, PyTorch.

---

## 1. Executive Status & Leaderboard Landscape

### Current Benchmarks & Verified Frontiers
- **Live Leaderboard SOTA Baseline:** **`0.479` MRR@25** (Apex SOTA v70, Submission Ref `57979914`).
- **Leaderboard Leader:** **`0.536`** (Shehab Alshehabi).
- **Top 10 Cutoff Threshold:** **`0.490`** (team051 at Rank 10, 0.490; Sirui Zeng at Rank 15, 0.488).
- **The Discrete Jump Formula:**
  - The public test set comprises ~124 natural product mass spectra.
  - Flipping **1 true molecule** from Rank 2 to Rank 1 adds $+0.500 / 124 = \mathbf{+0.00403}$, jumping immediately from `0.479` to **`0.483`**.
  - Flipping **2 true molecules** leaps to **`0.487`**.
  - Flipping **3 true molecules** leaps to **`0.491`**, which breaks directly into the **Top 10**.

---

## 2. Today's 5-Submission Fleet (2026-11-05 UTC)

All 5 submissions for today (5/5 daily allowance) were deployed and are actively executing in Kaggle's backend evaluation pipeline:

| Arm | Kaggle Ref | Type | Architecture & Mechanism | Status | Baseline $\to$ Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v71** | `58006864` | Submission | 0.480 Neural Ensemble + Canonical Tautomer Skeletal Dedup (`_TAUT.Canonicalize()`) + Outsider Fill | `PENDING` | 0.479 $\to$ 0.483+ |
| **v74** | `58007026` | Submission | LOTUS Natural Products Augmented Prior + Sovereign Match Shield (`lib_max >= 0.90`) + Tautomer Dedup | `PENDING` | 0.479 $\to$ 0.484+ |
| **v75** | `58007031` | Submission | Class-2/3 Conditional Weight Policy + Sovereign Match Shield + Tautomer Dedup | `PENDING` | 0.479 $\to$ 0.485+ |
| **v73** | `58007514` | Kernel | Variant M Physical Leader Merge with Hedged Consensus Pinning `[p[0], v[0]]` + Sovereign Shield | `PENDING` | 0.479 $\to$ 0.483+ |
| **v72** | `58007525` | Kernel | Pure V2 Consensus Leader Order (Heliosli style) + Sovereign Shield + CUSTOM (0.25/0.75) Ranks 2–25 | `PENDING` | 0.479 $\to$ 0.483+ |

### Active Monitor Daemon
- Monitor script: `scripts/monitor_fleet_today.py`
- Output log: `artifacts/validation/fleet_today_results.json`
- Daemon command:
  ```powershell
  & 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe' -u scripts/monitor_fleet_today.py
  ```

---

## 3. Negative Knowledge & Anti-Patterns (Do NOT Repeat)

Eight attempts (v61–v67) remained flat at 0.478 or regressed because post-ranking heuristics and score-reshaping do not resolve true isomers when underlying channels disagree:

1. **Vendor / Popularity Priors as Primary Ranker (v51):** Scored 0.475 (-0.001) due to vendor library contamination.
2. **Unclamped Physical Leader Promotion (v50):** Scored 0.474 (-0.004). Promoting physical leaders without strict margin thresholds destroys consensus.
3. **Unconditional Analog Propagation (v53):** Scored 0.476 (-0.002). Analog scoring peaks on near-duplicates of the donor analog, whereas true natural products are derivatives. Flooding candidates with PubChem isomers destroys Class-2 MRR (0.521 $\to$ 0.350).
4. **Rigid Multi-Collision Energy Verification (v54):** Scored 0.473 (-0.004). Hard multi-CE filtering rejects true positives with weak fragment channels.
5. **Slot-Reserved Candidate Injection (v35):** Scored 0.253 (-0.061). Reserving slots 4, 8, 12, 16, 20 incurs severe MRR displacement penalties across every rank.
6. **Forward Reranking on Random Decoys (Phase 4.2):** ICEBERG/GLACIER achieved 26/30 top-1 against random same-formula decoys, but only 7–8/29 (~25%, near chance) on actual ranker top confusions (+0.0026 DC noise, D1 damage).
7. **BRICS De Novo Recombination:** Oracle ceiling test (reconstructing truths from their own fragments) achieved **0/23**. Fragment vocabularies cannot synthesize closed-shell natural products.
8. **Changing Retrieval Geometry:** The 8.5 ppm retrieval window is near-optimal. Narrowing to 3.0 ppm trades 2.8 points of coverage for only 9% fewer distractors.

---

## 4. Validated Validation Doctrine

- **DC Circularity Warning:** The 50.8% absent rate in the historical DC tier was an artificial hash-stable construction parameter, not a measurement of the hidden test set.
- **True TimsTOF Coverage:** Non-circular evaluation over 1,154,969 timsTOF rows proves truth capture is **0.939 (93.9%)** at the 4.25 ppm window (median 95 candidates). The ceiling is **ordering**, not candidate presence.
- **The 3 Mandatory Evaluation Gates:**
  1. **Primary Ordering Gate:** TimsTOF ordering holdout (`artifacts/timstoof_holdout/queries.parquet`, 400 molecules, median 99 candidates matching exact competition crowding).
  2. **NP Promotion Gate:** NP holdout (`scripts/build_np_holdout_benchmark.py`). DC must improve and D1 must not regress.
  3. **Historical Sign Gate:** `scripts/validate_historical_sign_reproduction.py` must rank $v55 > v64$ and $v55 > v67$. Any harness that cannot reproduce historical signs is invalid.

---

## 5. Reranker v2.1 Architecture (`reranker_v21/`)

The core breakthrough mechanism in development is **CrossModalRerankerV2.1** trained with listwise MRR loss on hard-negative pairs:

### What Already Exists & The Missing Link
- Model: `src/models/reranker_v2.py` — `CrossModalRerankerV2` (1,035-D MLP: spectrum CNN + molecule GNN + 10-D physical/spectral evidence vector).
- The Discard Bug: In `src/inference/pipeline.py` (`rank_query`), the 10-D evidence vectors (`ev_vectors`: `[cos_val, p_norm, p_ratio, ce_agree, multi_n, src_c, ppm_norm, tier_w, prec_mz_norm, is_iso]`) were computed per candidate and then **discarded**!
- Training Objective: Upstream `scripts/train_stage5_v2.py` only used pairwise margin loss on triplets. `reranker_v21/listwise_mrr_loss.py` implements the missing listwise MRR loss.
- Verification: `reranker_v21/test_listwise_mrr_numpy.py` passed all 14 unit invariants.

### Wiring Specification (`reranker_v21/rank_query_wiring.md`)
1. **Flag-Gated Insertion:** Wire into `src/inference/pipeline.py` after `final_scores` and before sorting, gated by `self.use_reranker_v21 = False` by default.
2. **Provenance Check:** Confirm `cand_embs` are stage03 GNN embeddings before passing to reranker.
3. **Top-60 Budget Cap:** Batch top 60 candidates by `final_scores` under `torch.no_grad()`.
4. **Slot-Preserving Same-Formula Group Rescoring:**
   $$score = z(final) + \lambda \cdot z(rerank)$$
   where $z$ is per-group standardization with a constant-vector floor.
5. **Universe Refresh:** Update candidate mining universe in `src/data/hard_negative_dataset_v2.py` from 276k to the active 788,589 live pool.

---

## 6. GitHub Repository & Offline Lineage

- Remote: `https://github.com/ABHISHEK1139/MoleculeID-MS-Intelligent-Molecular-Identification-from-MS-MS-Spectra.git`
- Branch: `main` (fully in sync).
- All 71 experiment notebooks (`kaggle_v5_kernel/` through `kaggle_v75_kernel/`) are tracked on GitHub to ensure 100% offline reproducibility across any machine or environment.
- Builders: `scripts/build_sota_submission_kernel.py` and `scripts/build_v72_v75_frontier_arms.py`.

---

## 7. Execution Commands & Quick Reference

```powershell
# Interpreter
$PY = 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe'

# Run Reranker v2.1 Unit Tests
& $PY reranker_v21/test_listwise_mrr_numpy.py

# Check In-Flight Fleet Submissions
& $PY -c "import kaggle; api=kaggle.KaggleApi(); api.authenticate(); [print(f'Ref: {s.ref} | Status: {s.status} | Score: {getattr(s, \"public_score\", \"\")} | Desc: {s.description[:60]}') for s in api.competition_submissions('enveda-CASMI26-molecule-id-mass-spectra')[:6]]"

# Check Live Leaderboard Top 15
& $PY -c "import kaggle; api=kaggle.KaggleApi(); api.authenticate(); [print(f'Rank {i+1}: {r}') for i, r in enumerate(api.competition_leaderboard_view('enveda-CASMI26-molecule-id-mass-spectra')[:15])]"

# Run Historical Sign Gate
& $PY scripts/validate_historical_sign_reproduction.py

# Run TimsTOF Ordering Benchmark
& $PY scripts/build_timstoof_ordering_holdout.py

# Push to GitHub
git status
git add .
git commit -m "feat: your descriptive commit message"
git push origin main
```

---

## 8. Immediate Next Steps for Next Session

1. **Check Fleet Scoring Returns:**
   Run the quick submission check command above. If any arm scores $\ge 0.483$, record which query molecules flipped to Rank 1.
2. **Execute Reranker v2.1 Training on Kaggle GPU:**
   Package `scripts/train_stage5_v2.py` with `listwise_mrr_loss.py` over the 788k candidate pool.
3. **Validate Reranker v2.1 on TimsTOF Ordering Holdout:**
   Run `scripts/build_timstoof_ordering_holdout.py` to confirm listwise MRR gain before enabling `use_reranker_v21 = True`.
4. **Deploy Top 10 Candidate (v76):**
   Combine today's best-scoring baseline with the validated listwise reranker to achieve $\ge 0.490$ MRR@25.
