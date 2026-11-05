# Hard-pair benchmark + cross-encoder reranker: build spec

**Status:** design only, grounded in the repo (read 5 Nov 2026 via GitHub: AGENTS.md, scripts/, src/, tests/, docs/ roadmaps).
**Execution reality:** this VM has no training data and no GPU. Code and tests are authored here;
benchmarks run on the PC (WindowsApps Python) or Kaggle GPUs. Submissions still need the
Kaggle token fixed for kernel creation (403). Nothing here is a leaderboard claim.

## 0. Goal and control

- Goal: beat the current frontier; north star 0.70 MRR@25 is a research target, not a claim.
- Submission control: **v70 (live best 0.479)**. The earlier teamwork note froze v55 (0.478) as
  control, but v70 is the live best and the v72–v75 arms build on its lineage, so v70 is the
  control and v55 stays as the historical-sign reference.
- One mechanism per experiment. No submission without passing every gate in §3.
- Two for today (separate track): v72 + v73 — blocked on the v68 base notebook (PC-only) or a
  PC run of the builder, plus the token fix for pushing.

## 1. What already exists (do not rebuild what exists)

| Research mechanism | Repo status |
|---|---|
| Cross-encoder reranker | **EXISTS**: `src/models/reranker_v2.py` — CrossModalRerankerV2, spectrum 1D-CNN (256-D) + molecule GINE (256-D) + prod + diff + Morgan sim + 10-D evidence (best_ext_cosine, matched_peaks_norm, peak_to_cosine_ratio which flags false analogs, ce_agreement, multiplicity, source_corroboration, ppm_error_norm, tier_weight, prec_mz_norm, formula_match). Total 1,035-D MLP. |
| Reranker training | **EXISTS but limited**: `scripts/train_stage5_v2.py` trains v2 on hard-negative **triplets with pairwise margin loss** (8 epochs, batch 64). **No MRR and no listwise loss anywhere in the script.** It loads stage02/stage03 encoder checkpoints from PC-local `artifacts/`. |
| Reranker deployment | **MISSING**: v2 is loaded but dead in `rank_query` (flagged Oct, still 0 hits for rank_query in the training script). Wiring it in is the gap, not building a new model. **Correction 5 Nov (from reading `src/inference/pipeline.py`)**: the 10-D evidence vectors are computed per candidate in `rank_query` and then **discarded** — `final_scores` never uses them — so the wiring point is exact. And non-use was a **measured decision**, not an oversight: the code states the checkpoint is unused "because its strict clean-benchmark transfer is inferior". v2.1 must therefore win on the timsTOF ordering holdout + DC/D1, not just the clean benchmark. Companion spec: `rank_query_wiring.md` (same folder). Also note `z_spec` is currently the mean over all spectra of the molecule (adduct-blind) — adduct-conditioned aggregation is a separate gated experiment because it changes the deployed neural base. |
| Hard-negative mining | **EXISTS, stale universe**: `src/data/hard_negative_dataset_v2.py` mines exact-formula constitutional isomers, high-cosine/low-peak false analogs, Tanimoto ≥ 0.40 analogs, same-scaffold isomers, ≤ 20 ppm isobars — over a 276,940 universe. The live pool is 788,589. **Refresh the mining universe before any retraining.** |
| Hard-pair benchmarks | **EXIST**: `scripts/build_hard_isomer_benchmark.py`, `scripts/build_timstoof_disjoint_benchmark.py`, `scripts/build_timstoof_ordering_holdout.py` (400 molecules, median 99 candidates = exact competition crowding), `scripts/build_np_holdout_benchmark.py` (DC/D1 gates), `scripts/build_hard_holdout_benchmark.py` (shared machinery, `build_features`, `metrics_for`), `scripts/validate_historical_sign_reproduction.py`. |
| ICEBERG 2.1 / GLACIER | **DOWNLOADED, not integrated, Phase 4.2 REJECTED (2026-10-06)**: oracle ceiling is real (ICE 26/30, GLACIER 26/30 top-1 vs 9 random same-formula decoys), but on the ranker's **actual top confusions** forward scores prefer truth only 7–8/29 (~25%, near chance). Best fused effect +0.0026 DC (below noise); GLACIER adds nothing over ICEBERG; most arms show D1 damage. Contract if ever reused: post-ranker same-formula-group re-scorer, slot-preserving, `z(ranker) + 0.5·z(ice) + 0.5·z(gl)`, `lam=0.5`, `top_n=60` retains ~97% of full-group gain. |
| Multi-spectrum aggregation | **EXISTS**: `scripts/build_multispectrum_library.py`, `scripts/evaluate_evidence_aggregation_ablation.py`, `scripts/benchmark_multispectrum.py`. But v54's rigid multi-CE verification **FAILED (0.473)** — aggregation must be soft/weighted, never a hard gate. |
| Coverage expansion | **BUILT but DISABLED** (`USE_COVERAGE_EXPANSION = False`): PubChemLite curated 113,323 structures; DX tier coverage 0.472 → 0.950 at MRR 0.698 / R@1 0.583 (ordering preserved); dilution cost D2 0.6980 → 0.6757 (−0.022), median window candidates 60 → 64. V35 slot-reserved injection **REJECTED (0.253, −0.061 vs V30)** — MRR displacement costs at every rank, not just the tail. |
| De-novo generation | **BRICS recombination REJECTED**: oracle test (truth's own BRICS fragment set, closed-shell closure) reconstructs **0/23**. Learned generators are single-digit exact match per deep research. Bottom slots only, oracle gate first. |
| Bi-encoder shortlist | **SCRIPTS EXIST, status unaudited**: `scripts/c_fm1_msalign_train.py`, `scripts/train_and_evaluate_c0_jestr.py`, `scripts/test_jestr_gpu.py`. Audit before using. |
| Deployed pipeline (frozen base) | 31-feature GBDT (12 bagged rankers on `rank_train.npz`); FPNet 6-model ensemble (3 single + 3 merged; 2 models only via Kaggle dataset `prvsiyan/casmi26-fp-models-v6`); MS2Deep conditional shield live (`min_direct=0.5`, additive residuals reverted); retrieval geometry **FROZEN**: 8.5 ppm window / 30 ppm fallback / 20 ppm direct / ±200 Da analog. |

## 2. Measurement harness (build this FIRST — nothing ships without it)

### 2.1 Cohorts
- **Primary ordering gate**: timsTOF ordering holdout (400 molecules, median 99 candidates).
  This is the cohort that matches competition crowding. DC's cohort is too easy (libraries were
  built around it; its present-truth mean rank is 1.37 vs ~3.0 implied by the live score).
- **Promotion gates**: NP holdout DC (coverage-calibrated) and D1 (no evidence removed).
- **Discrimination unit tests**: hard isomer benchmark (same-formula groups).
- Splits: molecule- and scaffold-disjoint (Bemis-Murcko), formula-disjoint where the question
  is generalisation, near-duplicate removal. Never tune on the hidden test.

### 2.2 Per-molecule decomposition (report all three, never a single "coverage" number)
1. **Catalog membership**: truth ∈ pool (oracle-formula and predicted-formula versions).
2. **Retrieval given membership**: recall@256 / recall@1000.
3. **Ranking given retrieval**: MRR@25 | retrieved, plus top-10-not-top-1 fraction.
Stratify by: novelty class (research: public spectra exist / in PubChem-COCONUT but no
spectra / not in PubChem at all; repo split: Class-1 ~14–16% with a reference spectrum,
Class-2 ~84% without — Class-2 dominates the score), same-formula isomer count, max decoy
Tanimoto, spectra per molecule, adduct, mass.

### 2.3 Promotion rule (ALL must hold before any submission)
- DC improves **and** D1 does not regress.
- timsTOF-ordering holdout improves.
- Historical-sign gate passes: `validate_historical_sign_reproduction.py` must rank v55 above
  v64 and above v67 (if the harness cannot reproduce known history, it authorises nothing).
- Rescues reported separately from damage: counts of 2→1, 3→1, 4→1, 5→1 rescues plus rank-1
  damage. A change that lifts DC while damaging D1 is a regime tradeoff, not a win.

### 2.4 Oracle ceilings FIRST (before building the mechanism)
- (a) Truth-in-pool ordering ceiling: inject truth into the pool, measure best achievable
  ordering. If the ceiling is small, ranking work is pointless.
- (b) Truth + top-confusion discrimination ceiling for the reranker: give it truth plus the
  ranker's actual top confusions. If this ceiling is small, stop before training.
- Phase 4.2 is the warning: random-decoy oracles flatter (26/30) while real top confusions
  do not (7–8/29). **Never validate a discrimination mechanism on random decoys.**

### 2.5 Coverage: what is actually known (do not misquote)
- Non-circular measurement on 1,154,969 timsTOF rows (same instrument as the hidden test):
  4.25 ppm window captures **0.939** of truths, 95 candidates per molecule (pool ceiling 0.942
  at 6.00 ppm). With coverage ~0.94, the live problem is ordering (mean rank ~3.0 at the
  0.314-era score; recompute at v70), not pool absence.
- DC's 50.8% absent rate is a **construction parameter** (`drop_truth` hash fraction chosen
  to reproduce the Kaggle score). It is circular and must never be quoted as test coverage.
- Consequence: the harness must measure membership on the timsTOF population, not on DC.

## 3. Mechanism 1 — cross-encoder reranker v2.1 (the frontier step)

This is a retrain + wiring job on the existing v2, not a from-scratch model.

1. **Refresh negatives**: re-mine hard negatives over the live pool (788,589), not the stale
   276,940 universe. Negative classes (from `hard_negative_dataset_v2.py`): exact-formula
   constitutional isomers, high-cosine/low-peak false analogs, Tanimoto ≥ 0.40 analogs,
   same-scaffold isomers, ≤ 20 ppm isobars. **Crucially, add the ranker's actual
   top confusions from the timsTOF ordering holdout** — Phase 4.2 proved random decoys
   flatter and real top confusions do not.
2. **Change the loss**: add **listwise MRR loss over same-formula groups** (the deep
   research's top recommendation). Current v2 training is pairwise margin loss on triplets
   only. Keep pairwise accuracy and isomer accuracy as diagnostics, but optimise and
   select on listwise holdout MRR.
3. **Features**: keep the v2 evidence vector (10-D: best_ext_cosine, matched_peaks_norm,
   peak_to_cosine_ratio, ce_agreement, multiplicity, source_corroboration, ppm_error_norm,
   tier_weight, prec_mz_norm, formula_match) + embeddings + Morgan sim. Optional:
   ICEBERG/GLACIER entropy-similarity features **only where covered, null-safe** (see §5).
4. **Multi-spectrum aggregation**: aggregate per molecule with **adduct/CE-conditioned
   streams** — separate evidence for [M+H]+, [M+Na]+, [M−H]−, etc. **Never average spectra
   across adducts** ([M+Na]+ fragments very differently from [M+H]+ and can separate
   isomers invisible in [M+H]+). Weighting must be soft (v54's hard multi-CE gate failed).
5. **Integration (slot-preserving)**: post-ranker same-formula-group re-scorer only:
   `score = z(ranker) + lam · z(reranker)`, with `lam` tuned on the holdout **only** (never
   on Kaggle). Cap the re-scored group (`top_n`, cf. ICEBERG contract's 60) for budget.
   Wire into `rank_query` behind a flag, default off until gates pass.
6. **Training**: Kaggle GPUs (this VM has none). Start from stage02/stage03 encoder
   checkpoints and the 8-epoch / batch-64 recipe; select checkpoints on holdout listwise
   MRR, not pairwise accuracy alone.
7. **Kill criteria**: reject if discrimination ceiling (§2.4b) is small, if D1 regresses, or
   if holdout MRR gain is within noise. Noise scale: on a ~125-molecule public split one
   rank flip is ~0.004 — demand multiples of that on the 400-molecule holdout.

## 4. Mechanism 2 — coverage re-decision (separate experiment, never bundled with §3)

Re-enable the PubChemLite expansion only if **all** of these hold:
- DX-style ordering preserved (prior evidence: MRR 0.698 / R@1 0.583 with expansion).
- Displacement-priced gain on the timsTOF ordering holdout: price injection as
  `sum over injected (gain − displaced loss)` at **every** rank (V35 lesson: reserving
  slots 4/8/12/16/20 cost −0.061 despite rank-1 unchanged and 147/400 byte-identical).
- DC improves and D1 does not regress.
- Pool version pinned in kernel metadata. The live pool moved 774,943 → 788,589
  (2026-10-18); v32 (0.451) is the old-pool comparator and `casmi26-apex-v41-control`
  (byte-identical v32, fresh push) is the fresh-pool control. Check `pool N structures`
  in `artifacts/ref_logs/our_*.log` before comparing any two scores.

## 5. Mechanism 3 — ICEBERG/GLACIER as features (optional, gated, never primary)

Only as an additional feature channel inside the §3 reranker, and only after verifying:
- Both RDKit versions coexist: scorer needs **2026.03.3**; the ICEBERG runner requires
  **2025.03.6 exactly** (2026.03 kekulizes differently and changes predictions). Wheels ship
  as `*.whl.ice` so the kernel's `rdkit-*.whl` glob does not pick them up — verify before
  enabling, do not assume.
- Coverage: [M+H]+ / [M+Na]+ only; 68/400 molecules (17%) have no covered spectrum
  (mostly [M−H]−) and must fall back to ranker order with null scores.
- Budget: ~2700 s, ~5 GB GPU at bs 96 (ICEBERG) / bs 32 (GLACIER).
- Silence trap: both runners **never raise** — they emit null scores and exit 0. A silent
  all-null run looks like "no effect". Check `out.json.meta.json` on every run.
- Leakage: MassSpecGym is GNPS-derived and the reference library includes GNPS.
- Prior verdict stands until new holdout evidence overturns it: Phase 4.2 rejected forward
  reranking (+0.0026 DC noise, D1 damage). A feature-channel test must beat that bar on
  actual top confusions, not random decoys.

## 6. Mechanism 4 — edit search and de-novo (selective, last)

- **GEMS-style formula-preserving isomer-edit search**: oracle gate first (truth must be
  within the edit neighbourhood of a retrieved candidate). Only low-confidence molecules.
  Budget-capped: naive ~3.3 min/query × 400 exceeds a kernel, so selective use only.
- **Learned de-novo generation**: bottom slots only, low-confidence molecules, oracle gate
  first. BRICS recombination is already rejected (0/23 oracle); do not reopen it.
- Neither mechanism is a primary score driver. If §3 works, these are tail gains.

## 7. Do-not-repeat list (each with its measured cost)

- Fusion-weight / prior / threshold tuning as a mechanism (v56–v67: eight attempts, no
  validated net improvement; public-split noise ~0.004 per flip).
- Popularity/vendor priors as primary ranker (v51: −0.001, vendor contamination).
- Unclamped physical promotion (v50: −0.004).
- Unconditional analog propagation (v53: −0.002; analog scoring peaks on near-duplicates
  of the donor analog while the truth is usually a derivative — the decoy trap; Class-2
  MRR falls 0.521 → 0.350 when PubChem isomers are added).
- Rigid multi-CE verification (v54: −0.004).
- Slot-reserved candidate injection (V35: −0.061).
- Forward reranking validated on random decoys (Phase 4.2: +0.0026 noise + D1 damage).
- BRICS recombination (0/23 oracle ceiling).
- Tautomer dedup as a primary mechanism (metric bookkeeping; dedup last).
- Changing retrieval geometry (measured near-optimal; narrowing to 3.0 ppm trades 2.8
  points of coverage for 9% fewer candidates — a bad deal when ordering is the problem).
- Tuning `lam` or any weight against the hidden Kaggle test.
- Quoting DC's absent rate as test coverage, or a channel-only MRR (0.493) as a
  leaderboard score (the 0.493 figure is channel-only, not a leaderboard score).

## 8. Frozen invariants (do not touch without a gated experiment)

- Retrieval geometry: 8.5 ppm / 30 ppm fallback / 20 ppm direct / ±200 Da analog.
- Reverted experiments guarded by tests (`tests/test_v31_residual_rule.py`):
  `W_FPNET_RESIDUAL=0.0`, `W_MS2DEEP_RESIDUAL=0.0`, `GBM = d6/it500/lr.03/leaf80/l2=1.0`,
  `SEEDS=(0,1,2,3)`, `W1_PRIORS=(0.35,0.45,0.55)`.
- Always go through `build_features()` — `assemble_features(analog_fp=None,
  analog_sim=None)` silently zeroes 8 of the 31 ranker inputs.
- Posterior residuals must be scale-invariant (deployed within-pool posterior spread
  0.082; an absolute residual spanning 0.83 reshuffled 397/400 and cost 0.052).
- `_rank_norm` of a constant vector returns 1.0, not 0.0.
- Scorer RDKit 2026.03.3 (`TautomerEnumerator().Canonicalize()` → InChIKey first 14).
- Kernel runs offline; RDKit installed by globbing `/kaggle/input/**/rdkit-*.whl`.
- `kaggle datasets create` skips sub-directories unless `--dir-mode zip` is passed.
- `artifacts/` is gitignored — everything must be rebuildable from `scripts/`.
- Scoring takes ~40–90 min after a run completes; poll `competition_submissions` by ref.
- Two Pythons on the PC: only the WindowsApps interpreter has numpy/pytest — always pass
  its full path (`C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe`).

## 9. Execution plan

1. **Harness first** (§2): wire the decomposition report + promotion rule + historical-sign
   gate into one script; run on PC against the current v70 control; record the baseline
   decomposition (membership / retrieval / ranking by class).
2. **Reranker v2.1** (§3): refresh negatives → add listwise MRR loss → train on Kaggle GPUs
   → evaluate on timsTOF ordering holdout + DC/D1 → wire into `rank_query` behind a flag.
3. **Coverage decision** (§4) as its own gated experiment, never bundled into a §3 submission.
4. **Selective mechanisms** (§5–§6) only after §3 lands or fails cleanly.
5. **Submission discipline**: 5/day budget reserved for gated promotions only; one mechanism
   per submission; every experiment recorded as `artifacts/validation/<name>.json` (never
   overwrite; negatives kept); no leakage ever (molecule-level splits, InChIKey14 identity).
6. **Authorship/approval**: nothing pushed to the repo or Kaggle without the user's per-item
   go-ahead; the design doc itself stays in this workspace until the user approves pushing it.

## 10. Decisions made here (so nothing stalls)

- Control = v70 (live best), not v55 (sign-gate reference only). Reason: v70 is the live
  best and the frontier arms build on its lineage.
- First build = harness + reranker v2.1 (retrain + wire), not a from-scratch model — the
  model already exists and is dead in `rank_query`.
- Today's two = v72 + v73 (separate track; blocked on v68 notebook / PC run + token fix).
- 0.70 stays a research target: this spec gives a credible path to beat the frontier, but
  no honest recipe for 0.70 exists in public evidence yet — the harness will measure how far
  §3 actually goes before anything bigger is promised.
