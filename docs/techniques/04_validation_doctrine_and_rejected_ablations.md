# Technique 04 — Validation Doctrine & Rejected Ablations Ledger

In blind molecular identification, **an uncalibrated local validation set actively misleads development** — three early local "wins" each cost `~0.05` on the Kaggle leaderboard, and five later `NP250` CV "wins" (`v151`–`v155`) all regressed (`-0.006` to `-0.012`). This chapter documents our corrected **`612`-NP validation doctrine** and preserves every negative experimental outcome.

---

## 1. Exposing Synthetic & Leaky Local Holdouts (`Enveda-180` & `NP250`)

Auditing why early local scores diverged sharply from Kaggle uncovered three root causes:

| Legacy Holdout Flaw | Local Claim | Kaggle Reality | Measured Forensic Cause |
|---|---:|---:|---|
| **`benchmark_v4_queries.parquet`** | `0.648` MRR | `0.314` (`v30`) | **73%** of queries had direct library hits and **52%** came from **`enveda-180`** (measured spectra of manufactured **synthetic drug-like compounds**, not natural products). |
| **`v31` / `v33` / `v35` promoted on v4** | `+0.006` to `+0.029` | `0.231`–`0.262` LB | Synthetic pool memorization & uncalibrated residual variances broke on test natural products. |
| **Historical `400`-row `timsTOF` holdout** | High transfer | Invalid proxy | Proven in [`timstof_training_feasibility_20261212.json`](../validation/timstof_training_feasibility_20261212.json) to be **100% `Enveda-180`** with **`33–35` exact gradient-training matches**. |
| **`v151`–`v155` promoted on `NP250`** | `+0.013` to `+0.029` | `-0.006` to `-0.012` LB | Small `250`-NP panel amplified public checkpoint overlap (`v155` loss `-0.012` matched sum of isolated losses). |

---

## 2. The Corrected `612`-Identity Natural Product (`NP`) Gate

Built in [`scripts/build_np_holdout_benchmark.py`](../../scripts/build_np_holdout_benchmark.py) strictly from **`enveda-np-examples` + `masaryk`** (`612` official NP identities per tier, **`580` identity-stable** after canonical tautomer auditing, matching competition precursor $m/z$, polarity, and multi-spectra density):

| Tier | Evidence Removed | Sub-Cohorts Also Monitored | Governance Rule |
|---|---|---|---|
| **`D1`** | None (query spectrum stays in library) | `all (612)`, `stable (580)` | **Safety Gate (`>0.85` MRR):** **Must NEVER regress** (catches broken shields / rank-1 damage). |
| **`D2`** | All reference spectra of truth removed | Same-formula subsets | **Class-2 Ordering Gate:** Tests analog + neural + forward physics when truth structure stays in pool. |
| **`DC`** | Coverage-calibrated (`~50%` truths masked out) | `canopus_absent_212`, `absent_stable_199` | **Primary Promotion Gate:** **Must improve cleanly (`95%` scaffold bootstrap > 0) AND `D1` must not regress.** |
| **`DX`** | Truth removed from base pools, supplied by `PubChemLite` | External coverage evaluation | Measures curated external retrieval quality independently of base-pool dilution. |

### Evidence Calibration Warning Documented in `AGENTS.md`
Even the corrected `612`-NP gate has strict interpretive boundaries we tracked explicitly:
1. **`DC` deletes truths synthetically (`~50%` coverage)**, so `DC` is a **ranking/mechanism quality gate**, NOT a measurement of true hidden test pool coverage (true timsTOF coverage was proven separately at **`93.94%`** across `1.15M` spectra).
2. **Source-Transfer Asymmetry (`CASMI_20261214.md`):** On `Choice79`, training on `Masaryk` and testing `Enveda NP` gained `+0.0605 D2`, whereas training `Enveda` and testing `Masaryk` dropped `-0.0027 D2` — proving cross-source transfer remains risky when models lean on `d_max` or source statistics.
3. **Why `Ens52MetaRanker` (`v164`) Succeeded Where `NP250` Failed:** `v164` removed `d_max` completely, enforced `truth_key` GroupKFold, beat `v163` across **all 12 slices (`+0.02987 DC / +0.06655 D2`, `canopus_absent_212 +0.02863 DC`)**, and subsequently jumped **`+0.021` on Kaggle's hidden Private LB (`0.370 -> 0.391`)** even when visible Public dipped `-0.011`.

---

## 3. Complete Archive of Rejected Experiments (`Keep Negative Results`)

Following our *"one mechanism per experiment; never delete negative results"* rule, every failed hypothesis is permanently recorded in [`docs/experiments.md`](../experiments.md) and [`docs/validation/`](../validation/):

| Rejected Candidate / Campaign | Exact Measured Delta & Failure Mode | Disposition & Automated Guard |
|---|---|---|
| **Unscaled Posterior Residuals (`v31`)** | `0.83` spread vs `0.082` base std reshuffled `397/400` queries; **LB `-0.052`** | **REJECTED** & locked forever (`W_FPNET_RESIDUAL=0.0`, `W_MS2DEEP_RESIDUAL=0.0` in [`tests/test_v31_residual_rule.py`](../../tests/test_v31_residual_rule.py)). |
| **Uncurated Pool Union (`v33`) & Slot Injection (`v35`)** | Curated `PubChemLite` diluted D2 (`0.698 -> 0.676`, `-0.022`); **LB `-0.057` / `-0.061`** | **REJECTED** (`USE_COVERAGE_EXPANSION = False`). |
| **`v141–v150` Uncalibrated `s2m_ct` / `D2` / `pc_runner`** | Broke PubChem margins & global `neural_ok.all()` dropout; **LB `0.462–0.502`** | **REJECTED** (fixed via per-row masking & `KEEP1` calibration in `v163`). |
| **`v151`, `v152`, `v155` Additive Synergy** | Local `NP250 +0.013..+0.029`, **Kaggle `-0.006` to `-0.012`** | **REJECTED** (proved `0.509` stack was saturated, triggering `v156` switch). |
| **`v157` Frontier `"0.530"` Superset** | `+NLC+C1+FCLC+SDR` on `v156`: **`0.508` Public (`-0.016`) / `0.363` Private** | **REJECTED** ([`v156_v157_scored_results.json`](../validation/v156_v157_scored_results.json)). |
| **6 `MIST` Variants (`Dec 12` Campaign)** | Modern CANOPUS RRF `DC .3724 -> .3637`, `D1 .8588 -> .8501`. Sparse MSG full-encoder `DC -.0249 / D1 -.0267` (`26` R1 dmg). Contrastive absent-212 `-.0143 DC`. Frozen projection `DC -.0054`. Caught **`515/612` overlap**. | **ALL 6 REJECTED** ([`casmi_campaign_20261212_final_result.json`](../validation/casmi_campaign_20261212_final_result.json); `_MIST_AVAILABLE = False`). |
| **`extlib2` (`GNPS-NIST14`, `Dec 14`)** | `3,359` unfiltered NIST14 rows under key14 blinding: **`-0.00148 DC / -0.00734 D2`** | **REJECTED** ([`swarm_upstream_audit_20261214.json`](../validation/swarm_upstream_audit_20261214.json)). |
| **`A3` (`PubChem PMID` fame + `formula_consensus`)** | `10.09x` PMID curated-fame bias; `formula_consensus` lost **`-0.00258 DC`** on `v164` | **REJECTED** ([`swarm_frontier_audit_20261214.json`](../validation/swarm_frontier_audit_20261214.json)). |
| **`E1` 4-Neural R1 Override & Direct `FIORA`/`Class3`** | `E1` on `v164` lost **`-0.00245 DC`**; `FIORA` added `+0.00016 DC` at `~5s/mol`; `Class3Net` added `+0.00070 DC` | **REJECTED** as unconstrained ranker (`Class3` retained strictly inside `v168` `margin >= 0.30` rescue). |

---

## 4. Reproducible Validation & Audit Trail Standards (`AGENTS.md` Doctrine)

To ensure every future contributor can audit or reproduce any result cleanly, our research workflow enforced five non-negotiable standards:
1. **Immutable JSON Receipts:** Every experiment (`KEEP` or `REJECT`) writes a dated JSON artifact (e.g., `docs/validation/v163_d2_swap_gate_20261214.json`, `casmi_campaign_20261212_final_result.json`) logging exact cohort sizes (`n=612` / `n=580`), paired 95% scaffold bootstrap confidence intervals, Recall@{1, 5, 10, 25, 100, 500}, and Rank-1 rescues separated from Rank-1 damages.
2. **Oracle-Ceiling Before Full Implementation:** High-complexity mechanisms (such as `ICEBERG/GLACIER` forward re-ranking or formula-group contrastive overlays) are tested first against oracle pools before spending engineering budget wiring full inference cells.
3. **One Mechanism Per Experiment:** Isolating single-factor arms (`v151`, `v152`, `v153`, `v154` vs combined `v155`; `v162` vs `v163` vs `v164`) prevented credit misattribution and exposed negative interactions immediately.
4. **Training-Overlap & Source Audits:** Before deploying any pretrained checkpoint (`MIST`, `MassSpecGym`, `Enveda-180`), we audited raw `InChIKey-14` intersections (`timstof_training_feasibility_20261212.json`, `mist2026_msg_v2_known_measured_overlap_20261212.json`) so source leakage could never masquerade as generalization.
5. **Commit Integrity & Anti-Quick-Save Checks:** Never trust `status == COMPLETE` alone; every remote submission (`v162`, `v163`, `v164`, `v168`, `v169`) must pass downloaded `submission.csv` (`400` rows) checksum + Cell 39 self-test log assertions before submitting.

### Key Takeaway
Saying **"no"** cleanly to ~20 tempting local "improvements" (`MIST` ×6, `v31`, `v33`, `v151–v155`, `v157`, `extlib2`, `A3`, `E1`) is what kept the final **`v164` (`0.391` Private LB)** pipeline lean, generalizable, and bug-free.

---

## 5. Cohort Design & Statistical Controls Inside the `612`-NP Benchmark

Every candidate change evaluated on [`scripts/build_np_holdout_benchmark.py`](../../scripts/build_np_holdout_benchmark.py) passes through **four nested slices** across each of the three evaluation tiers (`DC`, `D1`, `D2`):
1. **`all (n = 612)`:** Full natural-product population sampled from `enveda-np-examples` + `masaryk`, closely matching Kaggle's spectra-per-molecule density, precursor $m/z$ distribution, and positive/negative polarity split.
2. **`identity_stable (n = 580)`:** Removes `32` molecules exhibiting edge-case canonical InChIKey-14 shifts or kekulization ambiguity across RDKit releases, guaranteeing clean identity attribution.
3. **`canopus_absent_212 (n = 212)` & `canopus_absent_stable_199 (n = 199)`:** Strictly masks out molecules present in CANOPUS / public MS/MS training repositories, directly testing blind **unseen chemical novelty** where memorized checkpoints cannot cheat.

### Statistical Hypothesis Testing Protocol
- **Paired Scaffold Bootstrap (`95% CI`):** Rather than molecule-level i.i.d. bootstrapping (which inflates confidence when multiple isomers share a scaffold), confidence intervals are resampled over **generic Murcko scaffolds**, requiring the lower 95% bound on `DC` to clear `0` without regressing `D1`.
- **Decomposed Rescue vs. Damage Ledger:** Every model report explicitly records `2->1`, `3->1`, `4->1`, `5->1`, and `6..25->1` Rank-1 promotions separately from Rank-1 demotions (`rank1_damage`), ensuring high aggregate MRR never hides fragile Rank-1 behavior.
- **Zero-Regression Regression Tests:** Critical historical lessons (`W_FPNET_RESIDUAL = 0.0`, `W_MS2DEEP_RESIDUAL = 0.0`, frozen retrieval geometry `8.5 / 30 / 20 ppm / ±200 Da`, exact seed/hyperparameter locks) remain enforced in automated CI (`tests/test_v31_residual_rule.py`, `tests/test_challenger_pipeline_m1.py`).

---

## 6. How to Explain Our Validation & Rejection Discipline

> **Concise Interview Explanation:** *"Early in CASMI 2026 we discovered that standard local CV (`0.648` MRR) and raw historical timsTOF splits were dominated by synthetic `Enveda-180` drug compounds and overlapping library hits, causing local gains to drop `-0.05` on Kaggle. We rebuilt validation from scratch around a leak-audited `612`-NP benchmark (`DC/D1/D2` + CANOPUS-absent cohorts + scaffold bootstrapping) and a non-circular `1.15M`-spectrum timsTOF audit. That strict gate let us reject ~20 overfitting hypotheses (including 6 MIST variants and additive stacking) and confidently deploy `v164` (`Ens52` without `d_max`), which lifted Private LB `+0.021` (`0.370 -> 0.391`) even when noisy Public dropped `-0.011`."*


