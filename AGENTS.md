# AGENTS.md

## Evidence correction — 2026-12-14 (supersedes conflicting historical notes below)

- Enveda-180 contains **measured spectra of manufactured drug-like compounds**, not simulated spectra. See the [authors' acquisition/extraction pipeline](https://github.com/enveda/enveda-180) and [Zenodo release](https://zenodo.org/records/21211983). All 400 historical raw timsTOF holdout records are Enveda-180; their instrument label does not establish NP or unseen-domain validation. The [source/overlap audit](artifacts/validation/timstof_training_feasibility_20261212.json) found 33 literal gradient-training matches and an official-identity gradient-overlap bound of 33–35, so those results also do not establish unseen generalization.
- Kaggle [confirmed 0.532](artifacts/validation/v162_official_20261214.json) for `casmi26-v162-iter17-control` v1, ref `59848555`, COMPLETE. This improved the previous best by 0.008. The [18:43 UTC snapshot](artifacts/validation/v169_status_20261214T184343Z.json) shows rank 1,870 / 7,400 and a leader at 0.595, a gap of 0.063. Preserve earlier snapshots as historical observations.
- Approved project interpreters are `venv/Scripts/python.exe` for CPU work and `venv_gpu/Scripts/python.exe` for verified CUDA work. These supersede the old WindowsApps-only command requirement. Keep the managed DSH runtime unchanged.
- Five fixed MIST overlays and a sixth sparse full-encoder MSG adaptation remain REJECTED. The latter lost 0.024856 DC and 0.026710 D1 MRR@25. The corrected NP gate contains 612 official identities per tier and 580 identity-stable rows. The 12-model ranks 2–25 scorer gained +0.003388/+0.003420/+0.006483 on DC/D1/D2 without moving rank 1. The [control receipt](artifacts/validation/casmi_iter17_combined_20261214.json) reconciles the official result and local evidence.
- Choice79 (v169) is the preferred local first-choice candidate. The [reserved GPU replay](artifacts/validation/v169_offline_lock_20261214.json) gained +0.055819/+0.025089/+0.100956 on DC/D1/D2 against the same local v162 proxy. Keep the 125 reserved identities and their overlapping scaffolds, formulas and top-25 identities outside all new fits. Source transfer was asymmetric. These gains cannot be added to the public score. Check the [December 14 report](docs/CASMI_20261214.md) and dated receipts before any further submission.
- Kaggle [accepted Choice79 CPU v2](artifacts/validation/v169_cpu_v2_submission_confirmed_20261214T200747Z.json) at 20:07:49 UTC on December 14, ref `59885817`, script version `382875597`. Its [submission record](artifacts/validation/v169_outcome_59885817_20261214T201707Z.json) preserves the initial PENDING response. Check the existing reference for scoring. The 400-row visible smoke includes 388 placeholders and must never be submitted directly.

CASMI 2026 — MS/MS → molecular structure identification.
Kaggle: `enveda-CASMI26-molecule-id-mass-spectra` (code competition).
Metric: **MRR@25**, up to 25 `;`-joined SMILES per `molecule_id`.
Scorer identity: RDKit **2026.03.3** `TautomerEnumerator().Canonicalize()` → InChIKey **first 14 chars**.

- Historical best on December 6, superseded by v162, was **0.524** (v156, `abhishek6545/casmi26-v156-frontier-0-524-replay`,
  submission refs `59421298` / `59421303`). Rank **568 / 6,996** teams (2026-12-06).
  This is a faithful replay of the public frontier lineage V66AG (0.517) → omer 0.524.
  - **Do not tune the v140 stack further.** It is saturated: 0.509 reproduced identically
    across v136–v140 and v153, and v151–v155 all lost on the LB while local CV claimed
    +0.013…+0.029. Swapping lineage (not reweighting) is what produced +0.015.
  - The historical estimate of a 0.524–0.526 ceiling was disproved by v162. v157, the advertised "0.530" superset
    (+NLC+C1+FCLC+SDR), scored **0.508** — the extra stages are net harmful and the 0.530
    claim does not reproduce. Further frontier variants are worth ≤0.002 and are noise
    against a ~125-molecule public board.
  - Leaderboard (checked 2026-12-06): top **0.575** (2 teams), only 10 teams ≥0.55.
    Gap to first is 0.051 and cannot come from any public variant. It requires solving the
    **weak group** — 270 of 400 visible molecules (67.5%) with no library cosine ≥0.825 in
    positive mode, where every public mechanism including the virtual NP tier scores ~0.
    That is de-novo/Class-3 capability, not ranking.
- North star: **0.70 MRR@25** as a research target, not a leaderboard claim. Treat it as
  the objective for genuine identification capability; let measured evidence choose the route.
- Scope is CASMI only (spectra, structures, retrieval, ranking, validation, Kaggle
  packaging). Do not drift into unrelated engineering. Read `docs/experiments.md` for phase history.

---

## Research ladder (priority order; re-order only on evidence)

1. Validation validity → 2. candidate coverage → 3. molecule-level multi-spectrum
   evidence → 4. isomer/connectivity discrimination → 5. Class-2 generalization →
6. Class-3/de-novo capability → 7. rank-1 accuracy → 8. MRR@25.
Tune hyperparameters last. A change that moves a trustworthy hard holdout toward
0.70 is progress even before it transfers; a change that only lifts an easy local
number is not.

## Validation doctrine (read before changing anything)

**The old benchmark lies.** `artifacts/v3_clean/benchmark_v4_queries.parquet` scores
**0.648** locally while Kaggle scores **0.314**. It reported three changes as wins;
each cost ~0.05 on the leaderboard:

| change | local | Kaggle |
|---|---|---|
| union candidate retrieval | better | 0.231 |
| posterior residuals (FPNet + MS2Deep) | +0.029 | 0.262 |
| GBDT hyperparameter retune | +0.006 | 0.255 |

Cause: 73% of its queries have a direct library hit, and 52% come from
`enveda-180`, the **synthetic drug-like** library. The competition is natural products.

**Replacement gate** — `scripts/build_np_holdout_benchmark.py`, population
`enveda-np-examples` + `masaryk` (613 NP structures; matches the competition on
spectra-per-molecule, precursor m/z and polarity). Tiers, each removing more evidence:

| tier | evidence removed | MRR@25 | in-pool |
|---|---|---|---|
| D1 | none (degenerate: query spectrum is in the library) | 0.826 | 0.995 |
| D2 | all reference spectra of the truth | 0.698 | 0.995 |
| D3 | + every same-formula isomer | 0.675 | 0.995 |
| D4 | + truth removed from pool | 0.000 | 0.000 |
| **DC** | **coverage-calibrated (the gate)** | **0.3151** | 0.472 |
| DX | truth dropped from base sources, coverage source may supply it | 0.698 | 0.950 |

Layers A/B/C (450/70/36 queries) still exist for mechanism checks; D-tiers are the
development gate. **Promotion rule: DC must improve and D1 must not regress.** Never
promote an ordering change, ranker hyperparameter or score-fusion weight on the old
Layer A. Mechanism questions ("does this find more true structures?") transfer;
ordering questions ("does this reweight candidates better?") do not.

**"Coverage-bound, not ordering-bound" — RETRACTED (2026-12-07).** In DC, `Recall@25` (0.462)
already equals pool coverage (0.472), and `Recall@500` does not exceed it. MRR@25 ≤ pool
coverage, so within DC ranking work has no headroom. **But DC is circular on this point:** it
was built by deleting 52.8% of the truths from the pool, so it manufactures the very coverage
ceiling it then measures. The non-circular measurement
(`docs/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md`, 1,154,969 timsTOF spectra) gives **93.94%**
coverage, i.e. the truth is almost always already in the pool. The binding constraint is
**isomer ordering** — 65% of audited errors are constitutional/regio isomers, and the top
failure mode (33%) is a decoy carrying a mid-strength library hit (d_max 0.3–0.81) displacing
a truth with none. Do not use the DC coverage ceiling to argue that ranking has no headroom;
use it only as a ranking-quality gate.

## Experiment rules

- **One mechanism per experiment.** Freeze the baseline, add one change, evaluate,
  compare, then combine. Parallel branches must stay isolated and reproducible.
- **Oracle-ceiling first for big bets.** Inject the truth into the pool (ordering
  ceiling) or give the model truth + nearest isomers (discrimination ceiling) *before*
  building the full mechanism. This separates retrieval vs ranking vs discrimination.
- **Report rescues and damage separately** for any ranking change: counts of
  2→1, 3→1, 4→1, 5→1 rescues and rank-1 → worse damages, plus R@1/R@5/R@25/MRR@25
  on DC and D1. Never tune fusion weights against the hidden test.
- **Record every experiment** as `artifacts/validation/<name>.json` (never overwrite;
  negatives are kept, e.g. `negative_result_v31_posterior_residuals.json`) with:
  baseline, change, cohort sizes, leakage controls, candidate coverage, Recall@{1,5,
  10,25,100,500}, MRR@25, rank distribution, kernel version + submission ref if
  submitted, Kaggle score, conclusion, KEEP/REJECT.
- **No leakage, ever.** A higher local score from overlap, contamination, tautomer
  leakage or preprocessing mismatch is a failed experiment, not a win.

---

## Commands

```powershell
# Interpreter: MUST use this one. See gotcha below.
$PY = 'C:\Users\ak612\AppData\Local\Microsoft\WindowsApps\python.exe'

& $PY scripts\build_sota_submission_kernel.py      # regenerate kaggle_submission_kernel/ (required before every push)
& $PY -m pytest -q -p no:cacheprovider tests      # 422 tests, ~2 min
```

Single-file iteration (full collection is slow — heavy imports):
```powershell
& $PY -m pytest -q -p no:cacheprovider tests/test_hard_holdout.py
```

```powershell
kaggle kernels push -p kaggle_submission_kernel
kaggle kernels status abhishek6545/casmi26-sota-meta-ranker
kaggle kernels logs   -f abhishek6545/casmi26-sota-meta-ranker
kaggle kernels output abhishek6545/casmi26-sota-meta-ranker -p artifacts\kernel_out_vNN
```

Submit (no CLI equivalent for pinned kernel versions — use the API):
```python
api.competition_submit_code(file_name='submission.csv', competition='enveda-CASMI26-molecule-id-mass-spectra',
                            kernel='abhishek6545/casmi26-sota-meta-ranker', kernel_version=N, message='...')
```
Scoring takes ~40–90 min after a run completes; poll `competition_submissions` by `ref`.

No lint or typecheck config exists (no `pyproject.toml`); `.ruff_cache/` and
`.mypy_cache/` are stale leftovers. `pytest.ini` sets `testpaths = tests`.

---

## Gotchas that will bite you

- **Dataset mounts are LIVE — the base pool is not pinned.** Kernel runs resolve dataset
  versions at execution time. On 2026-10-18 the default pool silently moved from 774,943
  (COCONUT 436,389 + BIO-add 62,744 + novel 275,810) to **788,589** (534,822 + 98,433 +
  253,767). All v36–v40 decomposition scores and every future push ride the refreshed pool;
  the 774,943-era comparator is v32 (0.451). The pure control measuring the shift is
  `abhishek6545/casmi26-apex-v41-control` (byte-identical v32 recipe, fresh push; see
  `artifacts/validation/pool_refresh_observation_20261018.json`). Check
  `artifacts/ref_logs/our_*.log` "pool N structures" before comparing any two scores.
- **Two Pythons.** `C:\Users\ak612\AppData\Local\Programs\Python\Python312\python.exe`
  exists but has **no numpy, no pytest**. The working interpreter is the WindowsApps one above
  (numpy 2.1.3). `Get-Command python` may return the wrong one — always pass the full path,
  especially for `Start-Process` background runs (a detached run silently died on `ModuleNotFoundError`).
- **`assemble_features(analog_fp=None, analog_sim=None)` silently zeroes 8 of the 31
  ranker inputs** (analog_score, analog_top_sim, analog_rank, analog_diff, has_analog,
  three cross terms). The public ranker was trained with that block populated. Always go
  through `build_features()` in `scripts/build_hard_holdout_benchmark.py`.
- **Posterior residuals must be scale-invariant.** The deployed within-pool posterior
  spread is **0.082**. An absolute residual spanning 0.83 (10× spread) reshuffled
  397/400 rankings and cost 0.052. Express any residual in units of `std(posterior)`
  or make it zero-sum within the pool.
- **`_rank_norm` of a constant vector returns 1.0, not 0.0** (`argsort(argsort(x))`).
- **Retrieval geometry is frozen**: 8.5 ppm window / 30 ppm fallback / 20 ppm direct /
  ±200 Da analog. The public ranker was trained under it; changing it invalidates scores.
- **Reverted experiments are guarded by tests** (`tests/test_v31_residual_rule.py`) and must
  stay reverted: `W_FPNET_RESIDUAL=0.0`, `W_MS2DEEP_RESIDUAL=0.0`,
  `GBM = d6/it500/lr.03/leaf80/l2=1.0`, `SEEDS=(0,1,2,3)`, `W1_PRIORS=(0.35,0.45,0.55)`.
- **`artifacts/` is gitignored**, along with `*.parquet`, `*.pt`, `*.pkl`, `*.npy`,
  `dataset/`, `kaggle_submission_kernel/`. Nothing under `artifacts/` is version-controlled;
  it must be rebuildable from `scripts/`.
- Kernel runs **offline**: RDKit is installed by globbing `/kaggle/input/**/rdkit-*.whl`.
- `kaggle datasets create` **skips sub-directories** unless you pass `--dir-mode zip`.

---

## Layout

- `scripts/build_sota_submission_kernel.py` — single source of truth for the kernel.
  Emits `kaggle_submission_kernel/submission_script.py` + `kernel-metadata.json`.
  **The `kaggle_submission_kernel/` copy is generated — edit the builder, never the copy.**
- `scripts/build_hard_holdout_benchmark.py` — shared holdout machinery (tier masking,
  `AnalogIndex`, `build_features`, `metrics_for`). Imported by the NP benchmark; do not
  run it as the primary gate.
- `scripts/build_np_holdout_benchmark.py` — the calibrated gate. `--tiers`, `--curated`,
  `--coverage` control the run.
- `scripts/curate_pubchemlite_coverage.py` — coverage-source curation and audit.
- `src/{core,data,inference,models,search}` — library code; `src/models/fpnet.py`,
  `src/models/ms2deepscore_engine.py` are the learned channels.
- `artifacts/ref_kernels/`, `artifacts/ref_datasets/` — pulled competitor notebooks and
  third-party model packages (read-only reference).
- `docs/{architecture,experiments,validation}.md`, `artifacts/validation/*.json` — the
  experiment record. Negative results are recorded, not deleted.

## Models (provenance-corrected)

- **Deployed ranker is 31-feature** (`N_FEAT = 31` in the builder; 12 bagged rankers on
  `rank_train.npz`). The "36-feature" GBDT belongs to the older V25 lineage
  (`scripts/build_v25_kernel.py`) and is **not** what ships.
- **Deployed FPNet ensemble is 6 models** (3 single + 3 merged), loaded in the kernel by
  globbing `/kaggle/input/**/fp_*.pt`. Only 4 exist locally
  (`artifacts/fp_models/{fp_single_aug,fp_single_s2,fp_merged_m1,fp_merged_m2}.pt`);
  `fp_single_big.pt` (d=640, 8 layers) and `fp_merged_m1b.pt` come from the
  `prvsiyan/casmi26-fp-models-v6` Kaggle dataset. **`fp_single_32.pt` does not exist
  anywhere — do not reference it.**
- **MS2Deep conditional shield is live** (`ms2deep_candidate_scores`,
  `min_direct=0.5`, wired into scoring); only the *additive residuals* were reverted.
  Checkpoint: `artifacts/ms2deepscore/ms2deepscore_clean_library.pt`, attached as the
  `abhishek6545/casmi26-ms2deepscore` dataset.

---

## Coverage source (validated, currently DISABLED)

`artifacts/coverage/pubchemlite_curated.parquet` — 113,323 structures, 5.0 MB.
Source: PubChemLite for Exposomics + CCSbase, `https://doi.org/10.5281/zenodo.22143470`,
file `PubChemLite_CCSbase_20260828.csv`, md5 `1dff8bab775b29b4fb5a51239c72a80c`.
The 224 MB CSV is **not committed**; re-download and pass its path as `argv[1]`.

Curation (`AnnoTypeCount >= 2`, single-component, 100–1300 Da, dedup on first InChIKey
block) keeps 24% of the source. Measured:

- **DX tier: coverage 0.472 → 0.950** of natural products absent from COCONUT/TRAIN/ChEBI,
  at MRR 0.698 / R@1 0.583 — ordering quality preserved, so this is real coverage, not
  a lucky reorder.
- Dilution cost with proper dedup: D2 0.6980 → 0.6757 (**−0.022**), median candidates per
  8.5 ppm window 60 → 64 (**+2**).

**Status: `USE_COVERAGE_EXPANSION = False`.** A kernel run with it on (v33,
828,724-structure pool) completed cleanly, but the flag was switched back off pending
a promotion decision under the DC/D1 rule — a naive DC re-run cannot express the
benefit (see trap below), and dilution is real. The `abhishek6545/casmi26-coverage-pubchemlite`
dataset stays attached to the kernel metadata so re-enabling is a one-flag change.

Runs are kept separate so the three D2 numbers are not confused:
`np_holdout_metrics_BASELINE.json` (no expansion), `np_holdout_metrics_DX.json`
(`--tiers DX,D2 --curated ...`, and its D2 of 0.5267 is an artifact of
`keep_all_curated=True` duplicating every key — ignore it).

**Known trap:** `load_pool_with_coverage` deduplicates curated rows against the base pool,
which deletes exactly the entry the DX tier needs (the truth removed from base sources but
supplied by PubChemLite). Pass `keep_all_curated=True` when DX is in `--tiers`.

---

## ICEBERG 2.1 / GLACIER (downloaded, not yet integrated)

`artifacts/ref_datasets/iceberg/` (ICEBERG 2.1, MassSpecGym `msg_all`: `ckpt/gen.pt` +
`ckpt/inten.pt`) and `artifacts/ref_datasets/glacier/` (GLACIER, `ckpt/glacier.pt`).
Upstream `coleygroup/ms-pred`; GLACIER ~70% top-1 retrieval on MassSpecGym vs ICEBERG 2.0
64%, and ~8× faster.

Contract (from the packaged READMEs): predict the candidate's MS/MS at each covered query
spectrum's **adduct / instrument / 5 eV CE bucket**; score = **mean entropy similarity**
(query vs prediction) over the molecule's covered spectra. Intended use is a post-ranker
**same-formula group** re-scorer, slot-preserving: `z(ranker) + 0.5·z(ice) + 0.5·z(gl)`,
`lam=0.5`, `top_n=60` retains ~97% of the full-group gain.

Audit before trusting it:

- **RDKit version is a hard constraint.** The runner requires RDKit **2025.03.6 exactly**
  and refuses anything else, because 2026.03 kekulizes differently and changes predictions.
  Wheels ship as `*.whl.ice` deliberately, so the kernel's `rdkit-*.whl` glob (2026.03)
  cannot pick them up. Verify both RDKit versions coexist before enabling.
- Coverage is limited to `[M+H]+` / `[M+Na]+`, positive mode. 68/400 test molecules
  (17%) have no covered spectrum at all (primary `[M-H]-`×59, `[M+CH2O2-H]-`×6,
  `[M+NH4]+`×3), so those get no prediction; 332/400 molecules and 981/1213
  spectra are covered.
- Budget ~2700 s, ~5 GB GPU at `bs 96` (ICEBERG) / `bs 32` (GLACIER); unreachable molecules
  keep null scores and fall back to ranker order.
- Leakage risk: MassSpecGym is GNPS-derived and our reference library includes GNPS.
- Both runners never raise — they emit null scores and exit 0, so a silent all-null run
  looks like "no effect". Check `out.json.meta.json`.

Evaluate any variant on **DC and D1** only, and report rescues (2→1, 3→1, 4→1, 5→1) plus
rank-1 damage separately. Do not tune `lam` against the hidden Kaggle test.

**Phase 4.2 result (REJECTED, 2026-10-06):** oracle ceiling is real (ICE 26/30 and
GLACIER 26/30 top-1 vs 9 random same-formula decoys), but on the ranker's actual
top confusions forward scores prefer truth only 7-8/29 (~25%, near chance) —
random decoys are far easier than pre-filtered near-misses. Best fused effect
+0.0026 DC (B_top5+ICE, 1 rescue / 0 damage), below noise; GLACIER adds nothing
over ICEBERG; most arms show D1 damage. Windows staging recipe (swap only the
RDKit wheel for genuine PyPI 2025.3.6) and the oracle harness are reusable.
See `negative_result_phase42_forward_rerank.json`.

---

## Leaderboard reality + what competitors actually measure

**Leaderboard (checked 2026-10-06): top is 0.473**, dense field 0.42–0.47. Our V30
(0.314) is well below that field, which means the deficit is systematic, not
incremental. Any later note claiming the leader was ~0.332 was wrong.

**The competition score is approximately a weighted mix of two regimes.** From
`artifacts/ref_kernels/denpugovkin_...`, using prvsiyan's calibration
`0.162·Class1 + 0.220·Class2` on `enveda-np-examples` (the only held-out timsTOF
set):

| system | Class-1 | Class-2 | predicted LB |
|---|---|---|---|
| prvsiyan public 31 features | 0.852 | 0.644 | 0.280 |
| + adduct-shifted/mean/count library block | 0.872 | 0.655 | 0.285 |

- **Class-1** (truth has a library spectrum): library 0.930 → **adduct-shifted
  library 0.938**. Shifting by adduct beats naive direct matching.
- **Class-2** (no library spectrum for the truth): analog 0.524 → **same-polarity
  analog 0.532**; public fingerprint model alone only 0.493; MetFrag-lite 0.243.
- Dead end they measured: DreaMS embeddings as an analog channel tie the
  classical mass-shifted search (0.58 vs 0.57–0.63) and help only Class-1.
- Best *reported LB* among local notebooks is **0.358** (kozykappa); denpugovkin's
  parent is 0.341. The 0.493 figure in that notebook is a **channel-only** MRR,
  NOT a leaderboard score — do not quote it as one.

**Implication:** the public 31-feature ranker caps out near LB 0.28. Reaching the
0.42–0.47 field requires gains concentrated in **Class-2** (no library hit for the
truth), not in ranking polish. The small verified wins available (adduct-shifted
library +0.008 Class-1, same-polarity analog +0.008) are real but worth ~+0.01 LB
combined — nowhere near the +0.16 needed. Note our V30 at 0.314 already exceeds
the public-features baseline of 0.280.

## ORDERING is the bottleneck, not coverage — DC was circular (2026-10-06)

**This overturns the previous section. Verify with
`artifacts/validation/coverage_noncircular_timsTOF.json` before trusting any
coverage argument.**

`train.parquet` ships **1,154,969 timsTOF rows** — the same instrument as the
hidden test set (100% timsTOF) — each with a known structure and a
ground-truth `precursor_error_ppm` column. Measuring truth-capture on that
population is **not** circular, because nothing is tuned against any score:

| window (half-width) | truth capture | candidates/molecule |
|---|---|---|
| 2.00 ppm | 0.72 | 66 |
| 3.00 ppm | 0.91 | 86 |
| **4.25 ppm (shipped)** | **0.939** | **95** |
| 6.00 ppm | 0.942 (pool ceiling) | 111 |

**Coverage is ~94%, not ~43%.** The candidate pool contains the true structure
for essentially every test-instrument molecule. The entire earlier
"coverage-limited, ordering is closed" conclusion came from DC, whose absent-rate
was a hand-set parameter — reasoning in a circle.

Consequence: with 0.94 coverage and a 0.314 score, the mean rank of correct
answers is **~3.0** (0.314 / 0.94). Targets are explicit — mean rank **~2.0**
for a 0.47-equivalent, **~1.9** for 0.50. This is a well-defined ordering
problem, not an unreachable wall.

**Why nine ordering experiments looked useless:** DC's present-truth mean rank is
1.37, far better than the ~3.0 the real score implies. DC's cohort
(enveda-np-examples / masaryk) is what our libraries were built around, so it is
an *easy* population that hides real headroom. Use
`artifacts/timstoof_holdout/` (400 molecules, **median 99 candidates = exact
competition crowding**, built by `scripts/build_timstoof_ordering_holdout.py`)
for ordering questions.

**Do NOT change retrieval geometry.** Measured, both are already near-optimal:
- `PPM_OFFSET = 1.4` vs a polarity-aware offset (positive +0.72, negative +2.01):
  delta capture **+0.0006** at 4.25 ppm and **−0.0287** at 3.0 ppm. The published
  "+1.5 ppm offset" claim is real but already implemented.
- Narrowing to 3.0 ppm to cut distractors: capture 0.9125 vs 0.9401 for 9% fewer
  candidates. With ordering far below coverage, trading 2.8 points of coverage
  for fewer distractors is a bad deal.

**Independent confirmation of the V33/V35 failures:** kitopl's CASMI-2026 pool
notes cite prvsiyan's measurement that Class-2 MRR falls **0.521 → 0.350** when
PubChem isomers are added (0.337 even admitting only the top 10). Mechanism:
analog scoring peaks on near-duplicates of the donor analog, while the true
molecule is usually a *derivative*, so a large isomer set floods the top with
near-duplicates. This matches our 0.254 / 0.253 exactly.

**Independent confirmation of the class split:** ~16% of the test set has a
reference spectrum in the training libraries (we measured 55/400 = 13.75% with
`d_max >= 0.9`). So **~84% is Class-2**, which is why Class-2 dominates the
score and why the analog/fingerprint channels matter most.

## Ordering exhausted + Class-3 generation is dead (2026-10-06)

**The metric is coverage-limited on the DC proxy — but read the caveat first.**
On the DC gate: 50.8% of molecules have their truth **absent from the candidate
pool**; where the truth *is* present it already sits at mean rank **1.37** with a
0.588 rank-1 rate, and exactly **one** molecule is in-pool but below rank 25.

**CIRCULARITY WARNING (corrected 2026-10-06).** That 50.8% absent-rate is a
*construction parameter*, not a measurement: DC deletes a fixed, hash-stable
fraction of truths (`drop_truth = stable_fraction(...) < args.coverage`), and
that fraction was chosen to reproduce the Kaggle score. Reporting it as the
*explanation* of the score is circular. It does NOT establish that the hidden
test set is coverage-limited. Two hypotheses both fit 0.314: low coverage (~0.43)
with good ordering (rank 1.37 when present), or high coverage (~0.90) with
mediocre ordering (~2.9). **Test-set coverage is unknown.** The ordering
observation survives (it is conditioned on truth presence, which DC does not
control); the "coverage is the proven bottleneck" claim does not.

**Ordering is closed *on the DC proxy* — treat that as provisional.**
Eight directions measured (residuals, GBDT retune, full pool merge, gated tail
rescue, forward rerank, late aggregation, cross-spectrum consistency, support
count). Best net effect `+0.004` with paired D1 damage; nothing shippable.
Do not open another ordering thread — a change that lifts DC while damaging D1
is a regime tradeoff, not a win. See `negative_result_e_consistency.json`.

**Class-3 via BRICS fragment recombination: REJECTED with a 0.0 oracle ceiling.**
Oracle test (hand the generator the truth's own BRICS fragment set, then attempt
closed-shell closure) reconstructs **0/23**. 21/23 never reach assembly because a
fragment of the truth is missing from the seed vocabulary; the 2 that assemble
produce no valid structure. With a 0.0 ceiling, no amount of spectral scoring,
ranking, or candidate budget can rescue the mechanism.
See `negative_result_e_denovo_generator_oracle.json`.

**Withdrawn claim:** an earlier "83% fragment-generatable" figure
(BRICS coverage ≥ 0.5) is **not** generatability. It asked whether each *stripped*
truth fragment occurs as a substructure somewhere in the seeds, which is far weaker
than the real requirement — the complete truth fragment set being simultaneously
available and closeable. Fragment substructure coverage must never be banked as
generation capability.

Consequence: reaching 0.70 requires a learned structure generator or a
formula+fragment-mass-constrained enumerator (MassSpecGym-style), not
library-seeded recombination. Remaining honest routes are narrow; say so plainly
rather than shipping sub-noise ordering changes.

### Slot-reserved candidate injection is NOT MRR-neutral (V35, REJECTED)

V35 rebuilt V33's coverage expansion correctly: the curated tail became a
**separate** FPNet-scored channel, filtered to key14s absent from the base list,
merged at reserved slots `[4,8,12,16,20]`, gated on library-match confidence
`< 0.9` (not ranker margin — that was V34's mistake, it fired 0/598 times).
Mechanically it worked exactly as designed: 147/400 molecules byte-identical,
**rank-1 unchanged in all 400**, changes confined to slots 4-25.

**It still scored 0.253** (ref `56867412`), matching V33's 0.254 and costing
−0.061 against V30.

The error was mine, and it is worth recording precisely because the test suite
"passed". I asserted exposure was confined to ranks 21–25. That is false:
**MRR is sensitive to displacement at every rank in 1..25.** Reserved slots push a
base truth from rank 4 to 5 (0.25 → 0.20), 8 to 10, 12 to 14, 20 to 25. Displacing
rank *r* by one costs `1/(r·(r+1))` = 0.05 at r=4 but 0.0024 at r=20, and priced
correctly across a typical rank distribution the reservation is expensive over the
whole 4–20 band, not just the tail. My break-even estimate (17.4%) inherited the
same error.

Rule: a test asserting "exposure is confined to the tail" is asserting the
hypothesis, not the property. Price injection as
`sum over injected (gain - displaced loss)` at every rank, never by
eviction-count alone. Preserving rank-1 and byte-identity proves the mechanism
works; it does **not** prove the economics work.

### RDKit 2026.03 API traps hit while doing this

- `rdMolDescriptors.GetMurckoDecomposition` **does not exist**; use
  `rdkit.Chem.Scaffolds.MurckoScaffold.GetScaffoldForMol`.
- BRICS fragments carry `[*]` attachment atoms whose `dummyLabel` is the literal
  string `'*'` on every one — labels are **not** complementary partner keys. Do not
  build a label-pairing index from them. Strip dummies (`RWMol.RemoveAtom`) before
  substructure queries, or coverage is 0 by construction.
- `RemoveAtom` exists on `RWMol`, not `Mol`. Call it on the RWMol and
  `.GetMol()` afterwards.
- **Never wrap chemistry-API calls in a bare `except Exception`.** Four consecutive
  fake `0.000` results in this work came from swallowed `AttributeError`s being
  reported as "no signal". Let the traceback surface; a suspiciously round zero is
  a bug until proven otherwise.
