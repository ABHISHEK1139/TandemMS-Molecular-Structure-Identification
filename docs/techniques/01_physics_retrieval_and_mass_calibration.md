# Technique 01 — Physics Calibration, Candidate Retrieval & Pool Architecture

This guide explains **how raw Bruker timsTOF MS/MS spectra become canonicalized candidate lists** across all Top 5 models (`v153–v164`) and why pool construction, adduct neutralization, and exact tautomer parity underpin every later stage (`0.119 -> 0.532 Public / 0.391 Private`).

---

## 1. Exact Competition Identity & Canonicalization Parity

CASMI 2026 evaluates up to `25` semicolon-joined SMILES strings per `molecule_id` using **MRR@25** after normalizing every structure through:
```python
RDKit 2026.03.3 -> Chem.MolStandardize.rdMolStandardize.TautomerEnumerator().Canonicalize(mol) -> InChIKey[:14]
```

### Why Version-Exact Tautomer Deduplication Matters
1. **Top-25 Slot Preservation:** Natural products frequently exhibit keto-enol, lactam-lactim, and imidazole tautomerism. Submitting two distinct tautomeric SMILES sharing the same 14-character skeletal InChIKey block wastes a rank slot inside `1..25` — pushing downstream valid isomers out of scoring range.
2. **RDKit Version Divergence (`2025.03.6` vs `2026.03.3`):** Different RDKit releases use updated kekulization rules and tautomer transform tables. In our pipeline audit (`CASMI_20261214.md`), `1,356` candidate strings across stages triggered edge-case tautomer/kekulization sensitivity warnings; pinning **`rdkit==2026.3.3`** locally (`requirements.txt`) and installing `/kaggle/input/**/rdkit-*.whl` offline guarantees identical behavior to the Kaggle grader.
3. **Dual-Runtime Isolation for Forward Predictors:** Upstream forward simulators (`ICEBERG 2.1` and `GLACIER`) fail or mispredict under RDKit `2026.03.3` because their pretrained `ms-pred` graphs expect **`rdkit==2025.03.6`**. We resolve this without breaking grader parity by naming the legacy wheel `*.whl.ice` (so the grader glob never touches it) and extracting it into an isolated `ice_site/` directory solely for forward spectral generation ([`src/core/adducts.py`](../../src/core/adducts.py)).

---

## 2. Clean 7-Adduct Neutralization & `-1.4 ppm` Instrument Bias Shift

In high-resolution mass spectrometry, converting observed precursor $m/z$ into candidate neutral molecular mass $M_{\text{neutral}}$ is the first filter; any error shifts the `8.5 ppm` exact-mass window completely off the true molecule.

### Empirical Instrument Recalibration (`1,154,969` timsTOF Spectra)
We audited all **1,154,969 real timsTOF rows** in `train.parquet` carrying measured `precursor_error_ppm` (`coverage_noncircular_timsTOF.json`):
- **Measured Systematic Offset:** Precursor $m/z$ exhibits an average **`+1.4 ppm` bias**.
- **Applied Correction:** Every query neutral mass is calibrated via `target_nm = median(nms) * (1.0 - 1.4e-6)`.
- **Rejected Polarity-Split Offset:** Separating positive (`+0.72 ppm`) and negative (`+2.01 ppm`) shifts yielded only **`+0.0006`** additional capture at `±4.25 ppm` while losing **`-0.0287`** at `±3.0 ppm`, so uniform **`PPM_OFFSET = 1.4`** was permanently frozen.

### Why Clean 7-Adduct Neutralization Drops Water-Loss Artifacts
Including spurious dehydration adducts (`[M+H-H2O]+`) alongside primary ions caused wrong neutral-mass assignments that pulled decoys differing by $+18.0106\text{ Da}$ into the candidate window. Restricting conversion to the **clean 7-adduct family** (`[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+K]+`, `[M-H]-`, `[M+Cl]-`, `[M+CH2O2-H]-`) ensures multiple spectra of the same `molecule_id` collapse onto one consistent median neutral mass.

---

## 3. Frozen Multi-Tier Candidate Retrieval Geometry

Because GBDT and neural meta-rankers depend directly on window candidate count and decoy difficulty distribution, **retrieval geometry stayed strictly frozen** across the entire campaign (`v30` through `v169`):

| Retrieval Tier | Mass / Shift Window | Trigger Condition | Role in Pipeline |
|---|---|---|---|
| **Main Pool Window** | **`8.5 ppm`** (`±4.25 ppm` around shifted `nm`) | Always runs first | Captures **`93.94%`** of known timsTOF structures (`~95` median cands/mol) |
| **Empty-Window Fallback** | **`30.0 ppm`** | Only if `8.5 ppm` returns `0` cands | Recovers rare high-drift precursors without diluting normal lists |
| **Direct Spectral Library Search** | **`20.0 ppm`** | Matched vs harmonized MS/MS libraries | Feeds Class-1 exact hits (`d_max`, `matched_peaks`) |
| **Mass-Shifted Analog Index** | **`±200 Da`** (`polarity-aligned`) | Populates 8 `AnalogIndex` ranker features | Supplies Class-2 neighborhood evidence when exact truth has no library spectrum |

### Why Window Narrowing Was Rejected
Experiments testing `±3.0 ppm` (half-width) cut decoy load by `9%` (`95 -> 86` candidates/mol), but dropped true candidate capture from **`94.01% -> 91.25%` (`-2.76` points)**. Since losing a truth outside the pool caps MRR at `0.0`, preserving `8.5 ppm` (`±4.25 ppm`) was strictly optimal.

---

## 4. Pool Composition (`788K+` Base), `47.7M` Virtual NP & `E180X 1.1`

1. **Base Universe (`~788,589` Canonical Structures on Refreshed Mounts):**
   - Merges **COCONUT** (`~534,822`), **BIO / ChEBI / LMSD** additions (`~98,433`, introduced in `v32` jumping `0.314 -> 0.451`), and **curated novel compounds** (`~253,767`).
   - Note documented in `AGENTS.md`: Kaggle dataset mounts resolve dynamically at execution time (shifting base count from `774,943` in `v32` to `788,589` in `v41+`).
2. **`47.7M` 1-Step Derivative Virtual Natural Products (`casmi26-vt0`):**
   - Applies clean biochemical 1-step transformations (O/N-methylation, hydroxylation, acetylation, deglycosylation, sulfation, hydration) to known natural product scaffolds, indexing `47.7M` virtual derivatives by formula/mass (`v136–v140` reached `0.509` Public).
3. **`E180X 1.1` Synthetic Prior Calibration:**
   - Natural products follow distinct biosynthetic substructure statistics compared to combinatorial drug-like screening libraries (`Enveda-180`). A 50K-sample classifier (`AUC = 0.9999` holdout) identifies synthetic-looking decoys inside candidate pools (`e180x`), down-weighting non-NP structures without discarding them if spectral evidence agrees.
4. **Why Naive PubChem Expansion Stayed Disabled (`USE_COVERAGE_EXPANSION = False`):**
   - Curating `PubChemLite_CCSbase` (`113,323` structures with `AnnoTypeCount >= 2`) lifted external `DX` coverage `0.472 -> 0.950`, **but diluted D2 MRR (`0.6980 -> 0.6757`, `-0.022`)** and caused `-0.057` LB loss in `v33`. External rescue stayed disabled in base retrieval until strictly gated behind unanimous `Spec2Mol + Class3` agreement (`v168`, `max_add = 1`, `margin >= 0.30`).

---

## 5. Spectral Cleanup & Fragment Alignment Mechanics (`src/search/`)

- **Peak Thresholding (`CFG.INT_FLOOR = 0.002`, `MAX_PEAKS = 256`):** Removes background noise below `0.2%` of base peak and limits vectors to top-256 peaks (`TrainRet` uses tighter `cap = 40` sqrt-intensity vectors in `0.01 Da` bins).
- **Precursor Peak & Multi-Spectrum Aggregation:** Groups all collision-energy (`CE`) scans sharing `molecule_id` so multi-energy fragmentation ladders stabilize weak positive/negative predictions (`fp_single` + `fp_merged`).
- **Peak Match Count (`K >= 10`):** Fragment alignment within `12 ppm + 0.003 Da` records exact `matched_peaks`, enabling downstream library thresholds (`0.78–0.825`) to distinguish genuine multi-bond fragmentation overlaps from lucky 2–3 peak hits.

---

## 6. Refuting the Circular "Coverage-Bound" Fallacy (`93.94%` Coverage)

Early `DC` validation deleted `52.8%` of true molecules from candidate pools by design, creating the false impression that the leaderboard ceiling was retrieval coverage (`~47%`) rather than isomer ranking. Non-circular measurement across **`1,154,969` timsTOF spectra** disproved that directly:

| Half-Width Window | Truth Capture | Median Candidates / Molecule |
|---:|---:|---:|
| `2.00 ppm` | `72.0%` | `66` |
| `3.00 ppm` | `91.0%` | `86` |
| **`4.25 ppm` (`8.5 ppm` shipped)** | **`93.94%`** | **`95`** |
| `6.00 ppm` | `94.2%` (pool limit) | `111` |

**Implication:** Because **`~94%` of truths already sit inside the candidate window**, **same-formula constitutional and regio-isomer ordering** is the binding constraint — which directly motivated `v162` (12-arch neural fusion), `v163` (`DreamsFP D2`), and **`v164` (`Ens52MetaRanker` -> `0.391` Private LB)**.

---

## 7. Implementation Checklist & Key Files in Repo

To inspect or modify any physics or retrieval invariant safely:
1. **Adduct Neutralization & Canonical Identity Helpers:** [`src/core/adducts.py`](../../src/core/adducts.py) & `src/core/` (enforces `RDKit 2026.03.3` `TautomerEnumerator().Canonicalize()` -> 14-char InChIKey block dedup).
2. **Pool Loaders & Curated Coverage Audit:** `src/data/` & [`scripts/curate_pubchemlite_coverage.py`](../../scripts/curate_pubchemlite_coverage.py) (contains the `24%` `AnnoTypeCount >= 2` curation rules and `keep_all_curated=True` warning for `DX` evaluation).
3. **Spectral Alignment, Entropy Cosine & `AnalogIndex`:** `src/search/` & [`scripts/build_hard_holdout_benchmark.py`](../../scripts/build_hard_holdout_benchmark.py) (ensure callers always pass populated `analog_fp` and `analog_sim` via `build_features()`, never bypassing to `assemble_features(..., analog_fp=None)` which silently zeroes 8 of 31 ranker features).
4. **Instrument Coverage Verification:** [`docs/validation/coverage_noncircular_timsTOF.json`](../validation/coverage_noncircular_timsTOF.json) & [`docs/reports/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md`](../reports/DIAGNOSTIC_AND_0_70_ROADMAP_REPORT.md).

### Quick Summary for Explanations
- *"How do we avoid wasting top-25 prediction slots?"* — We canonicalize every SMILES through exact grader-version `RDKit 2026.03.3` `TautomerEnumerator` and deduplicate by the first 14 characters of InChIKey before emitting semicolon-separated rows.
- *"Why didn't we shrink the `8.5 ppm` window to cut distractors?"* — Measuring `1.15M` real timsTOF spectra proved `±4.25 ppm` shifted by `-1.4 ppm` captures `93.94%` of true molecules; shrinking to `±3.0 ppm` saves only `9%` decoys while losing `2.76` points of ground-truth capture.

