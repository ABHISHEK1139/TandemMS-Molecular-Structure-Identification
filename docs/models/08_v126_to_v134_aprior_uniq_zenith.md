# Model #4 — `v126–v134` `APRIOR + UNIQ 1.1 + E270` Zenith (`0.368` Private / `0.499` Public LB)

- **Rank:** **#4 Best Private Leaderboard Family (`0.368` Private · `0.499` Public)** (`9` distinct submissions all achieving `0.368` Private)
- **Representative Flagships:**
  - [`kaggle_v134_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel/casmi26-apex-sota-v134-aprior-uniq-smax040.ipynb) — **`0.368` Private / `0.499` Public** (`ref 58775134`, `2026-11-23`)
  - [`kaggle_v132_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v132_kernel/casmi26-apex-sota-v132-aprior-smax045-uniq.ipynb) (`0.368/0.499`, `ref 58773909`), [`kaggle_v133_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v133_kernel/casmi26-apex-sota-v133-aprior-uniq-smax050.ipynb) (`0.368/0.499`, `ref 58764382`), [`kaggle_v131_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v131_kernel/casmi26-apex-sota-v131-aprior-uniq-smax045.ipynb) (`0.368/0.499`, `ref 58764092`), [`kaggle_v129_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v129_kernel/casmi26-apex-sota-v129-aprior-lam07-uniq.ipynb) (`0.368/0.499`, `ref 58701098`)
  - [`kaggle_v126`–`v130`](../../kernels/02_zenith_private_0.367_to_0.368/) (`0.368` Private / `0.498` Public: `v130` `58701366`, `v128` `58701132`, `v127` `58700847`, `v126` `58700833`)
- **Builder Scripts:** [`scripts/build_v126_to_v130_suite.py`](../../scripts/build_v126_to_v130_suite.py), [`scripts/build_v131_to_v135_suite.py`](../../scripts/build_v131_to_v135_suite.py)
- **Score Registry:** [`docs/validation/all_kaggle_submissions_scored_20261215.json`](../validation/all_kaggle_submissions_scored_20261215.json)

---

## 1. Executive Summary & Why This Family Outscored Dec 6–9 Private Runs

When the full `189`-submission Kaggle Private Leaderboard history is ranked chronologically, a crucial generalization pattern emerges:
- While **`v156–v159`** (`2026-12-06`/`09`) reached higher **Public** scores (`0.523–0.524` Public), they scored **`0.364` Private**.
- The **November 22–23 `v126–v134` Zenith family (`0.498–0.499` Public)** consistently achieved **`0.368` Private (`+0.004` higher on the hidden split)** across all **9 sequential variants**!

The reason for this stability is that `v126–v134` combined **calibrated label-rate priors (`APRIOR`)**, **test-set MS/MS dispute resolution (`UNIQ 1.1`)**, **learned fragment tail re-ranking (`FR 3–25`)**, and **direct timsTOF `train.parquet` library Rank-2 promotion (`E270`)** — all while **locking Rank 1 strictly** under Sovereign Shield protection, preventing Public-split overfitting on unseen compounds.

---

## 2. Step-by-Step Architecture & Component Mechanics

```mermaid
flowchart TD
    B["Upstream Base (v126: 0.498 Core)\n7-Adduct Calibration + Spectral / FPNet Consensus"] --> AP["APRIOR Label-Rate Calibration\n(lambda = 0.70 tuned prior over candidate popularity)"]
    AP --> FR["FR 3-25 Fragment Re-Ranker\n(taeyangg4/casmi26-fr3to25-clean, Ranks 3-25 only)"]
    FR --> UN["UNIQ 1.1 Dispute Resolution\nBreaks close runner-up ties via adduct + MS/MS cosine lead"]
    UN --> E270["E270 s_max Library Promotion (v131-v134)\nDirect 0.01-Da sqrt(int) timsTOF train.parquet cosine >= tau -> Rank 2"]
    E270 --> OUT["RDKit 2026.03.3 Canonical Top-25 Output\n(Rank 1 NEVER Displaced)"]
```

### Component 1 — Tuned `APRIOR (lambda = 0.70)`
- Derived from public structural occurrence statistics (`dmitriigluzdov/casmi26-pubchem-popularity-prior`) calibrated with **`lambda = 0.70`** (upgrading the conservative default prior in `v126`–`v128` -> `0.498` Public to **`v129` -> `0.499` Public** while preserving `0.368` Private).
- Strictly avoids overriding strong spectral matches: only adjusts ties among unconfirmed formula/mass isomers.

### Component 2 — `UNIQ 1.1` Test-Set Dispute Resolution Overlay
- Operates on runner-up isomers where base ranker confidence is near-tied.
- Resolves disputes using query MS/MS cosine evidence and adduct-pattern coherence across related adduct forms before emitting final top-25 slots.

### Component 3 — `E270 s_max` Library-Spectral Rank-2 Promotion (`v131`–`v134`)
Defined in `make_e270_code(tau)` inside [`scripts/build_v131_to_v135_suite.py`](../../scripts/build_v131_to_v135_suite.py):
- **Rank-1 Lock:** Explicitly guarantees `# Rank 1 is NEVER moved`.
- **High-Resolution Spectral Index (`bw = 0.01 Da`, `200,000` bins):** Scans `train.parquet` (`instrument_type == 'timsTOF'`) for reference MS/MS spectra matching candidate `inchikey14` keys using `sqrt(intensity)` L2-normalized sparse CSR vectors.
- **Controlled `tau` Sweep Across Variants:**
  - `v131` (`ref 58764092`): `UNIQ 1.1` then `E270` at `tau = 0.45` (`0.368` Priv / `0.499` Pub)
  - `v132` (`ref 58773909`): **`E270 (tau = 0.45)` BEFORE `UNIQ 1.1`** (`0.368` Priv / `0.499` Pub)
  - `v133` (`ref 58764382`): `E270` high-precision **`tau = 0.50`** (`0.368` Priv / `0.499` Pub)
  - `v134` (`ref 58775134`): `E270` relaxed **`tau = 0.40`** (`0.368` Priv / `0.499` Pub)

### Component 4 — Safe Natural Product Overlays (`v127`, `v128`, `v130`)
- **`v127` (`Calibrated MEGx Secondary Metabolites`):** Promotes `analyticon_megx.parquet` keys in ranks `2..25` while preserving shielded Rank-1 winners (`lib_max >= 0.85`).
- **`v128` (`LOTUS Phytochemical Prior`):** Adds natural-product taxonomy weighting in ranks `3..25`.
- **`v130` (`Grand Zenith`):** Combines `APRIOR + UNIQ 1.1 + MEGx + LOTUS`, holding **`0.368` Private / `0.498` Public**.

---

## 3. Complete Scored Variant Matrix (`0.368` Private)

| Version | Variant Focus | Private LB | Public LB | Kaggle Ref | Date |
|---|---|---:|---:|---|---|
| **`v134`** | Tuned `APRIOR (0.70)` + `UNIQ 1.1` + `E270 (tau=0.40)` | **`0.368`** | **`0.499`** | `58775134` | `2026-11-23` |
| **`v132`** | `APRIOR (0.70)` + `E270 (0.45)` **before** `UNIQ 1.1` | **`0.368`** | **`0.499`** | `58773909` | `2026-11-23` |
| **`v133`** | `APRIOR (0.70)` + `UNIQ 1.1` + `E270 (tau=0.50)` | **`0.368`** | **`0.499`** | `58764382` | `2026-11-23` |
| **`v131`** | `APRIOR (0.70)` + `UNIQ 1.1` + `E270 (tau=0.45)` | **`0.368`** | **`0.499`** | `58764092` | `2026-11-23` |
| **`v129`** | Tuned `APRIOR (lambda=0.70)` + `UNIQ 1.1` | **`0.368`** | **`0.499`** | `58701098` | `2026-11-22` |
| **`v130`** | Grand Zenith (`0.498` Core + `MEGx` + `LOTUS`) | **`0.368`** | `0.498` | `58701366` | `2026-11-22` |
| **`v128`** | `APRIOR` + `UNIQ 1.1` + `LOTUS` (ranks `3..25`) | **`0.368`** | `0.498` | `58701132` | `2026-11-22` |
| **`v127`** | `APRIOR` + `UNIQ 1.1` + `MEGx` (ranks `3..25`) | **`0.368`** | `0.498` | `58700847` | `2026-11-22` |
| **`v126`** | `APRIOR` + `UNIQ 1.1` Core (`0.498` Base) | **`0.368`** | `0.498` | `58700833` | `2026-11-22` |

---

## 4. Exact Reproduction Commands

```powershell
python scripts/build_v126_to_v130_suite.py
python scripts/build_v131_to_v135_suite.py
kaggle kernels push -p kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel
```
