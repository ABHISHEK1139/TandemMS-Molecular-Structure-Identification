# Model #5 — `v123–v125` `FR 3-25` + `20 Train Anchors` + `UNIQ` (`0.367` Private / `0.492` Public LB)

- **Rank:** **#5 Best Private Leaderboard Family (`0.367` Private · `0.492` Public)**
- **Scored Kernel Lineup:**
  - [`kaggle_v125_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel/casmi26-apex-sota-v125-grand-sota-zenith.ipynb) — **`0.367` Private / `0.492` Public** (`ref 58591145`, `2026-11-20`)
  - [`kaggle_v124_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v124_kernel/casmi26-apex-sota-v124-uniq-dispute-resolution.ipynb) — **`0.367` Private / `0.492` Public** (`ref 58591117`, `2026-11-20`)
  - [`kaggle_v123_kernel`](../../kernels/02_zenith_private_0.367_to_0.368/kaggle_v123_kernel/casmi26-apex-sota-v123-fr-3-25-learned-fragment.ipynb) — **`0.367` Private / `0.492` Public** (`ref 58590952`, `2026-11-20`)
  - Companion anchor sibling: [`kaggle_v122_kernel`](../../kernels/03_frontier_private_0.360_to_0.364/kaggle_v122_kernel/casmi26-apex-sota-v122-20-train-anchors.ipynb) — **`0.362` Private / `0.491` Public** (`ref 58590927`)
- **Builder Script & Guard Tests:** [`scripts/build_v122_to_v125_suite.py`](../../scripts/build_v122_to_v125_suite.py), [`tests/test_v122_to_v125_kernels.py`](../../tests/test_v122_to_v125_kernels.py)
- **Score Registry:** [`docs/validation/all_kaggle_submissions_scored_20261215.json`](../validation/all_kaggle_submissions_scored_20261215.json)

---

## 1. Executive Summary & Architectural Milestone

Built on **November 20, 2026**, the `v123–v125` suite marks the transition from pure bipartite spectral networks (`v105–v121`, capped at `0.359` Private) to **`0.367` Private LB (`+0.008` jump on the hidden test set!)** while also outperforming every December `v151–v159` run (`0.355–0.364`) on Private LB.

Three complementary mechanisms drove that jump:
1. **Fragment-Level Ranks `3..25` Neural Re-Ranking (`FR 3-25`)** (`v123`), leaving top-2 predictions completely locked (`KEEP1+2`).
2. **Test-Set MS/MS Dispute Resolution (`UNIQ`)** (`v124`), reconciling ties via `train.parquet` high-resolution MS/MS cosine evidence.
3. **Synthesis of `20 Train Anchors + FR 3-25 + UNIQ + Calibrated MEGx`** (`v125`), creating the direct stepping stone for `#4` (`v126–v134` at `0.368` Private).

---

## 2. Pipeline Architecture (`v123–v125`)

```mermaid
flowchart TD
    A["20 Train Anchors Network Base (v122 = 0.362 Priv / 0.491 Pub)\nL1-1.1.0 Arm D (K = 20 spectral anchors)"] --> B["FR 3-25 Learned Fragment Reranker (v123 = 0.367 Priv)\nRanks 1-2 Locked, W = 3.0 over tail ranks 3-25"]
    B --> C["UNIQ MS/MS Dispute Overlay (v124 = 0.367 Priv)\nResolves candidate runner-up ambiguity via cosine lead"]
    C --> D["Calibrated MEGx Secondary Metabolite Prior (v125 = 0.367 Priv)\nAnalytiCon MEGx keys promoted safely when lib_max < 0.85"]
    D --> E["RDKit 2026.03.3 Tautomer-Canonical Top-25 Submission"]
```

### Detailed Design Choices
- **`20 Train Anchors` (`v122`, `Arm D, K=20`):** Uses `20` diverse `train.parquet` spectral anchors inside the bipartite similarity network (`0.491` Public / `0.362` Private). Adding calibrated tail re-ranking (`FR 3-25`) pushed Private LB cleanly **`0.362 -> 0.367` (`+0.005`)**.
- **`FR 3-25 Learned Fragment Re-Ranker` (`taeyangg4/casmi26-fr3to25-clean`):**
  - Strictly locks **Ranks 1–2** against accidental displacement.
  - Applies fragment-peak learned compatibility weights (`W = 3.0`) over **Ranks `3..25`**, directly raising MRR contribution from near-miss isomers when Rank 1/2 misses.
- **`UNIQ` Test-Set Dispute Overlay (`v124`):**
  - Breaks close consensus disputes by measuring direct query-to-reference MS/MS cosine gaps against verified `train.parquet` spectra.
- **`Calibrated MEGx Secondary Metabolites` (`v125`, `_megx_prior_overlay`):**
  - Loads `analyticon_megx.parquet` `key14` natural-product keys from `frozen_candidate_evidence.parquet`.
  - Unconditionally protects strong direct library hits (`lib_max >= 0.85`). When unshielded and Rank 1 lacks a MEGx key while Rank 2 carries a confirmed natural-product match, swaps Rank 2 -> Rank 1 and bubbles remaining MEGx hits to the head of ranks `2..25`.

---

## 3. Scored Comparison Table (`v122–v125`)

| Version | Kernel & Architecture | Private LB | Public LB | Kaggle Ref |
|---|---|---:|---:|---|
| **`v125`** | **Grand SOTA Zenith (`20 Anchors + FR 3-25 + UNIQ + MEGx`)** | **`0.367`** | **`0.492`** | `58591145` |
| **`v124`** | `UNIQ` Test-Set Dispute Resolution Overlay | **`0.367`** | **`0.492`** | `58591117` |
| **`v123`** | `FR 3-25` Learned Fragment Re-Ranker (`W=3.0`) | **`0.367`** | **`0.492`** | `58590952` |
| `v122` | `20 Train Anchors` Spectral Network (`Arm D, K=20`) | `0.362` | `0.491` | `58590927` |

---

## 4. Exact Reproduction Commands

```powershell
python scripts/build_v122_to_v125_suite.py
python -m pytest -q -p no:cacheprovider tests/test_v122_to_v125_kernels.py
kaggle kernels push -p kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel
```
