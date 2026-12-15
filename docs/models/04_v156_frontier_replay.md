# Frontier Replay — `v156` / `v158` (`0.364` Private / `0.524` Public LB · #6 Private / #2 Distinct Public)

- **Rank:** **#6 Private Leaderboard (`0.364` Private) · #2 Distinct Public Leaderboard (`0.524` Public)** (behind `#1` `v164` `0.391`, `#2` `v163` `0.371`, `#3` `v162` `0.370`, `#4` `v126–v134` `0.368`, and `#5` `v123–v125` `0.367` on Private LB)
- **Kaggle Kernel:** `abhishek6545/casmi26-v156-frontier-0-524-replay` (`GPU`, `is_private=True`, `internet=False`)
- **Kaggle Submissions:** `refs 59421298` / `59421303` (`2026-12-06 03:55 UTC`) — *paired `STRAT` decompositions `v158` (`ref 59604345`, `0.524` Pub / `0.364` Priv) & `v159` (`ref 59604348`, `0.523` Pub / `0.364` Priv)*
- **Builder & Inspection Tools:** [`scripts/build_sota_submission_kernel.py`](../../scripts/build_sota_submission_kernel.py), [`scripts/inspect_frontier_notebook.py`](../../scripts/inspect_frontier_notebook.py), `kernels/03_frontier_private_0.360_to_0.364/kaggle_v156_kernel/`
- **Validation Receipts:** [`docs/validation/v156_v157_scored_results.json`](../validation/v156_v157_scored_results.json), [`docs/validation/v158_v159_strat_decomposition.json`](../validation/v158_v159_strat_decomposition.json), [`docs/reports/FINAL_CAMPAIGN_WRAPUP_20261209.md`](../reports/FINAL_CAMPAIGN_WRAPUP_20261209.md)

---

## 1. Executive Summary & Why This Pivot Was Critical

For weeks prior to December 6 (`v136–v140` and `v153`), tuning our earlier custom stack remained completely pinned at **`0.509` Public / `0.358` Private**, while `v151`–`v155` showed positive local `NP250` CV deltas (`+0.013` to `+0.029`) that consistently dropped on Kaggle (`0.497–0.503`).

Forking and rigorously auditing the **public frontier lineage (`V66AG 0.517 -> v156 0.524`)** immediately unlocked:
- **`+0.015` Public LB (`0.509 -> 0.524`)**, reaching **Rank `568 / 6,996` (Top `8.1%`)** on `2026-12-06`.
- **`+0.006` Private LB (`0.358 -> 0.364`)**.
- **Falsification of `"0.530"` Superset Claims (`v157`):** Testing `v157` (`+ NLC + C1 + FCLC + SDR`, `refs 59421300/59421304`) scored **`0.508` Public (`-0.016`) / `0.363` Private**, proving those extra heuristics did not generalize and locking **`v156`** as the clean December 6 champion.

---

## 2. Step-by-Step Pipeline Architecture (`v156`)

```mermaid
flowchart TD
    A["V66AG Base (0.517)\n7-Adduct -1.4ppm + 788K Retrieval + Direct/Analog Cosine"] --> B["Snapshot pre_overlay\n(for STRAT fallback)"]
    B --> C["Formula-Consensus Overlay\nIsomer consensus within shared molecular formulas"]
    C --> D["AN2 Analog Refinement\nMass-shifted polarity-matched neighborhoods"]
    D --> E["Guarded ICEBERG 2.1 + GLACIER\nForward MS/MS prediction in RDKit 2025.03.6"]
    E --> F{"STRAT Weak-Group Gate\n(270/400 weak molecules < 0.825 cos)"}
    F -- "Uncertain Weak Molecule" --> G["Revert cleanly to pre-overlay / safe state"]
    F -- "Confident Consensus" --> H["Keep Refinements -> RDKit 2026.03.3 Top-25"]
```

### Stage 1 — `V66AG` Retrieval & Base Fusion (`0.517` Baseline)
- Applies clean 7-adduct precursor neutralization with systematic **`-1.4 ppm`** calibration.
- Queries harmonized MS/MS spectral libraries (`MassBank`, `GNPS`, `COCONUT`, `ChEBI/LMSD`) within frozen `8.5 ppm / 30 ppm / 20 ppm` mass windows and `±200 Da` mass-shifted analogs (`308 / 400` molecules receive analog evidence in visible smoke).

### Stage 2 — Formula-Consensus Overlay
- Groups top retrieved candidates sharing identical molecular formulas and re-weights scores using consensus signals across orthogonal scorers before fine isomer ranking.

### Stage 3 — `AN2` Analog Neighborhood Refinement
- Uses structurally similar spectral neighbors (`±200 Da`) to adjust scores on Class-2 molecules lacking an exact reference spectrum in the training/reference library.

### Stage 4 — Guarded Forward Physics (`ICEBERG 2.1` + `GLACIER`)
- Runs forward MS/MS spectral simulation (`coleygroup/ms-pred`):
  - **`ICEBERG 2.1` (`MassSpecGym msg_all`, `gen.pt + inten.pt`)** predicts fragment intensities & m/z probabilities conditioned on `(adduct, instrument, 5 eV CE bucket)`.
  - **`GLACIER` (`glacier.pt`)** delivers `~8x` faster forward scoring across larger isomer pools.
- **RDKit `2025.03.6` Isolation Protocol:** `ICEBERG`/`GLACIER` refuse any RDKit version except `2025.03.6` because RDKit `2026.03.3` alters aromatic kekulization and shifts entropy similarity. Wheels ship as `*.whl.ice` and load inside an isolated `ice_site/` environment so competition dedup/scoring stays purely on `RDKit 2026.03.3`.
- **Adduct Coverage Limit:** Covers positive-mode `[M+H]+` / `[M+Na]+` spectra (`332 / 400` visible molecules, `981 / 1213` spectra). Negative-mode ions (`[M-H]-` ×59, `[M+CH2O2-H]-` ×6, `[M+NH4]+` ×3) receive null forward predictions and fall back cleanly to Stage 3 order.

### Stage 5 — `STRAT` Weak-Group Selective Revert (`v156`, `v158`, `v159`)
- Audits showed `270 / 400` (`67.5%`) visible queries lack strong library cosine (`< 0.825`). On those weak molecules, late overlays introduce variance if over-applied.
- `STRAT` snapshots intermediate `submission_pre_overlay.csv` / `STRAT_SNAPSHOT` states and selectively restores clean rankings when overlay consensus confidence stays weak — explaining why `v156` (`0.524` Public / `0.364` Private) held steady while `v157` (`0.508` / `0.363`) degraded.

---

## 3. Controlled `v156` / `v157` / `v158` / `v159` Ablation Matrix

| Version | Submission Ref(s) | Exact Pipeline Variant | Public LB | Private LB | Outcome & Scientific Finding |
|---|---|---|---:|---:|---|
| **`v156`** | `59421298` / `59421303` | `V66AG + formula_consensus + AN2 + ICE+GL + STRAT` | **`0.524`** | **`0.364`** | **Champion Dec 6 (`+0.015` Public / `+0.006` Private vs `v153`)** |
| **`v157`** | `59421300` / `59421304` | `+ NLC + C1 + FCLC + SDR` (`"0.530"` superset claim) | `0.508` | `0.363` | **REJECTED (`-0.016` Public)** — advertised superset stages fail |
| **`v158`** | `59604345` | `STRAT` weak revert to `pre_an2` (overlay only) | `0.524` | `0.364` | Confirms overlay + `STRAT` safety preserves `0.524`/`0.364` |
| **`v159`** | `59604348` | `STRAT` weak revert to `pre_icegl2` (overlay+AN2) | `0.523` | `0.364` | Confirms `ICE+GL` contribution is subtle (`+0.001` Public) |

---

## 4. How to Explain `v156` & Reproduce Locally

> **Concise Explanation Script:** *"After `v151–v155` proved our `0.509` stack was saturated, `v156` switched cleanly to the `V66AG` retrieval backbone augmented with formula-consensus overlays, `AN2` analogs, forward MS/MS physics (`ICEBERG 2.1 + GLACIER` isolated under `RDKit 2025.03.6`), and `STRAT` weak-group revert protection — jumping `+0.015` Public to `0.524` (`0.364` Private) while our `v157` test falsified unverified public superset claims (`0.508`)."*

```powershell
# Inspect frontier notebook architecture & fallback guards
python scripts/inspect_frontier_notebook.py
python -m pytest -q -p no:cacheprovider tests/test_mist_frontier.py tests/test_submission_fallbacks.py
```

### Known Limitations
- **Weak-Group Ceiling (`270/400`):** Weak molecules lacking library hits or positive-mode adduct coverage still depended largely on base retrieval order (solved next by `v162`'s 12 neural scorers -> `0.532` Public, and `v164`'s `Ens52MetaRanker` -> `0.391` Private).
- **MassSpecGym Overlap Caution:** `ICEBERG 2.1` and `GLACIER` weights were trained on `MassSpecGym`, sharing GNPS compounds with reference libraries.
- **Public Cluster Saturation:** Further tweaking heuristics inside the `v156` family (`v157` `+NLC+C1+FCLC+SDR`) scored only `0.508` Public / `0.363` Private (`-0.016`), proving linear tweaks to `v156` were exhausted without multi-architecture neural meta-ranking.

---

## 5. Deep Dive: Why `ICEBERG 2.1` + `GLACIER` Required `RDKit 2025.03.6` Isolation

A subtle reproducibility bug in MS/MS modeling occurs across major RDKit releases (`2025.03` vs `2026.03`):
1. **The Compatibility Trap:** `ms-pred` (`ICEBERG 2.1` and `GLACIER`) asserts `rdkit == 2025.03.6` because aromaticity kekulization and hydrogen-bond templates alter molecular graph edge features fed into `gen.pt` / `inten.pt` / `glacier.pt`. Meanwhile, CASMI 2026 grading strictly enforces `rdkit == 2026.03.3`.
2. **Two-Site Wheel Architecture (`*.whl.ice`):** To allow both versions inside a single offline Kaggle execution without conflicts, `2026.03.3` stays installed in global `site-packages` (matched by `rdkit-*.whl`), while `rdkit-2025.3.6` ships renamed as `*.whl.ice` and unpacks into a subprocess-isolated `ice_site/` (`PYTHONPATH` override during `ICEBERG`/`GLACIER` calls only).
3. **Zero-Crash Graceful Null Handling:** Both forward runners return `out.json.meta.json` telemetry and assign null scores cleanly on negative-mode adducts or rare valence structures so upstream `STRAT` / `AN2` orderings remain intact (`0` kernel crashes).

---

## 6. Key Numbers to Quote (`v156`)
- **Leaderboard Jump:** `0.509` (`v140`/`v153`) $\rightarrow$ **`0.524`** (`v156`, **`+0.015` Public**; Rank **`568 / 6,996`**, Top **`8.1%`** on `2026-12-06`) and **`0.364` Private LB** (`+0.006` over `v153`).
- **Weak-Group Scale:** `270 / 400` (`67.5%`) visible queries protected by `STRAT`; `332 / 400` (`83%`, `981 / 1,213` spectra) covered by positive-mode forward MS/MS predictions.

