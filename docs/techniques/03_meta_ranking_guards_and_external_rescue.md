# Technique 03 — Meta-Ranking (`Ens52`), Decision Guards & External Rescue

This chapter explains **why MRR@25 rewards conservative Rank-1 discipline**, how we eliminated library-memorization overfitting in **`v164`'s `Ens52MetaRanker` (`0.391` Private LB)**, how `Choice79` solves differential isomer selection, and how `v168` safely rescues absent structures via unanimous 3-channel agreement.

---

## 1. The Rank-1 Convexity Principle & Four-Layer Protection Stack

Under MRR@25 (`1/rank` for `rank <= 25`, `0` beyond `25`):
- Promoting rank `2 -> 1` adds **`+0.500`** MRR (`1.000 - 0.500`).
- **Breaking a correct Rank-1 down to Rank-2 or Rank-3 destroys `-0.500` to `-0.667` instantly**, wiping out dozens of lower-rank improvements.

Every top submission therefore enforces **four independent safety guards**:

1. **Sovereign Match Shield (`LIB_TAU = 0.80` in `v162–v164`; `0.825` in `V66AG` / `v44–v155`):**
   - Any molecule whose top candidate carries strong direct MS/MS library similarity (`d_max >= LIB_TAU`) bypasses learned neural/meta re-ranking completely (`n_lib_shielded = 12/12` in visible smoke audit).
2. **Information-Theoretic Multi-Peak Gate (`K >= 10`, `v93 = 0.483`):**
   - Lowering cosine similarity thresholds blindly down to `0.78` with only `3–4` matched peaks (`v86/v87`) admitted decoy structures and dropped LB (`0.478`). Requiring **`matched_peaks >= 10`** verified fragmentation evidence safely unlocks low-cosine rescues.
3. **Guarded `C2a` First-Choice Challenger + True In-Place Swap (`v163`/`v164`):**
   - Upstream `C2a` (`arm='a'`, library guard `0.825`, cap `15`) identifies verified same-formula Rank-1 swaps. Downstream Cell 39 honors `C2a` locks unconditionally (`c2a_fired_shielded = 0`).
   - Crucially, `v163` and `v164` replaced upstream `_c2_swap`'s list-shifting `[chal, lead] + [t for t in L[1:] if t != chal]` with exact index swap `_sw[0], _sw[_ci] = chal, lead` so rank-2 candidates are never displaced.
4. **`STRAT` Weak-Group Selective Revert (`v156`–`v164`):**
   - Because `270 / 400` (`67.5%`) visible molecules belong to the library-weak group (`cosine < 0.825`), `STRAT` snapshots `submission_pre_overlay.csv` and reverts low-confidence rows whenever late post-overlays lack consensus support.

---

## 2. `Ens52MetaRanker`: Zero-`d_max` Meta-Ranking (`v164 = 0.391` Private LB)

### Why Earlier Meta-Rankers Overfit Public Sets (`0.7517` CV -> `0.2301` Unseen)
Earlier LambdaMART experiments fed raw direct-match features (`d_max`, `p_max`, `direct_max`) directly into tree splits. In-domain cross-validation scored **`0.7517` MRR**, because trees learned exact cutoff rules like *"if `d_max > 0.68`, trust upstream rank 0"*. On zero-overlap GNPS natural products (`n=50`), performance collapsed **`-69.4%` to `0.2301`**, because unseen natural products have systematically lower library cosines!

### How `v164`'s `Ens52MetaRanker` Solved Unseen Generalization
Engineered across [`scripts/swarm_meta_ranker_cv.py`](../../scripts/swarm_meta_ranker_cv.py) through [`scripts/swarm_meta_ranker_export_bundle.py`](../../scripts/swarm_meta_ranker_export_bundle.py):
1. **Strict Zero-`d_max` `52`-Feature Space (`Tier A` Domain-Invariant):**
   - Completely strips `d_max`, library source IDs, query IDs, and raw upstream probabilities.
   - Retains purely **within-slate relative signals**:
     - Upstream positional index (`ix`) & reciprocal-rank prior
     - Per-list z-scores for all **`8` `cosmorin` neural scorers** + weighted mean/std/gap-to-R1
     - Per-list z-scores for all **`4` `jnliang e160` channels** (`FOUR_WEIGHTS = [0.48, 0.22, 0.16, 0.14]`)
     - **`DreamsFP D2`** (`d2_tan`, `d2_cos`, `d2_fused`, gap-to-R1)
     - Cross-model agreement / spread features (quantifying consensus confidence across neural families)
     - Candidate-to-Rank-0 **RDKit Morgan Tanimoto similarity** & exact formula-match boolean
     - Spectrum peak/ion summary scalars
2. **5-Fold `GroupKFold` Grouped by `truth_key` (`InChIKey-14`):**
   - Trains across `DC/D1/D2` (`612` NP identities) with strict scaffold/connectivity isolation between train and validation folds.
3. **Four-Architecture Meta-Ensemble (`fix1_ens52`):**
   - Combines **`LGBMRanker` (LambdaRank)** + **`LGBMClassifier` (binary logloss)** + **`LogisticRegression` (L2)** + **`MLPClassifier` (2-layer NN)** averaged across all 5 folds (`20` sub-models total).
4. **Decision-Theoretic Margin (`meta_r1_margin = 0.35`, `keep1 = False`):**
   - Only unlocks Rank 1 when `(d_max < 0.80) AND (not c2a_locked) AND (best_score - score[0] >= 0.35)`.
   - **Verified Impact:** Local `DC +0.04052`, `D1 +0.04383`, `D2 +0.06655` (`39` rescues vs `3` losses on DC); **Private LB jumped `+0.021` (`0.370 -> 0.391`)**.
5. **Zero-Pickle Production Packaging (`1.927 MB`, `5.221s` / 400 mols CPU):**
   - Serialized strictly as `ens52_models.json.zlib` + `ens52_linear_mlp.npz` + `meta_ranker_infer.py` (parity max diff `3.94e-7` vs training OOF).

---

## 3. Differential First-Choice SetTransformers (`Choice79` / `SetT79`, `v168`/`v169`)

Developed in [`src/inference/choice79.py`](../../src/inference/choice79.py) specifically for close same-formula isomer pairs (`170 / 198` D2 rank 2–25 misses shared rank-1's formula):
- **D2-Disjoint Cohort Discipline (`285` Queries):** Excludes all `125` `DreamsFP` reserved molecules plus Murcko-scaffold, formula, and candidate-identity overlaps across all three tiers (`CASMI_20261214.md`).
- **Set-Symmetric Self-Attention + Differential Fingerprints:** Feeds pairwise differences against candidate `0` and group centroids into **`2× LightGBM + LogReg + MLP + 5× SetTransformers`**, conditioned on restored measured collision energies (`763/1413` spectra) and polarity-merged `DreamsFP`.

---

## 4. Unanimous Strict External Rescue (`Spec2Mol-NP` + `Class3`, `v168`)

Because standard rankers score `0.0` whenever the true structure sits outside the base retrieved window, `v168` ([`scripts/build_v165_strict_rescue_kernel.py`](../../scripts/build_v165_strict_rescue_kernel.py)) tests **unanimous external-pool rescue**:
- Generates candidate molecules via **`Spec2Mol-NP`** (`abhishek6545/casmi26-spec2mol-np`) + **`Class3DualContrastNet` / `PubChemLite`** (`242,592`-spectrum leakage-purged contrastive net).
- Enforces **three non-negotiable dilution guards (`strict_only = True`)**:
  1. **`max_add = 1`:** At most one external candidate may enter any slate (rejecting `v167 broad` pool flooding).
  2. **Unanimous 3-Channel Agreement:** Requires `s2m_ok`, `c3_ok`, and `ext_rescue_ok` agreement simultaneously.
  3. **Strict `margin >= 0.30` Over Best Base Candidate + `C2a` Lock Protection:** Never demotes confident library or `C2a` rank-1 answers (`41` rescues / **`0` damages** across `612` DC molecules, lifting DC `0.4158 -> 0.4828`).

---

## 5. Summary Decision Matrix: How Every Guard Interacts at Inference Time

At inference time on each `molecule_id` in `v164` (#1 Private) and `v168` (`PENDING` Frontier), decisions follow a **strict priority hierarchy** so high-precision physics shields always override noisy ML adjustments:

| Priority | Decision Layer | Exact Trigger Condition | Outcome on Top-25 List |
|---:|---|---|---|
| **1** | **Sovereign Direct Library Shield** | Top direct cosine `d_max >= 0.80` (`0.825` in `V66AG`) | Locks Rank 1; Cell 39 neural/meta ranker skipped (`n_lib_shielded`) |
| **2** | **Guarded `C2a` In-Place Swap** | Upstream `arm='a'` consensus swap (`cap=15`, `<0.825`) | Exchanges `L[0]` and `L[idx(chal)]` strictly in-place; locks Rank 1 |
| **3** | **Strict External Rescue (`v168` only)** | Unanimous `Spec2Mol + Class3` win & `margin >= 0.30` (`not C2a`) | Inserts at most `1` missing candidate cleanly without pool dilution |
| **4** | **`Ens52MetaRanker` (`v164` #1)** | Active list (`d_max < 0.80`, `not C2a`, `len >= 3`) | Re-ranks candidates `1..25` via `52` zero-`d_max` features; swaps R1 iff `gap >= 0.35` |
| **5** | **`13-Channel` Linear + RRF (`v163` #2)** | Active list with **`KEEP1 = True`** | Re-orders strictly slots `2..25`; Rank 1 never touched |

### Key Takeaway for Explanations
- *"Why did `v164` score `0.391` Private when its Public score went from `0.532 -> 0.521`?"* — Because `v164` trained a 5-fold GroupKFold heterogeneous ensemble (`LGBMRanker + LGBMCls + LogReg + MLP`) with **zero `d_max` library memorization**, preventing it from leaning on public-split library score distributions and allowing confident (`margin >= 0.35`) multi-model Rank-1 rescues on unseen natural products.

