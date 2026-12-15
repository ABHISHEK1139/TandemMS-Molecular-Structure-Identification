# Technique 02 — Neural Consensus Channels & Forward MS/MS Physics

This chapter documents the **13 spectral neural scorers**, **6-model `FPNet` bank**, **conditional `MS2DeepScore` shield**, and **2 forward fragmentation physics engines (`ICEBERG 2.1` + `GLACIER`)** that convert raw peak lists into calibrated structural similarity signals across `v30` through `v169`.

---

## 1. Diversity of Spectral Inductive Biases (`Why One Model Is Not Enough`)

Different molecular classes leave complementary fingerprints in tandem MS/MS:
- **Spectral-to-Fingerprint Encoders (`FPNet`, `SpecConv`)** excel at functional-group classification (rings, hydroxyls, glycosides) across noisy low-intensity scans.
- **Peak-to-Atom Cross-Attention & Neutral-Loss Transformers (`EM-FPFormer`, `CrossAttn`, `IsoSet-CrossAttn`, `FragDiff`)** align pairwise fragment differences ($m/z_{\text{parent}} - m/z_{\text{frag}}$) to cleavable bonds, crucial for separating positional regioisomers.
- **Self-Supervised Representations (`DreamsFP D2`)** trained on large unlabeled mass spectra (`GeMS`) capture smooth spectral neighborhood geometry even when supervised training libraries lack close analogs (`canopus_absent`).
- **Forward Fragmentation Simulators (`ICEBERG 2.1`, `GLACIER`)** predict synthetic MS/MS peaks conditioned on candidate graph + adduct + collision energy, catching structural impossibilities that reverse fingerprint models miss.

---

## 2. Scale Calibration Law (Learned From `v31` & `v141–v150` Failures)

Before fusing multiple neural networks, every signal **must be variance-stabilized**:
1. **The Posterior Scale Trap (`v31`, `-0.052` LB):** Our base ranker's within-pool posterior standard deviation is `0.082`. Adding an unnormalized neural residual spanning `0.83` (`10x` wider) overwhelmed candidate ordering on `397 / 400` molecules (`test_v31_residual_rule.py`).
2. **Global `.all()` Masking Bug (`v141–v150`, `-0.043` LB):** Evaluating `neural_ok.all()` silently zeroed out valid scores for an entire molecule whenever a single exotic SMILES candidate failed RDKit featurization. Fixing per-row masking (`_val`) recovered full signal coverage.
3. **Standardized Per-List Normalization (`_zscore`):** Every active neural column inside a molecule's candidate slate is independently mean-centered and unit-variance normalized over its own valid candidate mask (`std >= 1e-8`), preventing scale mismatch between architectures.

---

## 3. The `12 + 1` Late-Stage Neural Ensemble (`v162`, `v163`, `v164`)

Applied in Cell 39 exclusively to active lists (`d_max < 0.80`, `len >= 3` candidates):

### A. Eight Published Neural Architectures (`cosmorin` + `bgunshui`)
| Model Name | Checkpoint File | Architecture Role | `v162/v163` Weight |
|---|---|---|---:|
| **`em_fpformer`** | `cosmorin/casmi26-neon-3neural-scorers` | Peak transformer + Morgan FP alignment | `0.19` |
| **`specconv`** | `cosmorin/casmi26-neon-3neural-scorers` | 1D CNN multi-resolution spectral encoder | `0.15` |
| **`cross_attn`** | `cross_attn_v3.pt` | Peak-to-atom bipartite cross-attention | `0.10` |
| **`isoset_crossattn`** | `isoset_crossattn_v2.pt` | Permutation-equivariant isomer-set cross-attention | `0.07` |
| **`molgraph_2d`** | `molgraph_2d_v2.pt` | 2D molecular GNN paired with MS/MS context | `0.07` |
| **`atompeak_bridge`** | `atompeak_bridge_v1.pt` | Atom-environment ↔ fragment-peak bridge | `0.11` |
| **`fragdiff_emformer`** | `fragdiff_v2.pt` | Fragment neutral-loss EmFormer | `0.21` |
| **`fragdiff_bridge`** | `fragdiff_bridge_v1.pt` | Complementary fragment-difference bridge | `0.10` |

### B. Four `jnliang e160` Channels (`FOUR_WEIGHTS = [0.48, 0.22, 0.16, 0.14]`)
- `v10_fwdfrag` (`casmi26-scorer-v10-fwdfrag`) & `v9_fwdfrag` (`casmi26-scorer-v9-fwdfrag`) — forward fragmentation scorers
- `cp_xphys` (`casmi26-scorer-v7-crossphys`) — cross-physics similarity scorer
- `v11_isomercross` (`casmi26-scorer-v11-isomercross`) — dedicated same-formula isomer cross-scorer

### C. 13th SSL Channel: `DreamsFP D2` (`ahmedberatozer/casmi26-dreamsfp-d2`, `v163`/`v164`)
- Encodes both single-spectrum (`s_items`) and polarity-merged (`m_items`) query spectra in batches of `64` (`bfloat16`/`float16` CUDA autocast, `float32` CPU) to emit latent vector `_z64`.
- Evaluates two complementary metrics against candidate Morgan fingerprints `_F`:
  - **Continuous Sigmoid Tanimoto:** `_tan = (_F @ _p) / max(1e-9, _fsum + sum(_p^2) - _F @ _p)`, `_p = sigmoid(clip(_z64, -20, 20))`
  - **Length-Normalized Cosine:** `_cos = (_F @ _z64) / sqrt(max(1.0, _fsum))`
- Per-list standardization blends **`0.5 * z(_tan) + 0.5 * z(_cos)`**, boosting `canopus_absent_stable_199` DC MRR@25 by **`+0.007343`** (`v163`) and supplying high-importance meta-features inside **`v164`'s `Ens52MetaRanker` (`0.391` Private LB)**.

### D. Linear + Reciprocal Rank Fusion + Log-Rank Blend (`v162` & `v163`)
In `v162` (`alpha_jn=0.45, w_log=0.31`) and `v163` (`alpha_jn=0.65, w_log=0.45, w_d2=0.15`):
- Combines standardized linear weighted scores (`z_lin`) with **Reciprocal Rank Fusion** across all valid model columns (`_rrf_of_cols(mat, valid, k_rrf=4.0)`, `rrf_alpha = 0.25`) plus log-rank position regularization (`w_log`) while pinning **`KEEP1 = True`**.

---

## 4. `FPNet` 6-Model Bank & Conditional `MS2DeepScore` Shield (`src/models/`)

Across the base retrieval/ranking layers (`v30`–`v155` & `v162` base):
- **6-Model `FPNet` Ensemble (`src/models/fpnet.py`):** 3 single-spectrum (`fp_single_aug`, `fp_single_s2`, `fp_single_big` d=640/8-layer) + 3 merged-spectrum (`fp_merged_m1`, `fp_merged_m1b`, `fp_merged_m2`). On 50 zero-overlap GNPS unseen molecules, variance-calibrated `FPNet` tie-breaking (`w_fp = 0.10`) lifted MRR `0.6580 -> 0.7195` (**98.0% Hit@25**).
- **`MS2DeepScore` Shield (`src/models/ms2deepscore_engine.py`):** Loads `ms2deepscore_clean_library.pt` (`min_direct = 0.50`). Rather than acting as an uncalibrated residual (`W_MS2DEEP_RESIDUAL = 0.0`), it feeds calibrated direct/analog protection and ranker features cleanly.

---

## 5. Forward MS/MS Fragmentation (`ICEBERG 2.1` + `GLACIER`)

Used inside `V66AG`, `v156` (`#4`), `v162`–`v164` (`#1–#3`), and CPU-bounded `v168`/`v169`:
- **Model Pair (`coleygroup/ms-pred`):** `ICEBERG 2.1` (`MassSpecGym msg_all`, `gen.pt + inten.pt`) + **`GLACIER`** (`glacier.pt`, `~8x` faster inference).
- **Exact Physical Contract:** Simulates candidate fragmentation conditioned on **(adduct, instrument, 5 eV collision-energy bucket)** and computes **mean entropy similarity** against covered spectra of the query molecule (`z(ranker) + 0.5*z(ice) + 0.5*z(gl)`).
- **Group-Constrained Application:** Applied strictly inside **same-formula groups** (`top_n = 60` captures `~97%` of full-group improvement), preserving formula diversity and shielding negative-mode ions cleanly.
- **CPU Runtime Budgeting (`v168`/`v169 CPU`):** Deterministic forward-call planners limit early retrieval (`5,400s / 4,000s`) and late same-formula passes (`1,500s`) while retaining covered candidates on every eligible list (`CASMI_20261214.md`).
- **Measured Gap Between Random Decoys & Real Confusions:** Oracle benchmark testing (`negative_result_phase42_forward_rerank.json`) showed ICEBERG/GLACIER beat random same-formula decoys `26/30` times, yet preferred truths over top-ranked near-miss isomers only `7–8/29` (`~25%`) — explaining why forward physics helps most as **one signal inside a meta-ranker (`v164`)** rather than a standalone override.

---

## 6. Architectural Comparison Matrix Across All Scorers

| Family | Input Query Representation | Scoring Output Space | Runtime Cost | Primary Role in Final Top-5 |
|---|---|---|---|---|
| **6-Model `FPNet` Bank (`v30–v155`)** | Binned MS/MS peaks (`single` + `merged`) | Morgan FP bit probabilities | Fast GPU/CPU | Base consensus + unseen GNPS tie-breaking (`w_fp=0.10`) |
| **`MS2DeepScore` (`v30–v164`)** | MS/MS peak embeddings | Pairwise spectral similarity | Fast CPU | Direct-hit safety shield (`min_direct=0.50`), zero residual (`0.0`) |
| **`8 cosmorin` Neural Models** | Peak lists, GNNs, neutral-loss diffs | Per-list candidate affinity | `~11s` GPU / slate batch | Core isomer/structural voting inside Cell 39 (`v162–v164`) |
| **`4 jnliang e160` Scorers** | Forward frag / cross-phys / isomer pairs | Per-list candidate score | Cached / fast | Forward fragmentation complementarity (`alpha_jn=0.45–0.65`) |
| **`DreamsFP D2` (`v163–v164`)** | Single + polarity-merged SSL embeddings | Clip-sigmoid `tan + cos` vs FP | `~3.5s` CUDA (4 mols) | Boosts weak `canopus_absent` molecules (`+0.0073` DC in `v163`) |
| **`ICEBERG 2.1 + GLACIER`** | Candidate graph + adduct + instr + 5 eV CE | Predicted MS/MS entropy sim | `~22s` GPU / `~213–1144s` CPU | Same-formula physics discrimination in `RDKit 2025.03.6` |
| **`Spec2Mol-NP` + `Class3` (`v168`)** | MS/MS spectrum + contrastive external index | External candidate likelihood | Medium GPU/CPU | Strictly gated unanimous (`margin >= 0.30`) missing-pool rescue |

### Practical Engineering Lessons
1. **Per-List Normalization Before Fusion:** Always z-score within the molecule's valid candidate mask before combining different architectures; raw scores cannot be summed safely (`v31` `-0.052`).
2. **VRAM Hygiene on Offline Kaggle Kernels:** Explicitly free intermediate model checkpoints (`del net, ckpt; torch.cuda.empty_cache()`) between `ICEBERG`, `GLACIER`, `DreamsFP D2`, and `8-arch` sweeps so 15 GB P100/T4 GPUs never OOM across 400 hidden molecules.

