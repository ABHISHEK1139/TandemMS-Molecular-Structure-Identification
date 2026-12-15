# Datasets Inventory & Complete Reproduction Guide (Exact & From-Scratch Routes)

This guide lists **every Kaggle dataset, spectral library, neural checkpoint, and external corpus** used across the CASMI 2026 campaign, and explains **five concrete ways** to either reproduce our exact results (`0.391` Private / `0.532` Public) or **build and train a similar structure-identification system from scratch**.

---

## 1. Complete Dataset & Checkpoint Registry (`enveda-CASMI26` + `29` Mounts + External)

### A. Competition Data & Core Spectral / Molecular Libraries
| Source Slug | Role & Contents | Where Referenced |
|---|---|---|
| `enveda-CASMI26-molecule-id-mass-spectra` | Competition MS/MS `train.parquet` (`1.15M` timsTOF rows), `test.parquet`, `sample_submission.csv` | `competition_sources` |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | Harmonized MassBank MS/MS reference library | `v162`–`v169` metadata |
| `taeyangg4/casmi26-extlib-gnps-full` | Extended GNPS reference spectra library | `v162`–`v169` metadata |
| `sanpier/catalogue-experiment-saner` | Curated structure catalogue & experimental references | `v162`–`v169` metadata |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | Natural product knowledge & taxonomy table | `v162`–`v169` metadata |
| `dmitriigluzdov/casmi26-natural-product-panel-benchmark` | Natural product evaluation panel (`masaryk` + `enveda-np-examples`) | `v162`–`v169`, `build_np_holdout_benchmark.py` |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | PubChem prior statistics (`DocPrior`) | `v162`–`v169` metadata |
| `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` | Attributed `V4G` / `V66AG` candidate assets | `v162`–`v169` metadata |
| `ishankarnick/casmi26-vt0`, `casmi26-vtlp`, `casmi26-vtpid` | **47.7M 1-step derivative Virtual Natural Product Tier (`VT`)** + index tables | `v136`–`v169` metadata |
| Zenodo DOI `10.5281/zenodo.22143470` (`PubChemLite_CCSbase_20260828.csv`) | `PubChemLite` external coverage source (`113,323` curated NPs via `scripts/curate_pubchemlite_coverage.py`) | `abhishek6545/casmi26-coverage-pubchemlite` |

### B. Upstream Pretrained Scorers, Forward Simulators & Grader Environment
| Source Slug | Architecture / Package | Models Inside |
|---|---|---|
| `cosmorin/casmi26-neon-3neural-scorers` | Transformer, 1D-CNN, CrossAttn, GNN, FragDiff encoders | `em_fpformer`, `specconv`, `cross_attn_v3.pt`, `isoset_crossattn_v2.pt`, `molgraph_2d_v2.pt`, `atompeak_bridge_v1.pt`, `fragdiff_v2.pt`, `fragdiff_bridge_v1.pt` |
| `jnliang/casmi26-scorer-v10-fwdfrag`, `v9-fwdfrag`, `v11-isomercross`, `v7-crossphys`, `v7-xinst` | `e160` forward-frag, isomer-cross & cross-physics scorers | `v10`, `v9`, `v11`, `cp` |
| `bgunshui/casmi26-scorer-v2-model` | Complementary neural scorer checkpoints | `v162`–`v169` Cell 39 |
| `popwenman/casmi26-scorer-train-v80` (`kernel_source`) & `sanpier/casmi-spectrum-model-v1` | Dual-neural `v1 + v80` spectrum models | `v136`–`v169` backbone |
| `dmitriigluzdov/casmi26-fold-safe-fpnet`, `prvsiyan/casmi26-fp-models-v6`, `ishankarnick/casmi-scorer-x1full`, `taeyangg4/casmi26-fr3to25-clean` | `FPNet` 6-model bank, `x1full`, and fragment 3–25 reranker | `fp_single_*`, `fp_merged_*`, `fr3to25` |
| `ahmedberatozer/casmi26-dreamsfp-d2` | **13th SSL Channel (`DreamsFP D2`)** | `dreamsfp_d2.pt`, `dreams_model.py` (`v163`–`v169`) |
| `ahmedberatozer/casmi26-iceberg`, `ahmedberatozer/casmi26-glacier` | **Forward MS/MS Physics** (`coleygroup/ms-pred`) | `gen.pt`, `inten.pt`, `glacier.pt`, `*.whl.ice` (`RDKit 2025.03.6`) |
| `metric/rdkit-2026-3-3-wheel` | Exact grader chemistry engine | Offline `rdkit-2026.3.3` wheel (`InChIKey-14` parity) |

### C. Custom Trained Private Datasets (All `10` Backed Up Directly in Git `bundles/` — Zero Kaggle Dependency)
| Kaggle Dataset Slug | Git Backup (`bundles/`) | Contents & Role |
|---|---|---|
| `abhishek6545/casmi26-meta-ranker-v164` | [**`bundles/v164_ens52/`**](../bundles/v164_ens52/) (`1.93 MB`) | **`#1` Private (`0.391`) model:** `ens52_models.json.zlib`, `ens52_linear_mlp.npz`, `meta_ranker_infer.py` |
| `abhishek6545/casmi26-choice79-v169` | [**`bundles/choice79_v169/`**](../bundles/choice79_v169/) (`3.27 MB`) | `Choice79` model: `choice79.npz`, `choice79.py` |
| `abhishek6545/casmi26-v25-phase3-gbdt` | [**`bundles/v25_gbdt36/`**](../bundles/v25_gbdt36/) (`384 KB`) | Historical 36-feature monotonic GBDT (`phase3_monotonic_gbdt36.npz`) |
| `abhishek6545/casmi26-meta-ranker-v165`–`v167` | [**`bundles/v165_v167_infer/`**](../bundles/v165_v167_infer/) (119.6 MiB) | Full `SetT79` + `Class3DualContrastNet` (`class3_dual_contrast_net.pt`, `meta_arrays.npz`, `meta_models.json.zlib`) |
| `abhishek6545/casmi26-spec2mol-np` | [**`bundles/spec2mol_np/`**](../bundles/spec2mol_np/) (`127.3 MB` split) | Lossless 2-part `spec2mol_np_best.pt.part0/1` (`python bundles/spec2mol_np/restore_spec2mol_ckpt.py` restores `.pt` with SHA256 verification) + `dreams_model.py`, `spec2mol_runtime.py` |
| `abhishek6545/casmi26-ms2deepscore` | [**`bundles/ms2deepscore/`**](../bundles/ms2deepscore/) (`4.41 MB`) | `ms2deepscore_clean_library.pt` (conditional shield `min_direct=0.50`) |
| `abhishek6545/casmi26-reranker-v21` / `v22` | [**`bundles/reranker_v21_v22/`**](../bundles/reranker_v21_v22/) (`13.9 MB`) | `reranker_v21_bundle.pt` + `reranker_v22_bundle.pt` listwise timsTOF isomer rerankers |
| `abhishek6545/casmi26-coverage-pubchemlite` | [**`bundles/coverage_pubchemlite/`**](../bundles/coverage_pubchemlite/) (`4.81 MB`) | `pubchemlite_curated.parquet` (`113,323` structures) + audit & key lists |
| `abhishek6545/casmi26-theobroma-np-library` | [**`bundles/theobroma_np_library/`**](../bundles/theobroma_np_library/) (`21.25 MB`) | `theobroma_np_candidates_indexed.parquet` |
| `abhishek6545/casmi26-mist-ft` | [**`bundles/mist_ft/`**](../bundles/mist_ft/) (`58.05 MB`) | `mist_ft_best.ckpt`, `mist_min_infer.py`, `mist_src.zip` |

---

## 2. Five Ways to Reproduce Results or Build a Similar System

### Method 1 — Direct Submission Replay (Exact Result, Zero Retraining)
If you want to re-run or verify our exact **`0.391` Private (`v164`)** or **`0.532` Public (`v163`/`v162`)** submissions on Kaggle without rebuilding anything locally:
```powershell
kaggle kernels push -p kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v164_kernel   # #1 Private (0.391 / 0.521)
kaggle kernels push -p kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v163_kernel   # #2 Private (0.371 / 0.532)
kaggle kernels push -p kernels/01_rank1_to_3_private_0.370_to_0.391/kaggle_v162_kernel   # #3 Private (0.370 / 0.532)
kaggle kernels push -p kernels/02_zenith_private_0.367_to_0.368/kaggle_v134_kernel       # #4 Private (0.368 / 0.499)
kaggle kernels push -p kernels/02_zenith_private_0.367_to_0.368/kaggle_v125_kernel       # #5 Private (0.367 / 0.492)
```
*(Every `kernel-metadata.json` already pins all dataset slugs, `enable_gpu: true`, `enable_internet: false`, and offline RDKit wheel loading.)*

### Method 2 — Rebuild Notebooks From Upstream Pin + Bundles (Deterministic Patching)
To inspect, verify, or customize our exact Cell 38 (`C2a` in-place swap) and Cell 39 (`DreamsFP D2` + `Ens52MetaRanker`) patches before generating fresh notebooks:
```powershell
# 1. Pull pinned upstream control notebook
kaggle kernels pull cosmorin/how-to-reach-silver-casmi26-0-532-reproduction -p artifacts/ref_kernels/casmi_20261214/3 -m

# 2. Rebuild any of the final variants deterministically (verifies SHA256 hashes & AST)
python scripts/build_iter17_kernel.py                 # -> artifacts/kaggle_v162_kernel/
python scripts/build_v163_kernel.py                   # -> artifacts/kaggle_v163_kernel/
python scripts/build_v164_kernel.py                   # -> artifacts/kaggle_v164_kernel/
python scripts/build_v165_strict_rescue_kernel.py     # -> artifacts/kaggle_v168_strict_kernel/
python scripts/build_choice79_cpu.py                  # -> artifacts/kaggle_v169_cpu_bounded_kernel/
python scripts/build_cpu_ports_v164_v165_v168.py      # -> CPU-bounded ports
```

### Method 3 — Train a Similar Model From Scratch on Your Own Data / Spectra
Follow our **6-step domain-invariant pipeline** so your trained ranker generalizes instead of overfitting public library densities (`0.648 -> 0.314` trap):
1. **Build Leak-Free Natural Product Gates (`DC / D1 / D2`):**
   ```powershell
   python scripts/build_np_holdout_benchmark.py --tiers DC,D1,D2
   python scripts/build_timstoof_disjoint_benchmark.py
   ```
2. **Train Base Embedding & Similarity Models (Optional Modular Channels):**
   ```powershell
   python scripts/train_ms2deepscore_model.py          # Spectral similarity shield
   python scripts/train_spec2mol_np.py                 # External NP candidate generator
   python scripts/train_reranker_v22_timstof.py        # Listwise timsTOF isomer reranker
   python scripts/swarm_class3_train_contrastive.py    # Contrastive Class-3 rescue encoder
   ```
3. **Construct Candidate Evidence Cache & Extract Domain-Invariant Features:**
   ```powershell
   python scripts/swarm_meta_ranker_build_cache.py     # Assembles top-25 signals across tiers
   ```
   *(Critical rule: exclude `d_max`, library source flags, and query IDs so trees learn **relative consensus across orthogonal encoders** rather than dataset shortcuts.)*
4. **Train 5-Fold `GroupKFold` Heterogeneous Ensemble (`LGBMRanker + LGBMCls + LogReg + MLP`):**
   ```powershell
   python scripts/swarm_meta_ranker_cv.py
   python scripts/swarm_meta_ranker_ablation.py
   python scripts/swarm_meta_ranker_transfer_check.py  # Verify Enveda <-> Masaryk transfer
   ```
5. **Export Zero-Pickle Portable Bundle (`.json.zlib` + `.npz`):**
   ```powershell
   python scripts/swarm_meta_ranker_export_bundle.py
   ```
6. **Verify Against Promotion Gate (`DC` Improves, `D1` Never Regresses, Scaffold 95% CI > 0):**
   ```powershell
   python -m pytest -q -p no:cacheprovider tests/test_v164_iter17_ens52.py tests/test_v31_residual_rule.py
   ```

### Method 4 — CPU-Only / Low-GPU-Quota Reproduction
If you lack GPU quota or want local CPU verification on standard hardware:
- Use `scripts/build_cpu_ports_v164_v165_v168.py` (transplants verified CPU thread bounds `CPU_PATCH_CELLS = (0, 5, 6, 8, 35)` and `map_location='cpu'`).
- Run `pytest tests/test_cpu_ports_v164_v165_v168.py` to execute live CPU inference across the four NP smoke slates locally before any remote push.

### Method 5 — Adapting This Architecture to Another Molecular MS/MS Benchmark (CASMI / GNPS / MassSpecGym)
To port `MoleculeID-MS` to a new high-resolution mass spectrometry dataset:
1. Swap adduct offset (`PPM_OFFSET = 1.4` in `src/core/adducts.py`) by measuring median `precursor_error_ppm` on your instrument's calibration scan (`scripts/audit_timstof_training_feasibility_20261212.py` shows the pattern).
2. Curate domain-matched candidate pools (`scripts/curate_pubchemlite_coverage.py`) **only after verifying pool dilution vs coverage trade-offs on a disjoint `D2` gate** (avoid naive raw dumps).
3. Canonicalize all candidate pools & predictions using the target benchmark's exact RDKit tautomer/InChIKey version before training or ranking.
4. Keep confident direct library matches protected (`Sovereign Shield >= 0.80` + `K >= 10` fragment peak corroboration), and apply a zero-`d_max` heterogeneous meta-ranker (`Ens52`) strictly on ambiguous isomer slates (`margin >= 0.35`).
