# Model and data inventory

Run `python scripts/verify_archive.py` from the repository root to check the archived files before use. The [checksums](../docs/archive_checksums.json) cover the original bundles, archived kernels, validation JSON and early experiment records. Text files are checked with LF line endings.

| Directory | Purpose |
| --- | --- |
| [v164_ens52](v164_ens52/) | 52-feature ranking ensemble for v164 |
| [v165_v167_infer](v165_v167_infer/) | Later ranking models, contrastive weights and fingerprint selections |
| [choice79_v169](choice79_v169/) | Frozen Choice79 inference module and arrays |
| [spec2mol_np](spec2mol_np/) | Split model, reconstruction script and training history |
| [mist_ft](mist_ft/) and [ms2deepscore](ms2deepscore/) | Spectral inference assets |
| [reranker_v21_v22](reranker_v21_v22/) and [v25_gbdt36](v25_gbdt36/) | Earlier rankers |
| [coverage_pubchemlite](coverage_pubchemlite/) and [theobroma_np_library](theobroma_np_library/) | Curated candidate libraries |
| [early_experiments](early_experiments/) | Twenty-one research model files, stored under their original paths relative to the local artifacts folder |

For a historical experiment, copy the required early checkpoint to the corresponding path under `artifacts/` in a clean checkout. Check its [benchmark records](../docs/reports/benchmarks/) and the original trainer for architecture and preprocessing. Intermediate epochs, raw caches and third-party FPNet, DreaMS and MIST assets are outside this inventory. See the [external input registry](../docs/DATASETS_AND_REPRODUCTION_GUIDE.md).

## Ranking models

Run `python scripts/prepare_offline.py` from the repository root. The [ranker archive](v165_v167_infer/) stores shared inference code and separate model files for [v165](v165_v167_infer/v165/) (79 features), [v166](v165_v167_infer/v166/) (90 features) and [v167](v165_v167_infer/v167/) (87 features). Only v166 and v167 use the Class3 network and fingerprint indices.

An older setup may have put v165 weights in `artifacts/swarm_v167_bundle/`. If setup reports a mismatch, preserve that folder separately and run setup in a fresh checkout. Setup checks the version-specific files and refuses to overwrite differences.

## Historical checkpoints

The [early experiment directory](early_experiments/) includes the eight-model gradient boosting ensemble, the [Phase 3 monotonic models](early_experiments/validation/), the [out-of-fold ranker](early_experiments/v3_clean/checkpoints/), the [experimental MIST projection](early_experiments/mist2026_projection_20261212/) and distinct last training states from stages 02 and 05. The projection is an experimental head, separate from the large sparse fine-tuning checkpoints. Only load trusted pickle or PyTorch files. The archive verifier hashes files without deserializing them.
