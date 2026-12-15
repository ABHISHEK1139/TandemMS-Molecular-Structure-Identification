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
| [early_experiments](early_experiments/) | Twelve selected research checkpoints, stored under their original paths relative to the local artifacts folder |

For a historical experiment, copy the required early checkpoint to the corresponding path under `artifacts/` in a clean checkout. Check its [benchmark records](../docs/reports/benchmarks/) and the original trainer for architecture and preprocessing. Intermediate epochs, raw caches and third-party FPNet, DreaMS and MIST assets are outside this inventory. See the [external input registry](../docs/DATASETS_AND_REPRODUCTION_GUIDE.md).
