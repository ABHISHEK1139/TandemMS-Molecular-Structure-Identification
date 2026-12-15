# Attached legacy MIST runtime provenance — 2026-12-12

This is a practical provenance record for [the attached Kaggle dataset](https://www.kaggle.com/datasets/abhishek6545/casmi26-mist-ft). It records source, exact local assets, training lineage, and license evidence. It does not relicense third-party assets. No remote dataset was changed by this audit.

## Current assets and origin

| Asset | Origin and measured identity |
|---|---|
| [Source archive](../artifacts/kaggle_dataset_mist/mist_src.zip) | 110,514 bytes; SHA-256 `13a9bf56f9dbda9e908ba4f644cf52913651cd734ef17aa4920a27e6382e430e`; 45 Python files copied from the legacy [samgoldman97/mist repository](https://github.com/samgoldman97/mist/tree/126649324655f00f8a8707f75a0c0492b11cbb4f), with three local compatibility patches described below. |
| [Inference shim](../artifacts/kaggle_dataset_mist/mist_min_infer.py) | Project-written inference shim; byte-identical to [our source](../scripts/mist_min_infer.py); 6,362 bytes; SHA-256 `fb7b2d2a6ec8dfe77118cf66698c62fb50d8c9fe6e1b0aa7710d46d024f74af4`. |
| [Fine-tuned checkpoint](../artifacts/kaggle_dataset_mist/mist_ft_best.ckpt) | 60,750,303 bytes; SHA-256 `fec13abeae46d2807bf59a00d144220f2c4da74b78de815ad8fe327df9696fd2`; epoch 9, step 8,860, initialized from the public CANOPUS fingerprint checkpoint. |
| [Current dataset metadata](../artifacts/kaggle_dataset_mist/dataset-metadata.json) | Declares `CC0-1.0` for the dataset. This blanket label does not establish CC0 rights over the included third-party source or pretrained/derived weights. |

The [machine-readable package audit](../artifacts/validation/mist2026_20261212_legacy_runtime_provenance.json) records all hashes. All 45 zipped Python files exactly matched the corresponding local legacy source files. The local legacy repository commit is `126649324655f00f8a8707f75a0c0492b11cbb4f` with origin `https://github.com/samgoldman97/mist.git`.

Three source files differ from that upstream commit:

- [misc_utils.py](../temp_probe/mist/repo/src/mist/utils/misc_utils.py): compatibility for PyTorch Lightning logger imports and seeding API changes.
- [parallel_utils.py](../temp_probe/mist/repo/src/mist/utils/parallel_utils.py): optional pathos/multiprocess imports and a sequential fallback.
- [tune_utils.py](../temp_probe/mist/repo/src/mist/utils/tune_utils.py): optional Ray imports for inference deployments.

The inference shim supplies the import-time Lightning surface needed for the model to load without the training framework. These are local modifications to an MIT-licensed project; the original license notice still applies to the copied source.

## Exact source license and missing notice

The [upstream license at the recorded commit](https://raw.githubusercontent.com/samgoldman97/mist/126649324655f00f8a8707f75a0c0492b11cbb4f/LICENSE.md) and [the local original license](../temp_probe/mist/repo/LICENSE.md) are MIT, copyright 2022 Samuel Goldman. Their local SHA-256 is `0c264429c92bc49ecfdb357cc00a65711421688ba90b89d2a93e6d85cf9e357d`.

The explicit condition is: **“The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.”** Inspection of the attached source archive found no license or notice member. The inspected dataset directory contains only the three runtime assets and metadata, so it also lacks a separate upstream notice.

A corrected runtime package should include the complete MIT text below alongside the source archive and identify the upstream commit and three local compatibility changes. The project-written shim may receive an explicit project license only from its rights holder; no license for the shim is inferred solely from its authorship.

```text
MIT License

Copyright (c) 2022 Samuel Goldman

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Public checkpoint lineage and model license boundary

The base model is [mist_fp_canopus_pretrain.ckpt in the September 7, 2023 release](https://zenodo.org/records/8316682), linked by the [upstream download script](https://raw.githubusercontent.com/samgoldman97/mist/main_v2/quickstart/00_download_models.sh). The local file has 60,750,958 bytes, SHA-256 `a5a37e2b269f9a5ec483bd7fd2d3402257ce5f223270d534610fe41c7c4c5dea`, and **MD5 `949947d5af162d6aeefbf698262167e7`**, exactly matching the release. Its recorded state is epoch 233 / step 20,826.

The [Zenodo metadata](https://zenodo.org/api/records/8316682) declares license identifier `other-open`. The human-readable release says **“Other (Open)”** and **“No further description.”** The repository MIT license explicitly refers to software and associated documentation. It is evidence for the copied source license; the inspected sources do not give an equally explicit standard license for these separately released weights and training data. A blanket CC0 or confidently asserted MIT license for the weights would therefore exceed the evidence inspected here. Fine-tuning the weights does not itself resolve the upstream model license.

The model hyperparameters point to `data/paired_spectra/canopus_train/labels.tsv` and `splits/canopus_hplus_100_0.tsv`. The [legacy README](https://github.com/samgoldman97/mist/blob/126649324655f00f8a8707f75a0c0492b11cbb4f/README.md#data-) distinguishes public GNPS-derived `canopus_train`/NPLIB1 from the separate CSI2022 collection, which includes NIST and is not redistributed.

**The base model also used synthetic augmentation.** Actual checkpoint hyperparameters include:

```text
augment_data = true
forward_labels = data/paired_spectra/canopus_train/aug_iceberg_canopus_train/biomols_filtered_smiles_canopus_train_labels.tsv
forward_aug_folder = data/paired_spectra/canopus_train/aug_iceberg_canopus_train/canopus_hplus_100_0/subforms/
frac_orig = 0.6
```

The README describes this as an ICEBERG-generated biomolecule augmentation path. This audit has not independently traced the exact forward-model checkpoint, its complete training sources, or all synthetic molecule identities. The filenames and declared CANOPUS paths support a public-CANOPUS lineage; they do not by themselves prove every derivative source is NIST-free, local-NP-disjoint, or licensed CC0. Keep those uncertainties separate from the verified source-code MIT license and verified public model hash.

## Fine-tuning data are enveda-180, not NP transfer evidence

The project [selection script](../scripts/mist_build_finetune_set.py) reads the official competition training parquet, selects timsTOF spectra with at least 5 peaks, excludes the 60 legacy validation raw key14 identities, takes at most 2 spectra per raw structure, then takes 60,000 rows in file order. The [adduct filter](../scripts/mist_filter_adducts.py) removes unsupported ions and writes the positive model split. The [fine-tuning command](../scripts/mist_finetune.sh) loads the public base checkpoint and trains the same architecture.

The [exact row-selection audit](../artifacts/validation/mist2026_20261212_legacy_finetuning_source_rows.json) reproduced all 60,000source rows in order, matching SMILES, formula, adduct, precursor mass, and generated spectrum IDs to the saved labels. It found:

| Selection | Rows | Actual source |
|---|---:|---|
| Original selected spectra | 60,000 | enveda-180 only |
| Ion-compatible filtered set | 31,505 | enveda-180 only |
| Training split used for gradients | 28,345 | enveda-180 only |
| Validation / test split | 1,577 / 1,583 | enveda-180 only |

The actual training split contains 14,624 unique SMILES; all filtered labels contain 16,249. Some of these molecules also occur in other public libraries, so a structure-only join produces mixed source names. That does not mean those other libraries supplied spectra to this fine-tuning selection; exact row reconstruction establishes the source used here.

The checkpoint hyperparameters identify 10 epochs, learning rate 0.0003, the positive labels and split, and the public base model. The stored best epoch is 9. Fine-tuning uses the competition's own training data, which is a distinct question from rights to republish raw spectra or relicensing derivative model weights. This report does not infer a blanket CC0 grant from competition access. The enveda-180 fine-tuning composition also means old drug-enriched diagnostic gains are not evidence of transfer to independent NP structures.

## Practical disposition

Keep the published dataset unchanged during this read-only provenance audit. Before a corrected dataset version is published, prepare a concrete package with the full upstream MIT notice, exact source/model hashes, local patch description, explicit author licensing for project-written additions, and accurate source/model/data provenance. Replace the broad CC0 representation only with terms supported for each component. The pretrained weight license and synthetic forward-model chain remain unresolved in the inspected evidence; record them explicitly rather than silently assigning a new license.
