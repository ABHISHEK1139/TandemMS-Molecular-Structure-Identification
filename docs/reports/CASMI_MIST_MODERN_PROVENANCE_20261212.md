# Modern MIST CANOPUS GLACIER augmentation provenance — 2026-12-12

The official modern MIST CANOPUS random-2M augmentation is mapped to the CANOPUS-specific GLACIER checkpoint. Primary author documentation says that this simulator trains on the CANOPUS/NPLIB1 labeled training split, including retrieval fine-tuning. It is not documented as the separate MSG-only generator. The cited paper explicitly limits GLACIER training to the supplied benchmark training data; no NIST use was found in this chain. The exported weights omit row-level training and initialization history, so the documentation is stronger evidence than the checkpoint metadata for the measured-source claim.

This audit downloaded the 54,265,821-byte generator and small primary source documents. It downloaded zero bytes of the roughly 40 GB synthetic archives. The [machine-readable record](../artifacts/validation/mist2026_20261212_canopus_glacier_provenance.json) preserves source URLs, SHA-256 hashes, exact quotations, all retained hyperparameters, and limitations. The [reproduction script](../artifacts/mist2026_eval/audit_modern_generator_provenance.py) uses the existing project environment and exclusively creates the result.

## Generator identity and augmentation chain

The [MIST README at commit 16611b064d6879e1ee6e50a4f97413940835f3e4](https://raw.githubusercontent.com/coleygroup/MIST/16611b064d6879e1ee6e50a4f97413940835f3e4/README.md) explicitly maps the CANOPUS (NPLIB1) row to `canopus-synthetic` (random 2M molecules), `canopus-aug`, and generator `canopus-glacier`. Its MSG row separately maps refined-4M augmentation to `msg-glacier`.

The [training recipe](https://raw.githubusercontent.com/coleygroup/MIST/16611b064d6879e1ee6e50a4f97413940835f3e4/configs/aug/canopus.yaml) names the synthetic source `random_pubchem_2m_glacier20`, the synthetic cache `data/compact/canopus/synthetic`, and the real source `canopus_train`. The [official artifact catalog](https://raw.githubusercontent.com/coleygroup/MIST/16611b064d6879e1ee6e50a4f97413940835f3e4/src/mist/artifacts.json) resolves `canopus-glacier` to [the released generator](https://zenodo.org/records/24964821/files/glacier_canopus.ckpt).

| Artifact | Verified SHA-256 / identity |
|---|---|
| [Downloaded CANOPUS generator](../assets/mist2026/glacier_canopus.ckpt) | `0d6d9e13a40f29e12e13f7502ff6e8d9e02fb5039c82cb1663faa183532d623f`; 54,265,821 bytes; matches the published catalog |
| Original generator checkpoint named inside the release | `3ebeb57ce49c4814119d4b9f954c2bb39a8bdde6489da3aebb928ecd3617c363`; original file not available or independently inspected |
| [Modern augmented MIST used in the NP comparison](../assets/mist2026/mist_canopus_aug.ckpt) | `9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195` |
| [MIST artifact catalog](../artifacts/external_models/mist2026/MIST-main/src/mist/artifacts.json) and [SOUR copy](../assets/mist2026/SOUR_mist_artifacts_c616e5cb.json) | Both `99370fa551955fa7a801f5402f237970b65a135037e6295672c638e0bfde0fc7`; parsed catalogs are exactly equal |
| [Saved primary paper HTML](../assets/mist2026/SOUR_2612_12176v1.html) | `630ad8c99410049ae0d3c48ab267cbe88ffd842dcd51a1cb20b749a2280f1755` |

## Primary measured-source statements and exact binding

[SOUR, arXiv:2612.12176v1](https://arxiv.org/abs/2612.12176v1), submitted December 7, 2026 by Hongxuan Liu, Mrunali Manjrekar, Runzhong Wang and Connor W. Coley, contains the relevant direct statements:

- [Section 5.1](https://arxiv.org/html/2612.12176v1#S5.SS1): **“In all settings, GLACIER is only trained on the provided labeled training datapoints;”**
- [Appendix A.3](https://arxiv.org/html/2612.12176v1#A1.SS3): **“We train one simulator on each benchmark’s labeled training split and keep it fixed during encoder adaptation and decoder training.”**
- [Appendix A.3](https://arxiv.org/html/2612.12176v1#A1.SS3): **“NPLIB1 adds retrieval fine-tuning against formula-matched and graph-mutated decoys,”** followed by the stated learning rate of 2.7×10⁻⁴ and an entropy-based ranking loss.

These statements bind to the MIST release through the SOUR implementation at [commit c616e5cbebadb310c1d6b0e8653b32318f4ef864](https://github.com/coleygroup/SOUR/tree/c616e5cbebadb310c1d6b0e8653b32318f4ef864):

1. The [SOUR artifact catalog for MIST](https://raw.githubusercontent.com/coleygroup/SOUR/c616e5cbebadb310c1d6b0e8653b32318f4ef864/src/mist/artifacts.json) is byte-identical to the inspected MIST catalog, including the exact generator URL and SHA-256.
2. The [download script](https://raw.githubusercontent.com/coleygroup/SOUR/c616e5cbebadb310c1d6b0e8653b32318f4ef864/scripts/01_download.sh) explicitly downloads the MIST release with `mist-download $DS-glacier --output-dir checkpoints` for `DS=msg,canopus`.
3. The [simulation script](https://raw.githubusercontent.com/coleygroup/SOUR/c616e5cbebadb310c1d6b0e8653b32318f4ef864/scripts/03_build_synthetic.sh) sets `NAME=canopus_all` and `GLACIER=checkpoints/glacier_$DS.ckpt` on its CANOPUS branch.
4. The actual released CANOPUS checkpoint retains `lr=0.00027`, `contr_loss_fn="entropy"`, and `contr_weight=1.0`, matching the paper's NPLIB1 retrieval fine-tuning description. Its architecture also matches: hidden width 256, five graph layers, four fragment-decoder layers, three layers in each intensity module, 200 fragment slots and six maximum broken bonds. These matches corroborate the explicit catalog and script binding; architecture alone would not prove training provenance.

The [saved download script](../assets/mist2026/SOUR_01_download_c616e5cb.sh) has SHA-256 `176a0e766065e67fa1db29cea8cfd5935ae8faa5b1b627090e87b972bcc82ed2`; the [saved simulation script](../assets/mist2026/SOUR_03_build_synthetic_c616e5cb.sh) has SHA-256 `3e6c9996e66a4d956b23acc66777572ca87872a550f27fb5dfe3ec7c94998a88`.

## What the weights establish and what remains unverified

The downloaded file is an inference export with exactly these top-level keys: `state_dict`, `hyper_parameters`, `pytorch-lightning_version`, `epoch`, `global_step`, `checkpoint_kind`, and `source_checkpoint_sha256`. It records `checkpoint_kind="glacier_inference_release"`, epoch 19, step 2,860, and Lightning 1.9.5. Its hyperparameters do not identify a dataset, training paths, training-row manifest, or a warm-start checkpoint. The retained original-checkpoint hash identifies a precursor file but does not reveal that file's training data.

The measured-source conclusion therefore rests on explicit primary author statements bound to the exact released asset. It supports CANOPUS/NPLIB1-only measured training and supplies no evidence of NIST training. It does not independently reproduce the training rows or establish every initialization step. The MIST README's mapping of random-2M augmentation to this generator was checked; the random-2M archives and their generation manifests were not fetched, so no archive-level generator hash was verified.

The generic [ms-pred README at the tested dependency commit](https://raw.githubusercontent.com/coleygroup/ms-pred/708148c2a8eb0c32120644436fefd2fe90cd2214/README.md) distinguishes licensed NIST models from open MassSpecGym models and links a separate MSG-trained GLACIER checkpoint. That generic statement alone cannot establish the provenance of the CANOPUS-specific weights. The [MIST GLACIER compatibility documentation](https://raw.githubusercontent.com/coleygroup/MIST/16611b064d6879e1ee6e50a4f97413940835f3e4/docs/glacier.md) further says these released MSG and CANOPUS weights use membership-aware intensity attention and crossing-bond features absent from the standard upstream `JointModel`; substituting a generic upstream model is not identity evidence.

The [MIST notice](https://raw.githubusercontent.com/coleygroup/MIST/16611b064d6879e1ee6e50a4f97413940835f3e4/NOTICE.md) states that dataset and model downloads are distributed through Zenodo under MIT. This addresses the published distribution license. Competition eligibility, measured-source lineage, and held-out cohort overlap remain separate questions. This audit did not request host/author approval or modify any external dataset.

The previously measured CANOPUS source/compact training-row discrepancy remains unresolved. Synthetic molecule overlap with the CASMI NP cohort also remains unmeasured; the conservative 212 measured-source-absent identities are not proven absent from synthetic training. The legacy 2023 CANOPUS fingerprint model used ICEBERG augmentation, a distinct lineage documented in [the legacy provenance report](CASMI_MIST_LEGACY_PROVENANCE_20261212.md); this modern GLACIER evidence does not resolve the legacy forward-model chain.
