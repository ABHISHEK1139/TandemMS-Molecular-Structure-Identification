# MIST MSG v2 measured-source review — 2026-12-12

The fixed released MSG no-synthetic checkpoint fails the prespecified NP promotion gate. Its inference and numerical audit pass. The release publishes enough measured-source metadata for a complete official-identity overlap census; CANOPUS-absence subsets remain CANOPUS subsets throughout.

## Exact checkpoint and recipe

The [Zenodo v2 release](https://zenodo.org/records/24964821), published 2026-12-08, explicitly says it replaced the MSG noaug checkpoint with the **step-12,000 EMA weights trained on measured MassSpecGym spectra**. The [download catalog](../artifacts/external_models/mist2026/MIST-main/src/mist/artifacts.json) and downloaded [checkpoint](../artifacts/external_models/mist2026/mist_msg_noaug.ckpt) agree on SHA-256 `97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447`.

The [execution receipt](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/execution_receipt.json) records strict EMA loading, 72,296,996 parameters, 1,024 hidden dimensions, a 4,096-bit output, `dataset_name=msg_all`, `synthetic_training=false`, and source-checkpoint SHA-256 `0890a22dc385ccc4cf29d3739f11a23fd456e4f3eda2ce5a9c2cc2611ee263a9`. The exported payload retains a sanitized inference configuration. The [exporter](../artifacts/external_models/mist2026/MIST-main/scripts/export_scaled_release.py) deliberately removes training paths, optimizer state and most training metadata; the payload does not itself contain an exact row-draw ledger or dataset-manifest binding.

The [published noaug recipe](https://github.com/coleygroup/MIST/blob/16611b064d6879e1ee6e50a4f97413940835f3e4/configs/noaug/msg.yaml) uses one real source, `data/compact/msg/train`, and a separate validation cache. It declares seed 20260920, AdamW learning rate 0.0000375, weight decay 0.000001, global batch 308, EMA decay 0.9995 and validation every 3,000 steps. The [training documentation](../artifacts/external_models/mist2026/MIST-main/docs/training.md) says the noaug recipes run to at most 30,000 steps and export their best validation checkpoint; this specific v2 artifact is step 12,000.

Here, **noaug means no synthetic training source**. The recipe still enables spectrum augmentation probability 0.5, peak-drop probability 0.1, intensity jitter standard deviation 0.2, and model dropout. It must not be described as having no regularization or no measured NP exposure.

## Measured data and exact accessible manifests

The [MassSpecGym paper, sections 3.3–3.4](https://arxiv.org/html/2410.23326v3), describes measured spectra collected from **MoNA, MassBank, GNPS and in-house MSnLib**, standardized and filtered. Its benchmark includes approximately 231,000 spectra from 29,000 structures and uses molecular-edit-distance clustering followed by metadata stratification for its benchmark split. Those are statements about the underlying benchmark. This audit does not independently recompute MCES distances, and the checkpoint release does not identify the newer MassSpecGym 1.5 molecular-standardization revision. Published source labels and split assignments are the operational evidence used here.

Both required release archives downloaded successfully and matched the full SHA-256 values in the published catalog:

| Archive | Bytes | SHA-256 |
|---|---:|---|
| `msg_all.tar.gz` | 292,073,888 | `f8665e6a3be019ddb6adaa5f87bc670634d4bb5965fdd3e583bd81918008463c` |
| `msg_compact.tar.gz` | 15,682,874 | `a19e657a802cf5869d97b3486c7ce41021cba9c9a6279818e5d186307e3e7a35` |

The [inventory](../assets/mist2026/msg_metadata/inventory.json) records archive members and extracted metadata hashes. The [source labels](../assets/mist2026/msg_metadata/data/msg_all/labels.tsv) and [source split table](../assets/mist2026/msg_metadata/data/msg_all/splits/split.tsv) each contain 231,104 entries. Labels include spectrum ID, molecular SMILES, provided connectivity key, formula, adduct, instrument, collision energies and precursor. Their dataset field says MassSpecGym; it does not supply an independently verified row-level MoNA/GNPS/MassBank/MSnLib source classification.

The released compact manifests contain these logical selections:

| Split | Logical rows | Manifest |
|---|---:|---|
| Training | 194,119 | [training manifest](../assets/mist2026/msg_metadata/data/compact/msg/train/manifest.json) |
| Validation | 19,429 | [validation manifest](../assets/mist2026/msg_metadata/data/compact/msg/val/manifest.json) |
| Test | 17,556 | [test manifest](../assets/mist2026/msg_metadata/data/compact/msg/test/manifest.json) |

Each manifest declares `kind=real_spectrum`, `source_type=real`, the expected split and a source-manifest SHA-256. These selections are self-contained materialized parts rather than unresolved external indexed views. The upstream [dataset reader](../artifacts/external_models/mist2026/MIST-main/src/mist/data/datasets.py) maps collision-specific sample names back to source IDs using `_collision `; [cache construction](../artifacts/external_models/mist2026/MIST-main/src/mist/data/build_all_cache.py) writes provided connectivity keys into the structure sidecar.

## Independent official-identity census

The reproducible [metadata downloader](../scripts/download_mist2026_msg_metadata.py) extracts only labels, splits, compact manifests, sample names and provided structure IDs. The independent [overlap auditor](../scripts/audit_mist2026_msg_overlap.py) uses RDKit **2026.03.3**, default `TautomerEnumerator.Canonicalize`, then the first 14 InChIKey characters. It canonicalizes every distinct released source literal plus all NP truth literals, and checks every logical compact row against its exact source label, provided connectivity sidecar and split. It does not trust provided source InChIKeys as the official scorer identity.

<!-- MSG_OVERLAP_RESULT_START -->
The exclusive [official-identity census](../artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json) passed with process exit 0 in 191.6 seconds. It canonicalized **32,205 distinct source/NP literals**, verified every one of the **231,104 logical compact rows**, and found **28,909 official identities** across the complete measured source.

| Released MSG selection | Official structures | NP overlap / 612 | NP absent / 612 |
|---|---:|---:|---:|
| Training, 194,119 rows | 22,730 | **515** | 97 |
| Validation, 19,429 rows | 3,183 | 32 | 580 |
| Test, 17,556 rows | 2,996 | 29 | 583 |
| All measured source labels | 28,909 | **576** | **36** |

The official train/validation, train/test and validation/test identity intersections are all **zero**. The three measured-source NP overlaps are disjoint: 515 + 32 + 29 = 576. Only **36/612** NP identities are absent from every released measured MSG label; **33** also satisfy the fixed raw/official identity-stability criterion. The full NP experiment is consequently dominated by known released-training membership, and cannot support a broad unseen-MSG generalization claim.

Provided source connectivity keys disagree with freshly computed raw keys in **272 rows**, and raw-to-official tautomer identity changes affect **13,932 source rows**. The census records both facts and uses independently canonicalized SMILES for official overlap. Compact structure sidecars are reconciled to the provided source keys; they are not mistaken for canonical scorer identity. The specific metadata/version cause of the 272 raw mismatches was not established. Upstream cache construction computes fingerprint targets from literal `record.smiles` and writes the provided key separately.

As a separate source-absence diagnostic, applying the already completed fixed paired result to the 36 all-MSG-source-absent identities gives DC **+0.027778**, D1 **+0.028108** and D2 **+0.025641** MRR@25 versus baseline. On the 33 identity-stable/source-absent identities, the changes are **+0.030303**, **+0.030664** and **+0.027972**. These small post-census sensitivities retain unsupported/no-score zeros and the frozen predictions. They do not change the prespecified full-cohort rejection, select a new checkpoint, or justify extrapolation to Kaggle.
<!-- MSG_OVERLAP_RESULT_END -->

Released-training membership describes the available gradient-training source. Released validation and test membership have different meanings and are reported separately. Even a complete released source census cannot prove which individual rows received a gradient before step 12,000 or establish exposure to every possible external source. The sanitized checkpoint and archive manifest hashes do not provide that stronger provenance chain.

The earlier **212/199** cohorts mean absence from all released **CANOPUS** measured labels, with the 199 cohort also restricting to raw/official-stable NP identities. They do not certify absence from MSG. Any new MSG-specific absence sensitivity is diagnostic, retains every eligible identity including unsupported/no-score zeros, and does not change the original fixed promotion criteria or choose model parameters.

## Fixed NP result and numerical verification

Inference used the unchanged modern adapter, the frozen candidate-derived formula plan and strict EMA weights: **6,282 formula pairs, 1,619 active molecule×tier records and 98,624 candidate scores**. No truth formula, new head, fusion selection or NP-driven tuning was introduced. The [inference receipt](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/inference.json) and [score audit](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/score_audit.json) bind scores SHA-256 `43a32ae5e2004866d86653a4427174533fdd1e1bb7178bb7633df23480d81294` to the frozen plan.

The [standalone report](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/standalone.json) retains all 612 official identities, and compares MSG with legacy fine-tuned MIST, modern CANOPUS FP inference and legacy contrastive inference. Unsupported inputs and absent truths receive zero credit; exact cosine ties receive their worst rank.

| Cohort | Standalone DC MRR@25 | Standalone D1/D2 MRR@25 |
|---|---:|---:|
| Full 612 | 0.244943 | 0.535016 |
| Identity stable 580 | 0.247794 | 0.552318 |
| CANOPUS-source absent 212 | 0.160030 | 0.444226 |
| Stable and CANOPUS-source absent 199 | 0.161182 | 0.459215 |

These are channel diagnostics, not Kaggle scores. D1 and D2 standalone equality follows from their shared retained-truth spectra and candidate plan.

The [fixed paired gate](../artifacts/validation/mist2026_msg_np_gate_decision_20261212.json) uses equal RRF k60, same-formula first-25 slot permutation, library cosine below 0.825, positive mode and at least eight positive finite protonated peaks. Full-cohort DC changes **0.372394 → 0.354855 (−0.017539)**; D1 changes **0.858770 → 0.848670 (−0.010100)**. DC yields 6/3/2/0 rescues at ranks 2/3/4/5 → 1, against 24 rank-1 damages. The result is **REJECT**. Both DC and D1 also regress in the identity-stable 580 sensitivity. D1 gains in the two CANOPUS-source absence slices do not satisfy the full fixed gate.

The isolated [output auditor](../scripts/audit_mist2026_msg_outputs.py) reconstructed all 31,435 literal Morgan fingerprints and all 98,624 saved cosine scores in float64; maximum error was **0.0**. It independently checked 7,344 standalone ranks, 1,836 paired ranks, 48 standalone and 30 paired metric groups, exact rational RRF scores, eligibility/formula/slot constraints, rescues/damage, rank bins and bootstrap intervals. The [independent verification](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/independent_verification.json) passed with process exit 0 and maximum metric error **1.7867651802561113×10⁻¹⁶**. Closed projection reports and their audit source were preserved.

## Enveda-180 source correction

The [Enveda-180 primary README](https://github.com/enveda/enveda-180) describes drug-like compounds from Enamine REAL space and a pipeline that reads acquired Bruker `.d` folders, extracts measured MS/MS spectra and curates them. “Simulated spectra” is therefore an incorrect description of Enveda-180. Drug-like manufactured compounds and their spectra can still differ materially from the competition's natural products; that domain-mismatch concern is separate from the physical acquisition being real.

This review establishes source availability, measured-only MSG recipe semantics and the negative fixed checkpoint result. It supplies no basis for a Kaggle performance forecast or promotion.
