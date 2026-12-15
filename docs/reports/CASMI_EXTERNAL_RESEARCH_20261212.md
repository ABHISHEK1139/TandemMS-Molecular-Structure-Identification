# CASMI external research — 2026-12-12

Primary-source research recorded on 2026-12-12. This report distinguishes published claims, executable assets, local measurements, and unknowns. It does not predict a Kaggle score from external benchmark numbers.

## Decision supported by this research

The most immediately testable new asset is the official `coleygroup/MIST` implementation and its December 8, 2026 v2 checkpoint release. A bounded comparison against our fine-tuned legacy MIST is justified. A claim that the newer model will reach 0.60, 0.70, or win CASMI is not supported by the sources. Its value must be measured on frozen, leakage-audited natural-product cohorts and then against the frozen deployed stack.

The measured-only MSG v2 checkpoint was a practical first comparator because it avoids a synthetic-training provenance chain and uses a substantially broader measured dataset than CANOPUS. CANOPUS-aug subsequently improved standalone ordering on the frozen NP candidate plan, including the conservative measured-source-absent slice. **Both modern and legacy fingerprint channels failed the frozen paired fusion gate and are rejected for promotion. The separately released official CANOPUS contrastive retrieval model also fails the prespecified source-absent sensitivity gate, despite small full-cohort gains.** All three experiments are closed without channel activation or submission. The download, runtime compatibility diagnostic, NP measurements, and augmentation provenance are recorded below.

## Competition facts and verification limits

Competition: [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The project uses molecule-level MRR@25 with up to 25 semicolon-joined SMILES. Official identity is RDKit 2026.03.3 tautomer canonicalization followed by the first 14 InChIKey characters.

The root agent checked authenticated Kaggle API metadata on December 12: team best 0.524 and current leader 0.591. This report did not independently reproduce that API result. Earlier project notes saying the current leader is 0.575 or claiming a fixed public-method ceiling are dated observations, not current facts or mathematical bounds.

The search-indexed official [external-data clarification, discussion 750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330) said the restriction against open noncommercial-license data had been removed, while proprietary or unequally accessible data remained prohibited, including NIST and derivative model weights. Indexed [discussion 750252](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750252) included host confirmation that the questioned open weights were allowed. Indexed [discussion 760387](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760387) discussed reproducible data/model provenance. These are useful official-source leads, but direct web fetching returned only Kaggle's JavaScript shell, not the complete discussion text. The complete current rules should be read through authenticated Kaggle before relying on an edge-case interpretation.

Authenticated competition metadata checked by the root agent on December 12 reports a deadline string of `2026-12-14 23:59:00`. The SDK returned a naive datetime, so its timezone has not been independently established. The exact API output is preserved in [the deadline evidence](../artifacts/validation/competition_deadline_20261212.json). No external messages were sent to hosts or model authors.

## Official modern MIST: executable release

Primary sources:

- [Official repository](https://github.com/coleygroup/MIST), inspected commit [16611b064d6879e1ee6e50a4f97413940835f3e4](https://github.com/coleygroup/MIST/tree/16611b064d6879e1ee6e50a4f97413940835f3e4).
- [December 8 v2 Zenodo record](https://zenodo.org/records/24964821), DOI [10.5281/zenodo.24964821](https://doi.org/10.5281/zenodo.24964821).
- [Official artifact catalog and SHA-256 values](https://raw.githubusercontent.com/coleygroup/MIST/main/src/mist/artifacts.json).
- [Data contracts and preprocessing](https://raw.githubusercontent.com/coleygroup/MIST/main/docs/data.md), [training documentation](https://raw.githubusercontent.com/coleygroup/MIST/main/docs/training.md), [package dependencies](https://raw.githubusercontent.com/coleygroup/MIST/main/pyproject.toml), [license/provenance notice](https://raw.githubusercontent.com/coleygroup/MIST/main/NOTICE.md).

Zenodo v2 explicitly replaces `mist_msg_noaug.ckpt` with step-12,000 EMA weights trained on measured MSG spectra. It also supplies synthetic feature rows linked to their source molecule and simulation conditions. These are EMA inference checkpoints, not full optimizer/training-state snapshots.

| Checkpoint | Primary training data | Download | SHA-256 |
|---|---|---|---|
| MSG noaug | Measured MSG training split | [mist_msg_noaug.ckpt](https://zenodo.org/records/24964821/files/mist_msg_noaug.ckpt) | `97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447` |
| MSG aug | MSG measured + refined-4M GLACIER spectra | [mist_msg_aug.ckpt](https://zenodo.org/records/24964821/files/mist_msg_aug.ckpt) | `9f251d772f68315ba6fe2dc75a3b2e1ec477d3f41ffbeaf5143749157b67b177` |
| CANOPUS noaug | Measured CANOPUS/NPLIB1 training split | [mist_canopus_noaug.ckpt](https://zenodo.org/records/24964821/files/mist_canopus_noaug.ckpt) | `ff1f6897ca3b77eeed5ee17efc46ede61f80db0579bf028fffb85b86cb07752c` |
| CANOPUS aug | CANOPUS measured + random-2M GLACIER spectra | [mist_canopus_aug.ckpt](https://zenodo.org/records/24964821/files/mist_canopus_aug.ckpt) | `9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195` |

Each MIST checkpoint is approximately 289.2 MB. MSG v2 MD5 is `1e3d1f51c6327ec4857b549be9eff429`. Locally downloaded MSG v2 SHA-256 was verified on December 12 and exactly matched the official catalog.

The released compact real-data selections are described as 194,119 / 19,429 / 17,556 MSG train/validation/test rows and 9,181 / 401 / 819 CANOPUS rows. These are published feature-row counts, not necessarily unique structures or every collision-energy row in source spectra.

Local inspection found a material discrepancy: the official SHA-256-verified CANOPUS compact archive (`a0f37bf096dccff22c706532c5ddbf841145f28a98173414fbf9f76b5d34dcb8`) actually declares 6,810 training rows, with collision-specific names such as `CCMSLIB00000001563_collision nan`; validation/test are 401/819. The current source says CANOPUS merges collisions and Zenodo describes 9,181 training rows. Public source labels have base spectrum IDs; removing only the final `_collision ` suffix maps compact names to those labels. The archive inventory is preserved under the local model metadata. The exact checkpoint training row selection must not be inferred solely from the current source or prose counts.

Synthetic MSG contains 78,450,460 feature rows from 3,922,523 molecules across seven archives totaling about 70 GB. Synthetic CANOPUS contains 40,000,000 rows from 1,999,505 molecules across four archives totaling about 40 GB. CANOPUS uses two positive adducts, Orbitrap/QTOF and five energies (10–50 eV), with 20 settings per molecule. The documentation says CANOPUS benchmark validation/test connectivity IDs were removed before random molecule sampling. This does not establish disjointness from CASMI or our local heldouts.

### Provenance and overlap boundaries

The official notice states code plus separately released Zenodo datasets/models are distributed under MIT. The declared measured sources are MSG and public CANOPUS/NPLIB1. Synthetic rows include `molecule.npy` and `condition.npy` linked to SMILES/InChIKey/formula in `molecules.h5` and settings in `conditions.tsv`; full predicted peaks and atom masks are also provided. These make identity overlap auditable. They do not replace that audit.

A December 12 canonical-identity audit of the fresh pure-NP cohort found **331/612 structures (54.08%)** in the SHA-256-verified public compact CANOPUS **training** selection; 298 of the cohort's 544 supported unique structures overlap. Across the entire public measured CANOPUS source labels (train, validation and test combined), **400/612** overlap. This leaves a conservative **212-structure no-measured-CANOPUS-source-overlap slice**, whose official keys are recorded in [the overlap audit](../artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json). The source-label file was extracted from the first archive member with a bounded 16 MB transfer; its own SHA-256 is recorded, but the complete source-archive checksum was not verified. Compact names and the complete compact archive were verified against official SHA-256. Synthetic random 2M overlap remains unmeasured even on the 212-structure slice, so augmented-model validation is not certified independent of training truth identities.

GNPS-derived measured spectra can overlap our reference data, and randomly sampled PubChem molecules can overlap local truths. Licensing eligibility, benchmark test-disjointness, and local validation disjointness are separate questions. Do not describe an unmeasured overlap as zero.

### Architecture and minimal runtime

[ScaledMIST source](https://raw.githubusercontent.com/coleygroup/MIST/main/src/mist/models/scaled_mist.py) constructs a 72,296,996-parameter model from the checkpoint configuration: hidden size 1024, four peak-attention layers, 16 heads, four refinement stages, pairwise formula features, and 4096-bit radius-2 Morgan output without chirality. It omits the legacy MAGMa fragment head. These weights cannot be loaded into legacy `MistNet`.

Python >=3.10 and PyTorch >=2.7 are documented. Direct model imports need NumPy, PyTorch and RDKit; the complete package additionally declares h5py, pandas and PyYAML. Lightning, pathos and Ray are unnecessary for the new inference model. CPU inference is explicitly supported. Run the new and legacy packages in separate processes because both are named `mist`.

```python
from mist.models.scaled_mist import ScaledMIST
checkpoint = torch.load(path, map_location="cpu", weights_only=False)
model = ScaledMIST(**checkpoint["config"]["model"])
model.load_state_dict(checkpoint["ema_model"], strict=True)
model.eval()
with torch.inference_mode():
    probabilities, auxiliary = model(batch)
```

[Official spectrum-only inference](https://raw.githubusercontent.com/coleygroup/MIST/main/src/mist/data/input_signal.py) intentionally never reads target fingerprints or structure IDs. Its CLI restricts inputs to canonical MSG/CANOPUS caches and matching model dataset identities. CASMI inference should use an honest adapter and direct model call; do not relabel CASMI caches as a canonical benchmark dataset to bypass those checks.

### Input adapter contract

[Official featurizer](https://raw.githubusercontent.com/coleygroup/MIST/main/src/mist/data/featurizers.py) sorts assigned fragments by transformed intensity, retains the ten strongest, then appends a precursor-formula CLS token with intensity 1.0. Exactly one CLS token is valid. Forms use element order `C H As B Br Cl Co F Fe I K N Na O P S Se Si`; fragment token type is 0 and CLS is 3.

Model tensors: `form_vec [B,11,18] float32`, `ion_vec [B,11] int64`, `intens [B,11] float32`, `types [B,11] int64`, `num_peaks [B] int64`, and `instruments [B] int64`. Official compact caches store intensities as float16 then cast to float32 at collation. Use the [official chemical vocabulary](https://raw.githubusercontent.com/coleygroup/MIST/main/src/mist/utils/chem_utils.py), not guessed indices. Supported adduct vocabulary is positive-only: `[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`, `[M+H3N+H]+`, `[M]+`, `[M-H4O2+H]+`.

CANOPUS preprocessing merges collision energies at four-decimal m/z by maximum intensity; filters peaks above precursor+1; normalizes by maximum intensity; takes square root; retains at most 60 transformed peaks above 0.001 before subformula assignment and then ten strongest assigned fragments. MSG retains separate collision entries. Existing legacy assigned-subformula JSONs can feed a compatibility diagnostic; their preprocessing history must remain explicit.

For deployable CASMI inference, precursor formulas must come from candidate-pool mass windows or another validated non-oracle method. An evaluation given ground-truth precursor formula is an oracle diagnostic. Formula-conditioned predictions are paired with candidates carrying the same formula. Unsupported polarity/ions and missing assignment files count as missing predictions rather than disappearing from denominators.

## Local measurements: exact adapter and bounded comparisons

The [standalone adapter](../scripts/experiment_mist2026.py) uses strict EMA loading, the official model and vocabulary, and released-cache intensity precision (float16 then float32). Three real inputs matched the upstream `PeakFormula` featurizer exactly. Modern and legacy packages run in separate processes. The original float32-intensity diagnostic was preserved; its 60 ranks were identical to the precision-matched rerun.

The legacy 60-query cohort is drug-enriched and provides ground-truth precursor formulas. All three methods below were scored on the same candidate windows using the official tautomer key14 and all 60queries as denominator. These are compatibility diagnostics, not NP transfer or leaderboard measurements.

| Model | MRR@25 | R@1 | R@5 | R@10 | R@25 | R@100 | R@500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Domain-fine-tuned legacy MIST | 0.571459 | 0.383333 | 0.783333 | 0.866667 | 0.950000 | 1.000000 | 1.000000 |
| Modern MSG measured-only v2 | 0.167404 | 0.083333 | 0.266667 | 0.383333 | 0.533333 | 0.850000 | 1.000000 |
| Modern CANOPUS augmented | 0.465991 | 0.350000 | 0.616667 | 0.700000 | 0.800000 | 0.950000 | 1.000000 |

MSG had one 2→1 rescue and 19 rank-1 damages relative to legacy. CANOPUS-aug had five 2→1 rescues, two 4→1 rescues, and nine rank-1 damages. All 60 predictions were present, candidate coverage was 1.0, and there were no rejected inputs. CPU prediction times at four threads were 0.781 seconds for MSG and 0.828 seconds for CANOPUS. [MSG experiment record](../artifacts/validation/mist2026_20261212_msg_oracle_diagnostic.json) and [CANOPUS experiment record](../artifacts/validation/mist2026_20261212_canopusaug_oracle_diagnostic.json) preserve negatives, rank distributions, hashes and paired counts. **Blind checkpoint replacement is rejected.** CANOPUS's stronger result than MSG does justify completing its separately frozen NP comparison.

### Fresh NP candidate-plan inference

The official CANOPUS-aug EMA checkpoint (step 166,022; SHA-256 `9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195`) completed all **6,282/6,282 candidate-derived formula pairs** on the root's frozen plan. It emitted scores for all **1,619 active molecule×tier records** and **98,624 candidate identities**, with no rejected pairs. It used measured spectra and candidate-pool formulas; the scoring wrapper reads no truth labels. All formula names and label formulas must agree, every plan record and official key is preserved, scores must be finite, and missing predictions fail the run. The wrapper trusts the root's authoritative canonical identities rather than repeating expensive tautomer enumeration. A bounded check matched root's dense Morgan-cosine computation exactly and verified alias records, multiple formulas, and failure on a missing formula pair.

The CPU run used two threads. The model batch loop took **158.3 seconds**; [the persisted inference report](../artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212/inference.json) records **164.172 seconds** including completion/concatenation overhead. [The score audit](../artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212/score_audit.json) records full formula and candidate counts; [the scores](../artifacts/mist2026_eval/np_canopusaug_candidateplan_20261212/scores.json) have SHA-256 `49b5a118fe3ff74101611471b5d339431b9546e50d64ec26182d0e96700a3a41` and frozen plan SHA-256 `1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08`.

These are successful inference and export measurements. The root owns the paired fixed-fusion DC/D1 evaluation, including all queries in denominators, the 580-structure identity-stable sensitivity cohort, the 212 structures absent from all measured CANOPUS source labels, and their intersection. No promotion is supported before those paired results. Even the 212-structure slice remains unverified against synthetic training molecule overlap. Full-cohort scores must disclose the 331 known measured-training overlaps.

### Standalone NP channel comparison

The [reproducible standalone audit](../scripts/audit_mist_np_channels.py) compares modern and legacy scores against exactly the same frozen candidate plan and [primary query identities](../artifacts/mist_np_gate_20261212/primary_queries.json). It verifies both score files cover identical records and canonical candidate keys, checks the 6,282 candidate-derived formula labels, joins the identity flags to one primary representative per official identity, and records all input, checkpoint and script hashes. Every tier includes all 612 official queries; unsupported inputs, empty windows and absent truths receive zero reciprocal rank. Descending cosine uses the worst rank among exact ties. No model, threshold, fusion weight or candidate window was tuned.

[The immutable standalone experiment](../artifacts/validation/mist2026_20261212_np_standalone_channels.json) reports full Recall@1/5/10/25/100/500, scoreable-plan candidate coverage, rank distributions, rescues, damages, and every molecule's rank. Its MRR@25 results are:

| Cohort | n per tier | Tier | Legacy fine-tuned | Modern CANOPUS augmented | Modern − legacy |
|---|---:|---|---:|---:|---:|
| Full primary cohort | 612 | DC | 0.142582 | 0.288015 | +0.145433 |
| Full primary cohort | 612 | D1 | 0.310004 | 0.599308 | +0.289303 |
| Full primary cohort | 612 | D2 | 0.311221 | 0.599308 | +0.288087 |
| Identity stable | 580 | DC | 0.145623 | 0.280682 | +0.135060 |
| Identity stable | 580 | D1 | 0.322302 | 0.607023 | +0.284722 |
| Identity stable | 580 | D2 | 0.323585 | 0.607023 | +0.283438 |
| Absent from all measured CANOPUS source | 212 | DC | 0.095656 | 0.150982 | +0.055326 |
| Absent from all measured CANOPUS source | 212 | D1 | 0.273778 | 0.411587 | +0.137810 |
| Absent from all measured CANOPUS source | 212 | D2 | 0.273942 | 0.411587 | +0.137646 |
| Identity-stable / measured-source-absent intersection | 199 | DC | 0.094427 | 0.139895 | +0.045468 |
| Identity-stable / measured-source-absent intersection | 199 | D1 | 0.284185 | 0.415347 | +0.131162 |
| Identity-stable / measured-source-absent intersection | 199 | D2 | 0.284360 | 0.415347 | +0.130987 |

On full DC, modern Recall@1/5/10/25/100/500 is 0.254902/0.330065/0.362745/0.390523/0.428105/0.431373; scoreable-plan coverage is 0.431373 for both models. There are 16/9/9/6 rescues from ranks 2/3/4/5 to rank 1 and 4 former rank-1 damages. On full D1, modern Recall@1/5/10/25/100/500 is 0.526144/0.683007/0.751634/0.808824/0.879085/0.883987; scoreable-plan coverage is 0.883987 for both. Its rescues are 33/21/15/12 with 19 rank-1 damages. All 68 unsupported protonated inputs remain in each full-tier denominator; DC additionally has 13 supported empty-window inputs.

On the 212 measured-source-absent structures, DC rescues are 2/0/4/0 with 3 damages; D1 rescues are 5/1/8/0 with 10 damages. Modern DC Recall@1/25 rises from 0.051887/0.273585 to 0.103774/0.311321, and D1 from 0.174528/0.693396 to 0.301887/0.754717. On the intersection of 199 identities, the DC MRR gain is +0.045468 with 2/0/2/0 rescues and 3 damages; D1 gains +0.131162 with 5/1/6/0 rescues and 10 damages.

This resolves one domain-shift mechanism question: the modern CANOPUS channel ranks this NP candidate plan substantially better than the drug-fine-tuned legacy channel, despite the reverse ordering on the old 60-query drug-enriched oracle diagnostic. The gain persists on the conservative measured-source-absent slice but is smaller. Different validation populations and candidate-derived rather than oracle formula conditioning preclude attributing the reversal to a single cause. Known pretraining overlap inflates the full-cohort interpretation, and synthetic overlap remains unmeasured on every slice. **These are standalone channel metrics, not the fixed-fusion DC/D1 gate, deployed-stack complementarity, or a Kaggle score.** The modern D1 value 0.599308 and stable-slice value 0.607023 do not establish attainment of the user's competition target.

## Frozen paired fusion decision: both fingerprint channels rejected

The root completed the [modern paired gate](../artifacts/validation/mist2026_np_gate_decision_20261212.json) and [legacy paired gate](../artifacts/validation/mist_np_gate_decision_20261212.json). Both use the same frozen local 31-feature / 12-ranker / 2-FPNet baseline, equal RRF with k=60, same-formula permutation of the first 25 slots, library maximum below 0.825, at least eight measured protonated peaks, and all-positive input gating. The baseline is a local mechanism screen, not the full deployed 0.524 frontier. No fusion weights were tuned on NP.

| Channel | Tier | n | Baseline MRR@25 | Fused MRR@25 | Delta | Rescues 2/3/4/5→1 | Rank-1 damage |
|---|---|---:|---:|---:|---:|---|---:|
| Modern CANOPUS augmented | DC | 612 | 0.372394 | 0.363704 | −0.008691 | 2 / 2 / 1 / 0 | 12 |
| Modern CANOPUS augmented | D1 | 612 | 0.858770 | 0.850138 | −0.008632 | 4 / 2 / 2 / 0 | 14 |
| Modern CANOPUS augmented | D2 | 612 | 0.773712 | 0.754475 | −0.019237 | 8 / 4 / 1 / 1 | 29 |
| Legacy drug-fine-tuned | DC | 612 | 0.372394 | 0.331985 | −0.040409 | 3 / 0 / 1 / 0 | 35 |
| Legacy drug-fine-tuned | D1 | 612 | 0.858770 | 0.816154 | −0.042617 | 4 / 3 / 0 / 0 | 38 |

Modern MRR deltas remain negative on every prespecified sensitivity:

| Cohort | n per tier | DC delta | D1 delta | D2 delta |
|---|---:|---:|---:|---:|
| Identity stable | 580 | −0.006641 | −0.011034 | −0.020011 |
| Absent from all measured CANOPUS source | 212 | −0.017927 | −0.016239 | −0.044684 |
| Identity-stable / measured-source-absent intersection | 199 | −0.015748 | −0.021069 | −0.047603 |

The modern full-DC paired-bootstrap 95% interval is [−0.017483, −0.000394]; D1 is [−0.019355, +0.001666]. Full recall metrics, coverage, rank distributions and all per-molecule ranks remain in the immutable gate records. **Both experiments are REJECT: DC does not improve and D1 regresses. These results support no channel activation or competition submission.** Standalone superiority establishes an ordering mechanism difference but does not establish complementarity with the ranker. The baseline's labeled mass-agreement spectrum selection, manufactured DC coverage, D1 query-library evidence, unresolved synthetic overlap and lack of deployed-stack parity limit any competition interpretation.

## Official legacy CANOPUS contrastive retrieval: completed and rejected

This tests a distinct retrieval mechanism: cosine between the spectrum's learned 256-dimensional `h0` embedding and a learned projection of the candidate Morgan4096 fingerprint. It does not reuse cosine against a predicted 4096-bit fingerprint. The official modern ScaledMIST release has no released contrastive head; this is the separate legacy [CANOPUS contrastive asset](https://zenodo.org/records/8316682/files/mist_contrastive_canopus_pretrain.ckpt) linked by the pinned [official download script](https://github.com/samgoldman97/mist/blob/126649324655f00f8a8707f75a0c0492b11cbb4f/quickstart/00_download_models.sh) and [contrastive retrieval implementation](https://github.com/samgoldman97/mist/blob/126649324655f00f8a8707f75a0c0492b11cbb4f/src/mist/retrieval_contrast.py).

The 64,950,696-byte file matches the release's MD5 `83ea82bf0b1e1ac7dbfbab5905ddcd1e`; its measured SHA-256 is `5d05a34c58982d973869a0d7fdff1234a7c9b93c4a4fefdf03a12eec88533119`. Actual checkpoint metadata, rather than the training recipe alone, establishes `ContrastiveModel`, `contrastive_latent=h0`, cosine distance, epoch 35 / step 38,340, 16,221,220 parameters, and a candidate `Linear(4096,256)` head. The wrapper retains an unused `fp_names=[morgan2048]` default, while its nested base model, actual learned candidate weight and official HDF retrieval route require Morgan4096. This discrepancy was caught before inference and resolved from the actual shape/source contract. The initial assertion and a separate CRLF-versus-LF source-hash assertion are preserved as failure records; no model source or weights changed.

The isolated [experiment adapter](../scripts/experiment_mist_contrastive.py) strictly loads every checkpoint parameter, verifies exact pinned contrastive/retrieval source text after newline normalization, and uses the official legacy test featurizer. The [CPU parity proof](../artifacts/mist_contrastive_eval_20261212/cpu_smoke_passed/smoke.json) checks independent formula-feature assembly, official Morgan fingerprints, exact head routes, official cosine, and tiny CPU/CUDA FP32 agreement. Maximum CPU/CUDA differences were 1.94×10⁻⁶ for spectrum embeddings and 1.79×10⁻⁷ for candidate embeddings. Full inference used FP32, batch 8, disabled TF32, all 6,282 frozen formula pairs / 1,619 active molecule-tier records / 98,624 candidate scores / 31,435 unique representative SMILES, with zero rejected inputs. Its [inference audit](../artifacts/mist_contrastive_eval_20261212/full_gpu/inference.json), [scores](../artifacts/mist_contrastive_eval_20261212/full_gpu/scores.json) and [persisted embeddings](../artifacts/mist_contrastive_eval_20261212/full_gpu/embeddings.npz) bind the same candidate-derived plan and subformula inputs. Inference took 31.45 seconds on the RTX 3050 Laptop GPU. Truth fields are joined only in the evaluation stage.

The [standalone report](../artifacts/mist_contrastive_eval_20261212/full_gpu/standalone.json) preserves all 612 identities per tier, including unsupported, empty and absent truths at zero credit, and uses the worst possible rank for exact score ties. MRR@25 comparison:

| Cohort | Tier | Legacy fine-tuned FP | Modern CANOPUS FP | Official contrastive | Contrastive minus modern |
|---|---|---:|---:|---:|---:|
| Full 612 | DC | 0.142582 | 0.288015 | 0.293351 | +0.005336 |
| Full 612 | D1 | 0.310004 | 0.599308 | 0.607181 | +0.007873 |
| Full 612 | D2 | 0.311221 | 0.599308 | 0.611601 | +0.012293 |
| Identity stable 580 | DC | 0.145623 | 0.280682 | 0.293718 | +0.013036 |
| Identity stable 580 | D1 | 0.322302 | 0.607023 | 0.621815 | +0.014791 |
| Identity stable 580 | D2 | 0.323585 | 0.607023 | 0.625342 | +0.018319 |
| Absent from all measured CANOPUS source 212 | DC | 0.095656 | 0.150982 | 0.169722 | +0.018739 |
| Absent from all measured CANOPUS source 212 | D1 | 0.273778 | 0.411587 | 0.436172 | +0.024585 |
| Absent from all measured CANOPUS source 212 | D2 | 0.273942 | 0.411587 | 0.435752 | +0.024165 |
| Identity-stable / measured-source-absent intersection 199 | DC | 0.094427 | 0.139895 | 0.163490 | +0.023595 |
| Identity-stable / measured-source-absent intersection 199 | D1 | 0.284185 | 0.415347 | 0.448244 | +0.032898 |
| Identity-stable / measured-source-absent intersection 199 | D2 | 0.284360 | 0.415347 | 0.447797 | +0.032450 |

The [paired gate](../artifacts/mist_contrastive_eval_20261212/full_gpu/paired_gate.json) applies the identical frozen equal-RRF60, first-25 same-formula slot permutation and library/positive-input/peak-count gates used for the two fingerprint models. There was no NP hyperparameter tuning and no shared-runtime edit. Full-cohort results:

| Tier | n | Baseline MRR@25 | Contrastive fused MRR@25 | Delta | Rescues 2/3/4/5→1 | Rank-1 damage |
|---|---:|---:|---:|---:|---|---:|
| DC | 612 | 0.372394 | 0.372541 | +0.000147 | 8 / 2 / 1 / 0 | 10 |
| D1 | 612 | 0.858770 | 0.865505 | +0.006735 | 11 / 3 / 0 / 0 | 8 |
| D2 | 612 | 0.773712 | 0.777990 | +0.004278 | 14 / 3 / 0 / 1 | 14 |

| Prespecified sensitivity | n per tier | DC delta | D1 delta | D2 delta |
|---|---:|---:|---:|---:|
| Excluding known tautomer-alias query | 611 | +0.000147 | +0.006746 | +0.004285 |
| Identity stable | 580 | +0.004035 | +0.007435 | +0.007860 |
| Absent from all measured CANOPUS source | 212 | −0.014310 | −0.007395 | −0.023777 |
| Identity-stable / measured-source-absent intersection | 199 | −0.009383 | −0.003570 | −0.017673 |

Full-DC paired-bootstrap 95% delta interval is [−0.008280, +0.009342], and D1 is [−0.003106, +0.015845]. On the 212 slice, DC has 3 / 0 / 0 / 0 rescues and 7 rank-1 damages; D1 has 3 / 1 / 0 / 0 rescues and 6 damages. The 199 intersection has the same rescue counts with 5 damages on both DC and D1. **Decision: REJECT.** The prespecified gate requires DC improvement and D1 non-regression across the full and sensitivity screens. Both measured-source-absent screens fail. The small full-cohort positive estimate is compatible with noise and does not justify overriding the gate.

An [independent verification](../artifacts/mist_contrastive_eval_20261212/full_gpu/independent_verification.json), reproduced by the [saved-output verifier](../artifacts/mist_contrastive_eval_20261212/verify_saved_experiment.py), recomputed all 98,624 scores from persisted embeddings with float64 cosine, 5,508 standalone ranks, 1,836 paired ranks and 66 metric groups. It used independently sorted worst-tie ranks and exact rational RRF60/MRR. Maximum saved-FP32 versus float64 cosine error was 1.50×10⁻⁷; maximum metric discrepancy was 1.31×10⁻¹⁶. Every check passed.

The contrastive channel's standalone gain over the modern FP model persists and increases on the measured-source-absent slices. Thus its failure is a failure of the frozen fusion's complementarity, not evidence that the standalone embedding has no discrimination. The cohort contains substantial known measured pretraining overlap, source versions may differ between checkpoints, and “absent from measured CANOPUS source” does not prove synthetic-training disjointness. Actual contrastive metadata records a CANOPUS base initialized from the FP run and ICEBERG biomolecule augmentation in both stages (base original fraction 0.6, contrastive fraction 0.2); complete ICEBERG generator training and initialization history remain unresolved. Zenodo still specifies “Other (Open), No further description”; MIT source licensing does not supply a clarified weights license. No channel activation, remote push, submission, competition score, or attainment of 0.60 is established. No further model route is opened by this negative experiment.

## Modern CANOPUS augmentation: exact GLACIER lineage

The [modern provenance report](CASMI_MIST_MODERN_PROVENANCE_20261212.md) and [immutable source audit](../artifacts/validation/mist2026_20261212_canopus_glacier_provenance.json) now identify the release's CANOPUS-specific generator: [glacier_canopus.ckpt](https://zenodo.org/records/24964821/files/glacier_canopus.ckpt), 54,265,821 bytes, verified SHA-256 `0d6d9e13a40f29e12e13f7502ff6e8d9e02fb5039c82cb1663faa183532d623f`. The pinned MIST README maps random-2M augmentation to this generator. Its identity is distinct from the separately released MSG generator.

Primary source [SOUR §5.1](https://arxiv.org/html/2612.12176v1#S5.SS1) states, **“In all settings, GLACIER is only trained on the provided labeled training datapoints;”** and [Appendix A.3](https://arxiv.org/html/2612.12176v1#A1.SS3) says, **“We train one simulator on each benchmark’s labeled training split and keep it fixed during encoder adaptation and decoder training.”** The paper further describes NPLIB1 retrieval fine-tuning at learning rate 2.7×10⁻⁴ with entropy ranking loss, matching the actual released CANOPUS hyperparameters. The SOUR implementation at `c616e5cbebadb310c1d6b0e8653b32318f4ef864` copies the exact MIST artifact catalog, generator URL and hash, downloads the MIST release, and uses this CANOPUS generator for `canopus_all`. The binding is documented with pinned source URLs, checksums and exact quotations.

This supports CANOPUS/NPLIB1 labeled-training provenance, rather than an MSG-only origin, and no NIST use was found. The exported weights preserve epoch 19, step 2,860, architecture and original-checkpoint SHA-256 `3ebeb57ce49c4814119d4b9f954c2bb39a8bdde6489da3aebb928ecd3617c363`, but omit dataset identity, training rows and initialization history. Thus the measured-source claim is supported by explicit primary author documentation, not an independent reconstruction of all training steps. No synthetic archive was downloaded and no archive-level generator hash was verified. MIT distribution licensing, competition eligibility, and the unresolved measured/synthetic validation overlap remain separate questions.

## FRIGID: prior results explicitly superseded

The current [primary README](https://raw.githubusercontent.com/coleygroup/FRIGID/main/README.md) says its earlier MIST MSG augmentation selected PubChem molecules to match or resemble test molecular formulas. Exact test structures were excluded, but test information was still used. The project replaced these encoders and repeated evaluations using official MIST 2M-aug CANOPUS / 4M-aug MSG.

Current known-formula results:

| Model | NPLIB1 Top-1 | MSG Top-1 |
|---|---|---|
| FRIGID-base | 13.31% | 8.21% |
| FRIGID, ten refinement rounds | 14.16% | 9.05% |

The old FRIGID Top-1 values 25.03% / 18.29% are superseded. They must not be used to forecast CASMI gains. The current primary README links release assets; MIST is distributed separately through its official repository. The framework also needs token-length models, SAFE dependencies and substantial GPU generation. It is a research option, not a turnkey near-deadline gain.

## MS-GPT: corrected encoders and attention mask

The [primary README](https://raw.githubusercontent.com/VIKI623/MS-GPT/main/README.md) explicitly replaces earlier FRIGID MIST weights with official weights and reports an attention-mask correction. Current known-formula, 100-decoder-sample results are NPLIB1 Top-1/Top-10 17.09%/27.59% and MSG 10.22%/13.21%. The 150.1M-parameter molecule model is pretrained on 100 million records; default inference constructs 20 threshold queries and samples five SAFE sequences each.

A released asset bundle is linked through [SJTU Cloud](https://pan.sjtu.edu.cn/web/share/b1789d4d6ef298565f7f4e8c07603eb9). This research did not download the bundle or independently establish every asset's license and provenance. Apache 2.0 code licensing alone does not prove all checkpoint inputs are competition-eligible. RTX 6000 Ada is recommended upstream. The corrected external results are not CASMI MRR@25 measurements.

## GEMS: useful mechanism, no verified executable release

The [primary arXiv record](https://arxiv.org/abs/2610.23617) shows only v1, submitted October 16, 2026. The paper models learned formula- and valence-preserving two-switch edits over isomer graphs, guided by a MIST fingerprint predicted once per spectrum. It claims three-round Hit@1/10 29.64%/50.81% on NPLIB1 and 30.22%/41.33% on MSG with truth excluded from PubChem initialization.

No primary code or checkpoint release was verified. A search aggregator's code-available marker is insufficient. The paper's known-formula and encoder choices also need review in light of revised MIST provenance. Do not describe GEMS as integrated, reproducible here, or a source of an expected leaderboard jump.

## MIST-CF: distinct public and NIST variants

The [primary MIST-CF README](https://raw.githubusercontent.com/samgoldman97/mist-cf/main/README.md) explicitly releases a model trained on public NPLIB1/CANOPUS and separately mentions NIST20-trained models available to licensed users. It supports positive adducts, instrument covariates and internal subformula assignment. The demo uses deterministic SIRIUS decomposition for formula enumeration, but user-supplied formula candidates are supported conceptually.

Public [Zenodo 8151490](https://zenodo.org/records/8151490) assets include [mist_cf_best.ckpt](https://zenodo.org/records/8151490/files/mist_cf_best.ckpt?download=1), approximately 1.8 MB, MD5 `bff0db38c4ae1e68bd93bf3e3ec46094`, and [fast_filter_best.ckpt](https://zenodo.org/records/8151490/files/fast_filter_best.ckpt?download=1), approximately 689 kB, MD5 `505eced478107e5c182b38e964a4add3`. The release lists CC BY 4.0. The public model may help rank pool-derived precursor formulas, but this research did not implement or measure that route.

## Legacy MIST and forward models: model-specific provenance matters

The [legacy MIST README](https://raw.githubusercontent.com/samgoldman97/mist/master/README.md) states that CSI2022 includes GNPS, NIST, MONA and other sources, while CANOPUS/NPLIB1 is public GNPS-derived data. A repository name or MIT code license is insufficient to establish checkpoint eligibility. Check the exact released file and its training sources. Legacy [quickstart checkpoint download script](https://raw.githubusercontent.com/samgoldman97/mist/master/quickstart/00_download_models.sh) links the public CANOPUS checkpoint at [Zenodo 8316682](https://zenodo.org/records/8316682).

The attached legacy runtime now has a [practical provenance and license record](CASMI_MIST_LEGACY_PROVENANCE_20261212.md). The exact source commit is MIT, copyright 2022 Samuel Goldman, but the packaged 45-file source archive contains no license notice. All 45 files match local source; three compatibility patches differ from upstream. The local base checkpoint MD5 matches the public 2023 release, whose model/data license says only “Other (Open), No further description.” Its actual checkpoint hyperparameters include ICEBERG synthetic biomolecule augmentation, so measured-only provenance must not be assumed. Exact reproduction of the fine-tuning row selection established that all 28,345 gradient-training spectra are enveda-180. No remote dataset was changed by that audit, and the current blanket CC0 metadata is not proof of rights for every included component.

The [ms-pred primary README](https://raw.githubusercontent.com/coleygroup/ms-pred/main/README.md) separately offers open MSG ICEBERG/GLACIER weights and NIST-trained models requiring a commercial license. Its web atlas is not evidence that every underlying predictor is NIST-free. Distinguish models, training selections (`msg_all`, known-CE and simulation-challenge), and metrics. Neither open-source code nor a publicly queryable prediction service alone removes NIST derivative restrictions.

## How this research changes the experiment standard

1. Use model manifests and exact release hashes; keep all local measurements separate from published claims.
2. Audit structure overlap using the official canonical tautomer key14, with unique molecule denominators and natural-product source composition reported.
3. Treat the old 60-query val and 1,232-query weak cohorts as mechanism diagnostics. The audit found the weak cohort is 1,231/1,232 `enveda-180`, so its apparent transfer is not NP promotion evidence.
4. Evaluate candidate-pool formula inference on the same frozen query/candidate universe for modern and legacy models; include absent truth, unsupported ions, and unscored queries in denominators.
5. Report MRR@25, Recall@1/5/10/25/100/500, coverage, rank distribution, 2→1/3→1/4→1/5→1 rescues, and rank-1 damage. Standalone model ranking is not the full-stack DC/D1 promotion comparison.
6. A higher paper Hit@1, larger parameter count, or success on drug-like spectra does not justify a CASMI forecast. Generic claims such as “this channel should add 0.05” are unsupported until paired cohort and Kaggle measurements exist.

The controlled fingerprint and contrastive experiments are complete and all three frozen promotion decisions are REJECT. The newer standalone channels improve NP candidate ordering, but none establishes deployable complementarity, attainment of the 0.60 target, or grounds for a submission.
