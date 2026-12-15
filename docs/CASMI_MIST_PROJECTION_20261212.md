# Frozen MIST structure projection experiment — 2026-12-12

Decision: **REJECT**. The fixed frozen-MIST structure-projection experiment completed, but equal fixed RRF fusion reduced full-cohort DC MRR@25 from 0.3723943186 to 0.3670433800 and D1 from 0.8587703326 to 0.8491863148. The same direction holds after excluding measured CANOPUS source overlap and identity-sensitive queries. The head and all evidence are retained; it is not deployed. These are local mechanism-screen results, and no Kaggle score or progress toward 0.60 is established.

## Fixed mechanism

The spectrum vector is `model.encoder(batch)`, the 1,024-dimensional pooled CLS representation before the fingerprint decoder. The released EMA state loads strictly. The encoder remains in evaluation mode with every parameter frozen, and features are extracted once under inference mode in FP32, batch 8, with TF32 disabled.

The trainable head is `Linear(4096,1024,bias=True)` followed by checked L2 normalization: 4,195,328 parameters. Spectrum vectors are also normalized. Its only inputs are achiral radius-2 Morgan fingerprints with 4,096 bits. The loss compares the positive against up to 16 unique same-formula negative official identities using InfoNCE at temperature 0.07. Padding is masked; zero-negative examples do not train or select a checkpoint. AdamW uses learning rate 0.001 and weight decay 0.01, FP32, batch 64, at most 20 epochs and patience 5. There is one seed, 20261212.

Checkpoint selection uses fixed validation decoys and equal structure weight: compute worst-tie reciprocal rank for each spectrum, average within its official identity, then average identities. No NP ranking metric selects the head, hyperparameters, fusion weights or stopping point.

## Data and identity contract

Only the released original CANOPUS compact training split supplies measured positive spectra. Its archive contains 6,810 training rows, 401 validation rows and 819 test rows; the latter two splits are unused. All 6,810 training rows map to unique source label entries after removing their final `_collision ...` suffix. An independent read-only check found exact agreement for every raw structure ID, packed fingerprint, precursor formula, precursor adduct and final CLS token. The archive has 6,800 distinct formula inputs and 6,797 distinct intensity inputs among its 6,810 training rows; these are varied measured features, not repeated probe rows.

Official identity is RDKit 2026.03.3 default `TautomerEnumerator().Canonicalize()` followed by the first 14 InChIKey characters. Excluding all 613 primary-query raw identities, 612 official identities and declared aliases gives a forbidden union of 645 keys. It removes 527 measured rows and 331 official training structures, leaving 6,283 spectra from 5,754 identities.

The fixed partition hashes `20261212|official_key14` with SHA-256, interprets its first 64 bits as a fraction in [0,1), and assigns fractions below 0.1 to validation. It produces 5,648 training spectra / 5,182 structures and 635 validation spectra / 572 structures before negative availability. This same partition governs every selected negative, so training positives and negatives share no official identity with validation positives or negatives. Original released source splits had 74 canonical train/validation overlaps and five train/test overlaps; the new partition does not inherit those row-based split assumptions.

Negative candidates come from the frozen 776,699-row candidate union. The miner ranks raw literal candidate fingerprints by Morgan Tanimoto within the positive label/CLS formula, canonicalizes proposed candidates, excludes NP identities and positive-equivalent aliases, and continues until 16 unique eligible identities or formula exhaustion. It canonicalizes only proposed negatives, not the entire catalog. Feasibility was frozen before training at at least 1,000 eligible training structures and 100 eligible validation structures.

Head training and validation use a frozen per-identity representation map: the lexicographically first measured positive SMILES wins, then the first accepted catalog candidate. The miner's nearest order concerns raw catalog aliases; the actual head representative can differ. The pretraining audit records literal and fingerprint variants, changes in Tanimoto similarity, and identical-fingerprint decoy ties. NP export uses the exact literal SMILES from the frozen root plan and the same fingerprint algorithm; it does not impose a training-side representative on an evaluation candidate.

## Provenance limits

The new head's gradients and checkpoint selection exclude every NP identity. The frozen base encoder remains exposed to known CANOPUS measured overlap: 331 of 612 NP structures appear in verified compact training and 400 in any measured CANOPUS source. Synthetic two-million-molecule pretraining overlap is unmeasured. The encoder also saw original training rows assigned to the new head validation partition. Thus the new split tests head generalization; it is not an end-to-end unseen-structure evaluation.

The compact archive contains 6,810 collision-specific training names, while published release text describes 9,181 source training rows and current upstream preparation merges collision energies. The exact checkpoint membership manifest remains incomplete. Source-label and feature alignment are verified locally, but no absence claim about base pretraining follows from that alignment.

## Execution and preserved failures

The initial preparation stopped before any training because one official candidate identity had frozen representatives with different elemental formulas. InChI connectivity identity can join protonation variants. The correction skips a candidate when its actual frozen input representative has the wrong formula, continues the ranked scan, and accounts for analogous positive alias rows. There were zero such positive-row exclusions. The failed attempt log and a receipt are preserved; its exact full executed source hash was not captured before peer-review edits, and the receipt states that limit.

The first reviewed source hash was `d419c82a6c1d21e2d859aaa2aeb8793a24b52edd5db27659a7ac8fa8b1905f4b`. A computation-only optimization changed ordered process-pool chunks from 8 to 1 and training decoy proposal blocks from 48 to 24, while retaining 48 for validation. Candidate order and the first 16 accepted identities remain unchanged. The frozen execution source hash is `193c6b33c0e340dcedcf9111a37f6e5cfa6359a36957dd5433893e273b76d00a`. The original contract remains immutable; a supplemental receipt records the optimization and 32,506 valid cached identities preserved after stopping the old preparation job. Head batch size remains 64.

## Reproduction

Run each stage once from the project directory. Preparation can resume its append-only canonical identity cache after an interrupted attempt; completed manifests and models are not overwritten.

```powershell
& .\venv\Scripts\python.exe -B .\scripts\experiment_mist2026_projection.py prepare --workers 6
& .\venv_gpu\Scripts\python.exe -B .\scripts\experiment_mist2026_projection.py encode
& .\venv_gpu\Scripts\python.exe -B .\scripts\experiment_mist2026_projection.py train
& .\venv_gpu\Scripts\python.exe -B .\scripts\experiment_mist2026_projection.py export
```

The experiment directory contains immutable preparation, encoding, training and inference manifests; a representation map; canonical cache; executed source copies; selected head; epoch log; NP h0; NP literal candidate embeddings; and scores. Prepared row IDs, representation map, checkpoint and encoded feature hashes are bound to the selected head.

The unchanged official adapter produces all 6,282 NP formula predictions from the exact frozen plan. The head export must preserve 1,619 active tier records and 98,624 candidate scores. The root evaluator retains all 612 NP structures per tier, including unsupported and absent candidates. Peer research owns independent float64 cosine and exact fixed-RRF verification.

## Completed preparation and encoder checks

Preparation passed the unchanged feasibility minima and all identity assertions. It canonicalized 89,986 distinct proposed/source SMILES and completed in 518.953 seconds on the final optimized attempt. Across positive and selected negative identities, training contains 49,651 official identities and validation 2,927; their intersection is zero, and neither universe contains any key from the 645-key NP exclusion union.

| Fixed head partition | All spectra | All structures | Eligible spectra | Eligible structures | Zero-negative structures |
|---|---:|---:|---:|---:|---:|
| Training | 5,648 | 5,182 | 5,082 | 4,655 | 527 |
| Validation | 635 | 572 | 442 | 397 | 175 |

Negative-count histograms, indexed by counts 0 through 16, are training `[527,285,189,171,157,129,111,95,81,95,62,71,77,52,50,54,2976]` and validation `[175,70,51,28,25,22,22,23,21,18,9,10,13,9,12,8,56]`. Internal head validation uses a small, variable-size decoy list and is not comparable to competition MRR over the full candidate pool.

An independent pretraining GPU smoke compared all six input tensors against upstream `collate_compact` for eight NP-excluded compact rows, with exact agreement. Its h0 shape was `[8,1024]`, all encoder parameters were frozen, evaluation mode was active, and `decoder(encoder(batch))[-1]` matched normal `model(batch)[0]` bitwise. All embeddings were finite and nonzero.

The full extraction cached all 6,283 surviving spectra as `[6283,1024]` h0, with row IDs preserved, in 12.875 seconds including compression. Peak allocated CUDA memory was 339,092,480 bytes. Environment: Python 3.12.14, PyTorch 2.14.1+cu130, CUDA 13.0, RDKit 2026.03.3, NumPy 2.5.4, NVIDIA GeForce RTX 3050 Laptop GPU. The compact tensor parity smoke and frozen checkpoint hashes are recorded with the execution source.

Prepared manifest SHA-256: `11fe9847478fe9090f6987e31255ea2c2c5accfbdbda1765af33253fb6f9f303`. Encoded feature SHA-256: `f73fb47747877b5e89f3b7b2c2e59497f53f92d29a2ccdef3b580bed639a5df8`.

## Selected head

The fixed run completed eight epochs, stopping after five epochs without improvement. Epoch 3 was selected solely by validation structure-average MRR@25. Optimization and validation took 17.047 seconds after the fixed representation audit and fingerprint matrix construction, with peak allocated CUDA memory of 210,328,064 bytes.

On 442 eligible spectra / 397 internal validation structures, the selected head reached structure-average MRR@25 0.9825776658 and structure-average R@1 0.9689336692. The unchanged MIST fingerprint decoder scored 0.9924433249 MRR on the same small fixed decoy lists, so this internal comparison is a negative difference of 0.0098656591. It is not a competition score or evidence of NP improvement: the frozen base encoder had trained on this source data, and the validation candidate sets are small.

The pretraining representation audit records 11 positive rows with a different frozen literal/fingerprint representation, 87 negative literal variants, 83 negative fingerprint variants, and 240 positive-negative identical-fingerprint pairs. The actual-minus-mined Tanimoto range is [-0.3385591639,0]. These pairs and variants were retained; identical fingerprints necessarily tie under the linear head and incur the worst-tie penalty.

Selected head SHA-256: `b02f83bd77c3e0953f1662c010e354ebdd6ee72cc5d3b539643fd8160d876d45`. The selected checkpoint, preparation, encoded row order, representations, base checkpoint, source and pretraining-audit hashes are bound together. No NP ranking result was read before saving this head.

## Completed unchanged-plan NP export

The fixed export completed with all 6,282 formula predictions, 1,619 active tier records and 98,624 candidate scores. It preserves each candidate key exactly and uses the original plan's literal SMILES. All 31,435 unique literal candidate structures have finite unit-normalized embeddings; all 6,282 spectrum embeddings are finite and nonzero. The official adapter's feature parity checks passed. Prediction took 11.453 seconds including output handling; the inference loop itself logged 8.5 seconds.

The frozen plan SHA-256 remains `1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08`. Projection scores SHA-256 is `cbbdd4cbd4a3abbd66cb7dc8c238f8ad21a59431de36bd173b3cddfaff830220`. The unchanged official adapter source remains `2b2aee8ec02bc82fca83e1caebc3ff42f81785184460e936566f8e6038ac3d42`. There were 237 score entries whose literal plan representation differs from a training-map representation; inference still uses the exact plan literal in every case.

The execution integrity check reloaded the head strictly, checked all 4,195,328 parameters for finiteness, verified all four stage source snapshots match the frozen source, bound every saved head input hash, compared encoded row order with the preparation manifest, and matched the complete candidate-key and literal-SMILES export to the frozen plan. It also verified every score is finite and within cosine range and every exported candidate vector has unit norm. All checks passed. No second seed, architecture, objective or post-NP weight change was tried.

The adapter's inherited `pretrained_training_overlap` field says overlap is not yet independently measured; that generic statement predates the source audit. For this experiment, the independently established measured-overlap counts are 331 verified compact-training NP identities and 400 in any measured CANOPUS source, with unknown synthetic exposure. The explicit `pretraining_limitation` field and the provenance discussion above qualify the inherited field.

## Final paired gate — REJECT

The root decision is recorded in [the immutable paired gate report](../artifacts/validation/mist2026_projection_np_gate_decision_20261212.json). Its baseline is the local legacy 31-feature / 12-ranker / two-FPNet stack, not the deployed 0.524 frontier. The only change is the predeclared same-formula, first-25-slot equal reciprocal-rank fusion at k=60, gated by library maximum below 0.825 and a measured protonated spectrum with at least eight peaks. No retrieval candidate, formula source, weight or NP-dependent representation was adjusted.

| Cohort | Official structures per tier | DC baseline MRR | DC projection MRR | DC delta | D1 baseline MRR | D1 projection MRR | D1 delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full unconditional | 612 | 0.372394319 | 0.367043380 | -0.005350939 | 0.858770333 | 0.849186315 | -0.009584018 |
| Exclude one tautomer-alias query | 611 | 0.371367141 | 0.366007444 | -0.005359696 | 0.858539188 | 0.848939484 | -0.009599704 |
| Identity-stable sensitivity | 580 | 0.347271082 | 0.346021471 | -0.001249611 | 0.856007087 | 0.848090519 | -0.007916568 |
| Absent from every measured CANOPUS source | 212 | 0.294201647 | 0.274189300 | -0.020012347 | 0.813512404 | 0.790573716 | -0.022938688 |
| Measured-source absent and identity-stable | 199 | 0.258144468 | 0.245618751 | -0.012525716 | 0.805098642 | 0.783592770 | -0.021505872 |

| Full-cohort tier | R@1 before → after | R@5 before → after | R@25 before → after | Truth coverage | 2→1 / 3→1 / 4→1 / 5→1 rescues | Rank-1 damages |
|---|---:|---:|---:|---:|---:|---:|
| DC | 0.310458 → 0.303922 | 0.450980 → 0.449346 | 0.490196 → 0.490196 | 0.500000 | 5 / 2 / 1 / 0 | 12 |
| D1 | 0.800654 → 0.789216 | 0.934641 → 0.933007 | 0.982026 → 0.982026 | 0.996732 | 4 / 2 / 0 / 1 | 15 |

Both promotion conditions fail: DC does not improve and D1 regresses. The 212-structure measured-source-absent cohort has only two listed rank-1 rescues in each tier against eight DC and nine D1 rank-1 damages. It is not a proven wholly unseen-pretraining cohort because synthetic exposure remains unknown. The all-612 unconditional denominators include absent candidates and unsupported spectra; present-only or eligible-only results do not replace the gate.

Full-cohort paired bootstrap 95% intervals are [-0.0145966084, 0.0040138291] for DC and [-0.0208923346, 0.0012284177] for D1, as recorded by the root evaluator. The selection and promotion rule was fixed in advance; the negative point estimates and D1 nonregression failure reject this branch regardless of uncertainty in the DC estimate.

The legacy baseline has labeled mass-agreement spectrum selection and does not establish deployment parity. DC's absent-truth fraction is constructed and D1 retains query-library evidence. This gate supports rejecting this fixed mechanism, not a forecast of the deployed leaderboard delta. Kernel version, submission reference and Kaggle score are null: this head was not pushed or submitted. No retraining, extra seed, fusion retune or NP-driven adjustment follows this result.

Independent peer checks canonicalize the actual representation universe from source and verify float64 cosine and exact-RRF behavior in separate receipts. Their completion supplements the execution and gate records; all source, model, score and negative-result artifacts remain available.
