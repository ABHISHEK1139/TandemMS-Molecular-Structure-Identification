# CASMI campaign — December 12, 2026

This is a measured experiment record, not a forecast of the final competition score. The current objective is to improve the verified 0.524 frontier and test progress toward 0.60 MRR@25.

## Verified competition position

Authenticated Kaggle evidence checked December 12 records our best as **0.524**, versus **0.591** for the leader, a gap of **0.067**. The v158 submission reference `59604345` reproduced 0.524; v159 `59604348` scored 0.523. See [live Kaggle evidence](../artifacts/validation/live_kaggle_20261212_1630.json).

The prior public-method ceiling and the inference that weak library matches imply de novo structures are unsupported. A library channel's lack of signal does not establish the absence of a true candidate or other ranking evidence. DC's 52.8% deletion rate is a construction parameter, so its coverage ceiling does not explain hidden-test coverage.

## Why earlier model evidence did not transfer

The purported natural-product weak cohort was 1,231/1,232 `enveda-180`, and all 28,345 actual fine-tuning training rows were reconstructed as `enveda-180` drug-like spectra. Those spectra are substantially richer than genuine NP examples: median roughly 450 versus 14 peaks for the richest selected protonated spectra. The legacy fine-tuned MIST diagnostic therefore measured a different domain from the target NP population.

**Source correction:** Enveda-180 consists of measured LC-MS/MS spectra of manufactured drug-like compounds. The [authors' pipeline](https://github.com/enveda/enveda-180) extracts spectra from Bruker raw acquisition folders; [Zenodo v2](https://zenodo.org/records/21211983) describes positive/negative acquisition at multiple collision energies. Earlier wording that called these simulated or synthetic spectra was incorrect. The domain-mismatch diagnosis concerns structures and spectra, not whether the acquisition was real. An independent full-table source count found 1,153,785 Enveda-180 timsTOF rows and 1,184 `enveda-np-examples` timsTOF rows; all 400 historical timsTOF holdout records matched Enveda-180. Exact source-release versions and raw-library counts differ, so the public record is not a byte-level match to the competition-normalized table.

Scorer identity is also material. The genuine NP population contains 613 raw keys but **612 official tautomer-canonical identities**. Thirty of those official queries have known alternate raw-key library references retained under historical raw-key masking. The prespecified 580-query sensitivity excludes all raw-versus-official identity changes; this does not certify the absence of every canonical alias in the full reference library.

The complete pool contains duplicate raw identities. An export assertion originally compared the first occurrence in the ranked list with the benchmark's first occurrence in pool order; these can be different candidate rows. The exact recovery record is kept separately. Candidate order must never be adjusted using truth ranks.

## Fixed model comparison

Both legacy fine-tuned MIST and official December 8 CANOPUS-aug MIST were inferred from the same **6,282 candidate-formula pairs**, **1,619 nonempty molecule×tier inputs**, and **98,624 candidate scores**. Neither scoring process read truth formulas. Empty windows and unsupported inputs remain zeros in unconditional 612-query denominators. See [standalone experiment](../artifacts/validation/mist2026_20261212_np_standalone_channels.json) and [research report](CASMI_EXTERNAL_RESEARCH_20261212.md).

| Population | n per tier | Legacy MIST DC MRR@25 | Modern CANOPUS-aug DC MRR@25 | Modern MSG noaug DC MRR@25 |
|---|---:|---:|---:|---:|
| All official NP identities | 612 | 0.142582 | 0.288015 | 0.244943 |
| Raw/official identity stable | 580 | 0.145623 | 0.280682 | 0.247794 |
| Absent from released measured CANOPUS sources | 212 | 0.095656 | 0.150982 | 0.160030 |
| CANOPUS absence and identity stability | 199 | 0.094427 | 0.139895 | 0.161182 |

The MSG column comes from the independently verified [MSG standalone export](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/standalone.json). The 212/199 rows are CANOPUS-absence cohorts; they do not establish absence from MSG training.

These are standalone channel rankings. The legacy 31-feature/12-ranker/two-FPNet local baseline is a separate comparator and does not reproduce the deployed 0.524 stack. Promotion requires the fixed same-formula, top-25-slot RRF mechanism to improve DC and avoid D1 regression, including all prespecified sensitivity populations. Candidate sets and inter-formula slots must remain unchanged.

**Overlap limits:** 331/612 identities occur in released measured CANOPUS training labels and 400/612 occur anywhere in its measured sources. Absence from measured sources does not prove disjointness from synthetic training. The checkpoint's full training manifest is unavailable. See [overlap audit](../artifacts/validation/mist2026_20261212_canopus_np_training_overlap.json).

## GPU is verified

The isolated `venv_gpu` uses PyTorch 2.14.1+cu130 on the local NVIDIA RTX 3050 Laptop GPU. The official 1,990,608,063-byte wheel was downloaded with resume support and SHA-256 verified. The CPU environment was not changed.

A real strict-EMA 72,296,996-parameter MIST run processed 38 formula pairs for 16 plan rows in **0.796 seconds**, with **313,992,192 bytes** peak allocated GPU memory. Against the complete CPU reference, the largest fingerprint probability delta was 3.10e-6 and candidate-score delta 3.16e-7. All 16 complete candidate orders matched. These are bounded runtime-parity results, not full-dataset accuracy or a CPU/GPU speedup estimate. See [GPU evidence](../artifacts/validation/gpu_runtime_20261212.json) and [reproduction instructions](CASMI_GPU_SETUP_20261212.md).

## Kaggle execution and packaging

The v160 audit kernel, version 1, was accepted at [Kaggle](https://www.kaggle.com/code/abhishek6545/casmi26-v160-mist-frontier). The original frontier stages completed, but the appended audit failed before MIST inference because Kaggle had expanded the uploaded `mist_src.zip`; the expected archive file was absent. This is a failed packaging experiment, not a model score. No competition submission was made from that failed run.

The corrected modern runtime preserves source archive bytes with an opaque `.blob` suffix, verifies all asset hashes, includes MIT copyright and attribution, and loads the official EMA weights strictly. A local end-to-end packaged run matched the frozen CPU scores within **4.98e-7**. See [packaged-runtime parity](../artifacts/validation/mist2026_packaged_runtime_parity_20261212.json).

The frontier builder retains the original 45 v158 cell sources and appends one model overlay. Apply mode checks the exact model ID, checkpoint hash, runtime hash, method ID, baseline and score hashes, and DC/D1 sensitivity evidence. A standalone model improvement cannot satisfy this gate.

## Reproduction

Use the project CPU interpreter for historical experiments and the isolated GPU interpreter for CUDA. The managed DSH runtime is not modified. The exact CPU environment is saved in [the environment lock](../artifacts/validation/environment_cpu_20261212.txt); the GPU wheel, driver, dependency reuse, and reproduction command are in the GPU evidence and instructions above.

The main executable sources are [NP baseline export](../scripts/experiment_mist_np_gate.py), [paired evaluation](../scripts/evaluate_mist_np_pair.py), [standalone comparison](../scripts/audit_mist_np_channels.py), [modern adapter](../scripts/experiment_mist2026.py), [runtime packager](../scripts/package_mist2026_runtime.py), and [frontier builder](../scripts/build_mist_frontier_kernel.py).

## Paired promotion decision: reject both overlays

The frozen baseline recovery passed 1,826 exact-row assertions. Its 1,836 official query×tier rows include all empty windows. Four precision-ambiguous adjacent tail-decoy pairs affect neither the official top 25 nor truth positions. See [recovery receipt](../artifacts/mist_np_gate_20261212/baseline_recovery_receipt.json) and [integrity audit](../artifacts/mist_np_gate_20261212/reconstruction_integrity_audit.json).

| Fixed mechanism | DC baseline → fused MRR@25 | D1 baseline → fused MRR@25 | Decision |
|---|---:|---:|---|
| Legacy fine-tuned MIST RRF | 0.372394 → 0.331985 | 0.858770 → 0.816154 | REJECT |
| Modern CANOPUS-aug MIST RRF | 0.372394 → 0.363704 | 0.858770 → 0.850138 | REJECT |

The modern overlay rescued DC ranks 2/3/4/5 to rank 1 in **2/2/1/0** cases but damaged **12** existing rank-1 answers; D1 rescues were **4/2/2/0** with **14** rank-1 damages. The DC paired-bootstrap 95% interval for the MRR change was **[-0.01748, -0.00039]**. The prespecified identity and measured-source sensitivities also failed the promotion rule. Neither checkpoint is approved for applying this fusion to a competition submission. Full Recall@1/5/10/25/100/500, coverage, rank distributions, bootstrap intervals and per-query evidence are preserved in [modern paired results](../artifacts/validation/mist2026_np_gate_decision_20261212.json) and [legacy paired results](../artifacts/validation/mist_np_gate_decision_20261212.json).

The full regression run completed with **826 passed, 5 skipped**, in 434.92 seconds. After adding frozen-identity parity and rejected-receipt deployment tests and exposing the modern model through the main builder, **38 focused tests passed**. These results verify implementation boundaries; they do not turn a rejected accuracy experiment into a win.

## Campaign state

The modern offline runtime dataset uploaded successfully and Kaggle reported it ready, with all seven intended files and both opaque archives intact. The corrected [v161 kernel](https://www.kaggle.com/code/abhishek6545/casmi26-v161-mist2026-frontier) was accepted as **version 1**, kernel ID `151559100`, in audit mode at **2026-12-12 12:08:07 UTC**. Its notebook SHA-256 is `3b808959e205db24ac936bfd37ebd10d588c599b4b0e17ed9c58a33e21719e46`. The first authenticated status was QUEUED. See [push receipt](../artifacts/validation/v161_push_audit_20261212.json) and [consolidated results](../artifacts/validation/casmi_campaign_20261212_mist_fp_result.json). No new competition submission has been made from these rejected overlays. The verified competition best remains **0.524**.

A local overlay check against downloaded actual v160 commit outputs preserved the submission and selected **zero** molecules: 388/400 were outside the commit's 12-query processing sample, and all 12 processed molecules met the library shield. Thus a successful v161 commit would not itself prove MIST inference. The separate [actual-runtime parity probe](https://www.kaggle.com/code/abhishek6545/casmi26-mist2026-actual-runtime-parity-probe), kernel ID `151565113`, **version 2**, completed offline on CPU. It ran five actual formula predictions plus 20 candidate scores; the independently recalculated maximum score difference from the frozen local reference was **5.49899e-7**. Checkpoint, source and attribution asset hashes matched. Kaggle used Python 3.13.18, PyTorch 2.11.0+cpu and RDKit 2026.03.3. Version 1 failed before model loading because four Python-specific RDKit wheels were mounted; version 2 selects the running ABI. Download attribution is bounded by matching immutable push and runtime hashes because the current-output API does not verify version IDs. See [verified runtime result](../artifacts/validation/mist2026_kaggle_actual_runtime_verified_20261212.json), [selection limitation](../artifacts/validation/v161_visible_commit_selection_20261212.json), [probe builder](../scripts/build_mist_runtime_probe_kernel.py), [independent validator](../scripts/audit_mist_runtime_probe.py), [accepted version 2](../artifacts/validation/mist2026_runtime_probe_push_v2_20261212.json), and [preserved version-1 failure](../artifacts/validation/mist2026_runtime_probe_v1_failure_20261212.json).

The official legacy contrastive checkpoint was then loaded strictly through the authors' exact spectrum embedding and learned Morgan4096 candidate-projection route. Its published MD5 and SHA-256 were verified, and independent feature, head and cosine parity checks passed. Local RTX 3050 inference scored all **6,282 formula pairs / 1,619 active records / 98,624 candidates in 31.45 seconds**, with no rejected inputs. Its standalone full DC/D1 MRR@25 was **0.293351 / 0.607181**, versus modern fingerprint cosine **0.288015 / 0.599308**.

The fixed fusion improved full-cohort DC by only **+0.000147** (95% paired-bootstrap interval **[-0.008280, +0.009342]**) and D1 by **+0.006735**. Identity-stable DC/D1 changed **+0.004035 / +0.007435**, but measured-source-absent 212 changed **-0.014310 / -0.007395**, and its identity-stable intersection of 199 changed **-0.009383 / -0.003570**. Full DC rescued **8/2/1/0** ranks 2/3/4/5 to 1 and damaged **10** existing rank-1 answers. The checkpoint is **REJECTED** under the prespecified sensitivity gate. Its legacy Other Open weight license, incomplete ICEBERG augmentation provenance, and unknown synthetic overlap remain separate limits. See [paired contrastive evidence](../artifacts/mist_contrastive_eval_20261212/full_gpu/paired_gate.json), [standalone comparison](../artifacts/mist_contrastive_eval_20261212/full_gpu/standalone.json), [inference receipt](../artifacts/mist_contrastive_eval_20261212/full_gpu/inference.json), and [exact implementation](../scripts/experiment_mist_contrastive.py).

A separate truth-formula oracle, confined to the same gated first 25 candidates and preserving within-formula orders, found DC headroom of **+0.002031 / +0.002164** on the 212/199 conservative slices. This is an upper bound for that specific group-promotion mechanism, not a tested formula model or a global ceiling. No MIST-CF weights were downloaded or trained. See [oracle evidence](../artifacts/validation/formula_group_oracle_20261212.json) and [reproduction script](../scripts/audit_formula_group_oracle.py).

All five tested MIST overlays remain disabled for competition application. The new [five-model immutable result summary](../artifacts/validation/casmi_campaign_20261212_msg_result.json) adds MSG numerical proof, standalone diagnostics and its separate measured-source census. The preceding [four-model summary](../artifacts/validation/casmi_campaign_20261212_projection_result.json) remains unchanged with all earlier summaries.

The fourth experiment trained a Morgan4096→1024 candidate projection against the frozen modern EMA spectrum encoder's 1024-dimensional CLS output. It used measured original CANOPUS training spectra and excluded every NP raw/official identity and known alias from positive and selected negative candidates. After the fixed identity partition and decoy checks, training used **5,082 spectra / 4,655 structures** and validation used **442 spectra / 397 structures**, with zero train/validation candidate-identity intersection. Another 527 training and 175 validation structures had no eligible negative and contributed neither gradients nor checkpoint selection. All 6,283 spectra encoded in **12.875 seconds** on the RTX 3050. Only the 4,195,328-parameter head trained; it selected epoch 3 and stopped at epoch 8, in **17.047 seconds**. Its internal validation MRR@25 was 0.982578 versus fingerprint-decoder cosine 0.992443 in the same restricted candidate sets. Those easy internal values are not NP or competition estimates. All new-head choices were frozen before NP scoring; inherited encoder measured/synthetic overlap remains. See [implementation](../scripts/experiment_mist2026_projection.py), [design and execution report](CASMI_MIST_PROJECTION_20261212.md), and [training receipt](../artifacts/mist2026_projection_20261212/training.json).

The selected head exported every frozen **6,282 formula prediction / 1,619 active record / 98,624 candidate score** using exact candidate-plan literal SMILES. Fixed RRF changed full612 DC **0.372394→0.367043** (delta **-0.005351**, paired 95% interval **[-0.014597,+0.004014]**) and D1 **0.858770→0.849186** (delta **-0.009584**, interval **[-0.020892,+0.001228]**). Identity-stable580 DC/D1 changes were **-0.001250/-0.007917**; measured-source-absent212 **-0.020012/-0.022939**; and absent∩identity-stable199 **-0.012526/-0.021506**. Full DC rescues at ranks 2/3/4/5 were **5/2/1/0**, with **12** rank-1 damages; D1 rescues **4/2/0/1**, with **15** damages. The prespecified decision is **REJECT**. No projection model or fusion setting was reselected using NP results. See [paired evidence](../artifacts/validation/mist2026_projection_np_gate_decision_20261212.json) and [standalone diagnostics](../artifacts/mist2026_projection_20261212/standalone.json). The [independent verification](../artifacts/mist2026_projection_20261212/independent_verification.json) passed: 52,656 freshly canonicalized literal structures, 6,283 source spectra, 31,435 candidate projections, all 98,624 cosines, 7,344 standalone ranks, 1,836 paired ranks and 78 metric groups. Maximum float64 projection-vector error was 3.27e-8, cosine-score error 1.04e-7 and metric error 2.22e-16. These checks confirm the negative result; they do not change its promotion status.

## Fifth fixed checkpoint: released MSG noaug v2 — REJECT

The released step-12,000 EMA MSG checkpoint used the frozen candidate-derived formula plan and unchanged adapter. Strict loading and inference passed on the RTX 3050: **6,282 formula pairs / 1,619 active records / 98,624 candidate scores**, with prediction time **10.75 seconds**. No truth formulas, new head or NP-based parameter selection were introduced. Standalone full612 DC/D1 MRR@25 was **0.244943 / 0.535016**. See the [execution receipt](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/execution_receipt.json), [standalone result](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/standalone.json) and [source review](MIST2026_MSG_SOURCE_REVIEW_20261212.md).

Fixed RRF changed full612 DC **0.372394→0.354855** (delta **-0.017539**, paired-bootstrap 95% interval **[-0.030126,-0.004258]**) and D1 **0.858770→0.848670** (delta **-0.010100**, interval **[-0.024220,+0.003140]**). Identity-stable580 DC/D1 changes were **-0.010506/-0.006902**. On the CANOPUS-absence212 and CANOPUS-absence∩identity-stable199 populations, DC changed **-0.007341** and **-0.000031**. Those population names do not establish MSG source absence. Full DC rank-2/3/4/5 rescues were **6/3/2/0**, with **24** rank-1 damages; D1 rescues were **6/2/3/0**, with **22** damages. The [paired gate](../artifacts/validation/mist2026_msg_np_gate_decision_20261212.json) is **REJECT**.

The [independent verification](../artifacts/mist2026_eval/np_msg_noaug_candidateplan_20261212/independent_verification.json) passed: 31,435 literal candidate fingerprints, all 98,624 float64 cosines, 7,344 standalone ranks, 1,836 paired ranks and 78 metric groups. Cosine error was exactly zero; maximum metric error was **1.7867651802561113e-16**. The score SHA-256 is `43a32ae5e2004866d86653a4427174533fdd1e1bb7178bb7633df23480d81294`; checkpoint SHA-256 is `97859f2de0b7d73098a1196888b49e9ea2c2da86a1381eadab8cc01ea15c6447`.

The complete [MSG measured-source census](../artifacts/validation/mist2026_msg_v2_known_measured_overlap_20261212.json) reconciled **231,104** logical compact rows, canonicalized **32,205** source/NP literals and found **28,909** official source identities. Of the 612 NP identities, **515** occur in released MSG training, **32** in validation and **29** in test, for **576** across all measured labels. Only **36** are absent from the entire measured MSG source; **33** are also raw/official identity stable. The released noaug recipe excludes synthetic training sources while retaining ordinary spectrum regularization. Available source membership does not prove the exact rows that received gradients before step 12,000.

The small post-census MSG-absence36 diagnostic gives DC/D1 changes **+0.027778/+0.028108**; its identity-stable33 intersection gives **+0.030303/+0.030664**. These retain unsupported/no-score zeros and the same frozen scores. They do not alter the fixed full-cohort rejection, choose new parameters or support a Kaggle gain forecast. CANOPUS212/199 and MSG36/33 remain separate source-specific populations.

The [five-model summary](../artifacts/validation/casmi_campaign_20261212_msg_result.json) preserves all five decisions as **REJECT**, with exact input hashes and independent evidence. All older immutable summaries remain intact. The sixth planned sparse full-encoder fine-tune is under implementation review and **has not trained**; its MSG initialization inherits the 515 known released-training NP overlaps. It has no accuracy result or competition submission. Our verified competition best remains **0.524** against the checked **0.591** leader.

The integration made one authenticated frontier status query at **2026-12-12 13:42:17 UTC**. The SDK serialized its response as an empty object, so no status was retained; the [new receipt](../artifacts/validation/v161_status_20261212T134217Z.json) records that query and does not verify an output version. The last receipt with an explicit status recorded **QUEUED at 13:03:38 UTC**. This is historical status, not evidence that v161 is still queued or has completed. Current-output attribution remains limited to the immutable push and matching embedded hashes.

## Fixed five-model outcome

| Mechanism | Full612 DC delta MRR@25 | Full612 D1 delta MRR@25 | Promotion decision |
|---|---:|---:|---|
| Legacy fine-tuned fingerprint cosine | -0.040409 | -0.042617 | REJECT |
| Modern CANOPUS-aug fingerprint cosine | -0.008691 | -0.008632 | REJECT |
| Legacy contrastive retrieval | +0.000147 | +0.006735 | REJECT; CANOPUS-absence sensitivities regress |
| Modern CANOPUS-aug frozen-encoder projection | -0.005351 | -0.009584 | REJECT |
| Modern MSG noaug v2 fingerprint cosine | -0.017539 | -0.010100 | REJECT |
