# Continuing the CASMI 2026 research

Start with [the recovery guide](RESUME_AND_RECOVERY_GUIDE.md) to check the archive and rebuild notebooks. The [submission ledger](validation/all_kaggle_submissions_scored_20261215.json) records 185 submissions. All rankings here compare this project's runs. Scores use mean reciprocal rank at 25, so a correct first candidate earns 1, a correct second candidate earns 0.5, and a miss earns 0.

## Which model should I start with?

| Run | Private | Public | Use |
| --- | ---: | ---: | --- |
| [v162](models/02_v163_iter17_swap_d2_cal.md) | 0.370 | 0.532 | Reproduce the pinned control before changing a feature. |
| [v163](models/02_v163_iter17_swap_d2_cal.md) | 0.371 | 0.532 | Compare calibration and candidate swaps with the control. |
| [v164](models/01_v164_iter17_swap_d2_ens52.md) | 0.391 | 0.521 | Start here for the strongest private result. Test changes to the 52-feature ranker. |

The v164 private gain over v162 was 0.021 while public performance fell by 0.011. That comparison measures the combined change. It does not isolate a single feature's effect. Consult the [training evidence](validation/swarm_meta_ranker_bundle_20261214.json) and [transfer audit](validation/swarm_meta_ranker_transfer_20261214.json) before reusing the ranker.

## What to keep in the next experiment

1. Freeze the candidate pool, scorer version and identity split. Record the input hashes and quantify identity overlap with training. Check the [timsTOF audit](validation/timstof_training_feasibility_20261212.json) before treating a holdout as unseen.
2. Evaluate retrieval coverage and reranking separately. Record how often the correct molecule enters the top 25, how often it moves to first, and how often a correct first choice is lost.
3. Compare against v162 and v164 on the same queries. The [v31 residual experiment](validation/negative_result_v31_posterior_residuals.json) is a useful warning about gains on a local proxy. Preserve its regression tests.
4. Save aggregate metrics, random seeds, feature settings, dataset versions and a reproducible command. Keep private inputs and per-query truth outside Git. Record timeouts separately from measured scores.

## Research map

- [Historical decisions](archive/EXPERIMENT_LEDGER_AND_DECISION_HISTORY.md) and [campaign reports](reports/) explain the experiments in chronological order.
- [Benchmark summaries](reports/benchmarks/) cover early training, retrieval, natural products and stress tests.
- [Model chapters](models/) and [technique chapters](techniques/) explain the system components.
- [Script directory](../scripts/README.md) groups existing entry points by task.
- [Kernel catalog](../kernels/README.md) locates archived notebooks and submission metadata.
- [Data and reproduction guide](DATASETS_AND_REPRODUCTION_GUIDE.md) lists external inputs and training routes. Some mounts require separate access. Historical commands that publish to Kaggle are optional and should be reviewed before use.
