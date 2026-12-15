# Offline benchmark records

These 19 JSON reports preserve aggregate metrics and training histories. Per-molecule predictions and holdout labels are excluded. Dataset splits and scoring protocols vary across the archive. Compare results only within the same protocol.

| Historical run | Local MRR@25 |
| --- | ---: |
| [Baseline](benchmark/baseline_eval.json) | 0.2667 |
| [LEAP](benchmark/leap_eval.json) | 0.3436 |
| [LEAP with GBDT](benchmark/leap_gbdt_eval.json) | 0.3112 |
| [Phase 3](benchmark/phase3_eval.json) | 0.2177 |
| [Integrated pipeline](benchmark/integrated_pipeline_eval.json) | 0.3354 |

See the [split manifest](benchmark/benchmark_manifest.json) and [stress tests](benchmark/) for context. The [training records](artifacts/) include stages 02–05, the [natural-product holdout](artifacts/np_holdout/) and the [MIST baseline](artifacts/mist_np_gate_20261212/). Selected [early checkpoints](../../../bundles/early_experiments/) retain their original paths relative to the local artifacts directory.
