# Experimental scripts

This directory preserves 39 research scripts from the December campaign. Run scripts individually from the repository root after reviewing their inputs and outputs. Many read local feature caches, external models or competition data. Some write directly into `artifacts/`. Use only trusted inputs, particularly for scripts that deserialize pickle files.

| Research question | Starting points |
| --- | --- |
| How did the ranker change across v165–v167? | [Tuning](exp_v165_v166_tune.py), [v166 ablation](exp_v166_ablate.py), [v167 evaluation](exp_v167_eval.py) |
| Can multiple spectra resolve a tie? | [E1 adjudication](eval_e1_adjudication.py), [v164 comparison](eval_e1_on_v164.py), [D2 and E1 check](exp_d2_e1_check.py) |
| Does FIORA help reranking? | [GPU benchmark](bench_fiora_gpu.py), [natural-product gate](eval_fiora_np_gate.py), [stacking](eval_fiora_stacked.py) |
| Which candidates improved? | [Rank-one checks](verify_rank1_unlocker.py), [v164 verification](verify_v164_bundle.py), [gap analysis](run_gap_audit.py) |

The scripts use the checkout root in place of the original researcher's Windows paths. Earlier worktree references now use the matching scripts on main. The [recovery guide](../../docs/RESUME_AND_RECOVERY_GUIDE.md) covers the main environment. See [archived models](../../bundles/README.md) and [campaign reports](../../docs/reports/) for context.

## Notebook excerpts

Three additional scratch files were verbatim notebook cells. Run `python scripts/experiments/extract_cells.py` to recover the two v162 excerpts under `artifacts/scratch/`. To recover the third, supply `--swx path/to/notebook.ipynb` with the original [swx7ppj E1 notebook](https://www.kaggle.com/code/swx7ppj/casmi26-e1-multispectrum-adjudication-541). The extractor checks each cell's SHA-256 before writing it. It will reject a changed upstream cell.
