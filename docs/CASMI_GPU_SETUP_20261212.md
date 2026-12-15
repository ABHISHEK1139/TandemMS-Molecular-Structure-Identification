# CASMI local CUDA runtime — 2026-12-12

The local NVIDIA GeForce RTX 3050 Laptop GPU successfully ran the released 72,296,996-parameter MIST model. This is a verified inference runtime; model promotion and Kaggle quality still depend on the paired NP screen.

## Environment and isolation

- GPU: RTX 3050 Laptop, 4,096 MiB, compute capability 8.6; driver 621.47.
- GPU interpreter: `venv_gpu/Scripts/python.exe`, Python 3.12.14, torch **2.14.1+cu130**, bundled CUDA runtime **13.0**.
- The installed driver supports a newer CUDA interface; the wheel's runtime version remains 13.0. No separate CUDA toolkit or WSL installation was needed.
- [The GPU environment](../venv_gpu/pyvenv.cfg) keeps its torch installation in its own site-packages. [Its dependency path](../venv_gpu/Lib/site-packages/casmi_cpu_dependencies.pth) reuses existing CPU-environment scientific dependencies without installing or replacing them.
- CPU environment: torch **2.15.0+cpu**. Pip explicitly declined to uninstall the package outside the GPU environment. The CPU torch entry-point SHA256 was unchanged before and after: `2399a5577a0292fb99cbf13e859fc17e5c51614d5536d9c67352fbc12be748ed`. [Before snapshot](../artifacts/cuda_wheels/cpu_environment_before.json).
- No root requirements, shared adapter, or CPU-environment packages were modified by the GPU setup.

The visible package versions are recorded in [the GPU environment lock](../artifacts/cuda_wheels/environment_gpu_20261212.txt). This environment reuses CPU dependencies rather than copying them, so its scientific dependencies track that environment. The CUDA torch package itself is isolated and verified to import from its own environment.

## Verified download and installation

The first monolithic pip download timed out after roughly 0.8 GB. [The reproducible setup script](../scripts/check_gpu_mist.py) downloaded the official wheel using four parallel workers and 60 persistent 32 MiB ranges, then assembled and checked the complete wheel. The finished download and checksum took **211.563 seconds**.

- [Official PyTorch CUDA 13.0 index](https://download.pytorch.org/whl/cu130/torch/).
- Filename: `torch-2.14.1+cu130-cp312-cp312-win_amd64.whl`.
- Size: **1,990,608,063 bytes**.
- SHA256 from the official index and independently computed over the downloaded bytes: `0a09031e93632d14ef49553acd6211ece3ae9cdc0969a369b8c24e3cc4d15be9`.
- [Download manifest](../artifacts/cuda_wheels/wheel_manifest.json), [saved index](../artifacts/cuda_wheels/official_index.html), and [verified wheel](../artifacts/cuda_wheels/torch-2.14.1+cu130-cp312-cp312-win_amd64.whl).

Installation used only the verified local wheel, `--no-index`, and `--no-deps`, targeting the GPU interpreter. The download and installation jobs both exited 0.

```powershell
# Run from the project root. Download resumes completed ranges automatically.
& '.\venv\Scripts\python.exe' scripts/check_gpu_mist.py download --workers 4 --chunk-mib 32
# Snapshot is write-once and already exists for this run.
& '.\venv\Scripts\python.exe' scripts/check_gpu_mist.py snapshot
& '.\venv\Scripts\python.exe' scripts/check_gpu_mist.py install
```

## Real model verification

[The immutable runtime report](../artifacts/validation/gpu_runtime_20261212.json) records a **PASS**, completed at **17:25:07 Asia/Calcutta**. [The full prediction output](../artifacts/cuda_wheels/mist_verification/gpu_20261212T115442Z/predictions.npz), [candidate scores](../artifacts/cuda_wheels/mist_verification/gpu_20261212T115442Z/scores.json), and [inference record](../artifacts/cuda_wheels/mist_verification/gpu_20261212T115442Z/inference.json) are preserved.

The unchanged [modern adapter](../scripts/experiment_mist2026.py) loaded `ScaledMIST(**config['model'])` and the full `ema_model` state with `strict=True`. It selected the first **16 molecule×tier records**, covering **38 formula/spectrum pairs** and **408 candidate scores**, from [the frozen full candidate plan](../artifacts/mist_np_gate_20261212/inference/candidate_plan.json). It used candidate-derived formulas and the existing measured-spectrum subformula files, with no truth access. Upstream feature parity checks also passed.

| Measurement | Result |
|---|---:|
| Forward prediction, including final concatenation/save in adapter timing | 0.796 s |
| Model load, feature creation and prediction wall time, after torch/CUDA startup | 2.25 s |
| Batch size | 8 |
| Precision | FP32, TF32 disabled |
| Peak tensor memory allocated | 313,992,192 bytes, 299.45 MiB |
| Peak tensor memory reserved | 335,544,320 bytes, 320 MiB |
| Total device usage sampled during run, including desktop/driver/context | 2,001 MiB |
| Largest absolute fingerprint prediction difference from CPU reference | 0.00000309944 |
| Mean absolute fingerprint prediction difference | 0.00000000654244 |
| Largest absolute candidate cosine score difference | 0.000000316193 |
| Full candidate order parity | 16/16 |
| Top-1 and top-25 order parity | 16/16 each |

The GPU predictions were matched **by exact formula-pair name** to the completed CPU predictions, rather than compared by assumed file order. Candidate identity sets were identical, and orders used descending score with a deterministic key tie-break. Numeric comparison passed `rtol=1e-4`, `atol=2e-5`.

Hashes pinned in the report:

- CANOPUS-aug checkpoint: `9fc6e6764938caff0033996ebc87b76b4e8e31d5a0368df42fa732c9f91f3195`.
- Adapter: `2b2aee8ec02bc82fca83e1caebc3ff42f81785184460e936566f8e6038ac3d42`.
- Frozen candidate plan: `1de5d8ede7118483926dbaadd231383ec0c25e9148dcbfece56cbd727e027c08`.
- CPU reference predictions: `a928afdf82da2cd65293253a91c55b57a925ec49b10d1bab3d2c90f0b03913e6`.
- CPU reference scores: `49b5a118fe3ff74101611471b5d339431b9546e50d64ec26182d0e96700a3a41`.

```powershell
# This writes the write-once report; the recorded report already exists.
& '.\venv_gpu\Scripts\python.exe' scripts/check_gpu_mist.py verify --limit 16 --batch-size 8
```

For further independent inference, use a new output directory with the existing adapter:

```powershell
& '.\venv_gpu\Scripts\python.exe' scripts/experiment_mist2026.py `
  --repo artifacts/external_models/mist2026/MIST-main `
  --checkpoint assets/mist2026/mist_canopus_aug.ckpt `
  --labels artifacts/mist_np_gate_20261212/inference/multi_labels.tsv `
  --subforms artifacts/mist_np_gate_20261212/inference/subforms `
  --candidate-plan artifacts/mist_np_gate_20261212/inference/candidate_plan.json `
  --formula-source candidate_pool --limit 16 --device cuda `
  --batch-size 8 --threads 2 --output artifacts/cuda_wheels/new_independent_gpu_run
```

The full root plan plus `--limit 16` is intentional: the adapter filters the full labels to the selected formula names. A manually truncated plan without `--limit` fails its full-label parity guard.

## Interpretation and limits

This confirms that the real MIST model fits comfortably in the local GPU for the measured batch size and reproduces the sampled CPU rankings. The 16 records include repeated tiers of the same queries; they are a runtime sample, not 16 independent quality cases. The CPU reference used torch 2.15.0+cpu while the GPU used 2.14.1+cu130, so the recorded tolerance covers both backend and version differences.

This run did not measure an equal-sized CPU/GPU speedup, train a new model, score a Kaggle submission, or establish model quality. CPU chemical canonicalization, subformula preparation and the existing GBDT baseline remain separate costs. The checkpoint's measured/synthetic-training overlap limitations remain those documented in [the external research report](CASMI_EXTERNAL_RESEARCH_20261212.md).
