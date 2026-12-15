#!/usr/bin/env bash
# Fine-tune MIST (morgan4096) on the competition's own timsTOF spectra.
#
# Domain adaptation: the public checkpoint was trained on CANOPUS drug-like data;
# zero-shot it reached only 11.9% Hit@1 among same-formula isomers on timsTOF
# natural products (artifacts/validation/mist_zeroshot_feasibility_20261209.json).
#
# Architecture flags MUST match the pretrained checkpoint or load_from_ckpt
# (strict=False) silently leaves the encoder at random init.
set -euo pipefail

PY="C:/Users/ak612/AppData/Local/Microsoft/WindowsApps/python.exe"
MIST="temp_probe/mist"
cd "$MIST"

PYTHONPATH=repo/src "$PY" repo/src/mist/train_mist.py \
  --labels-file  train_set/train_labels_pos.tsv \
  --spec-folder  train_set/ms \
  --subform-folder train_set/subforms \
  --split-file   train_set/split_pos.tsv \
  --save-dir     train_set/ft_run \
  --fp-names     morgan4096 \
  --hidden-size  256 \
  --magma-modulo 512 \
  --lr-decay-frac 0.9 \
  --num-heads    8 \
  --peak-attn-layers 2 \
  --refine-layers 4 \
  --pairwise-featurization \
  --no-diffs \
  --form-embedder pos-cos \
  --iterative-preds growing \
  --iterative-loss-weight 0.4 \
  --loss-fn      cosine \
  --batch-size   "${BATCH:-32}" \
  --max-epochs   "${EPOCHS:-12}" \
  --learning-rate "${LR:-3e-4}" \
  --gpus 1 \
  --num-workers 0 \
  --ckpt-file pretrained_models/mist_fp_canopus_pretrain.ckpt
