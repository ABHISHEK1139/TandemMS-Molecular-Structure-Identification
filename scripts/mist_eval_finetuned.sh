#!/usr/bin/env bash
# Evaluate a MIST checkpoint on the CASMI validation cohort.
#
# Usage: bash scripts/mist_eval_finetuned.sh [CKPT] [TAG]
#   CKPT  checkpoint path (default: newest in train_set/ft_run/checkpoints)
#   TAG   output tag, writes val/fp_preds_<TAG>/ (default: ft)
#
# Two stages:
#   1. pred_fp  -> fingerprints for every val spectrum
#   2. discrimination -> rank truth among same-formula isomers (the D3 condition)
#
# The zero-shot reference is hit1=0.1186 / MRR=0.2669 (cosine).
set -euo pipefail

PY="C:/Users/ak612/AppData/Local/Microsoft/WindowsApps/python.exe"
MIST="temp_probe/mist"
cd "$MIST"

CKPT="${1:-$(ls -t train_set/ft_run/*/best.ckpt 2>/dev/null | head -1)}"
TAG="${2:-ft}"
if [ -z "${CKPT:-}" ]; then
  echo "No checkpoint found under train_set/ft_run/*/best.ckpt" >&2
  exit 1
fi
echo "checkpoint: $CKPT"
echo "tag:        $TAG"

PYTHONPATH=repo/src "$PY" repo/src/mist/pred_fp.py \
  --model-ckpt    "$CKPT" \
  --labels-file   val/val_labels.tsv \
  --spec-folder   val/ms \
  --subform-folder val/subforms \
  --save-dir      "val/fp_preds_${TAG}" \
  --dataset-name  "casmi_val_${TAG}" \
  --subset-datasets none \
  --num-workers   0 \
  --gpu 2>&1 | grep -viE "futurewarning|torch.load|warnings.warn|it/s\]" | tail -12

PREDS="val/fp_preds_${TAG}/fp_preds_casmi_val_${TAG}.p"
if [ ! -f "$PREDS" ]; then
  PREDS="$(ls -t val/fp_preds_${TAG}/*.p 2>/dev/null | head -1)"
fi
echo "preds: $PREDS"

cd ../..
"$PY" scripts/mist_eval_discrimination.py "$MIST/$PREDS" "$MIST/val/fp_discrimination_${TAG}.csv"
