#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

SEED="${1:-100}"
DATA="${DATA:-P12}"
DEVICE="${DEVICE:-cuda:0}"

export TRACE_FFN="${TRACE_FFN:-true}"
export TRACE_NO_SOFTMAX="${TRACE_NO_SOFTMAX:-true}"
export TRACE_HEADS="${TRACE_HEADS:-4}"
export TRACE_LAYERS="${TRACE_LAYERS:-1}"

mkdir -p "models/${DATA}" "logs/${DATA}"

python3 train.py \
  --data "${DATA}" \
  --seed "${SEED}" \
  --run 1 \
  --epochs 150 \
  --hidden_size 128 \
  --feature_dim 32 \
  --window_size 7 \
  --batch_size 64 \
  --lambda_cls 5 \
  --lambda_graph 0.1 \
  --lr_cls 1.41e-05 \
  --lr_rec 2.15e-04 \
  --wd_cls 1.37e-05 \
  --wd_rec 7.55e-05 \
  --patience 5 \
  --warm_up 40 \
  --early_stopping 10 \
  --device "${DEVICE}" \
  --model "${DATA}_seed${SEED}"
