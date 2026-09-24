#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

SEED="${1:-100}"
DATA="${DATA:-P12}"
DEVICE="${DEVICE:-cuda:0}"

case "$DATA" in
  P12)
    heads=4; layers=1; window=7; epochs=150
    lambda_cls=5; lambda_graph=0.1
    lr_cls=1.41e-05; lr_rec=2.15e-04; wd_cls=1.37e-05; wd_rec=7.55e-05 ;;
  P19)
    heads=8; layers=3; window=9; epochs=150
    lambda_cls=20; lambda_graph=0.01
    lr_cls=3.16e-04; lr_rec=4.96e-04; wd_cls=2.61e-04; wd_rec=7.20e-04 ;;
  MIMICIII)
    heads=8; layers=1; window=7; epochs=100
    lambda_cls=20; lambda_graph=0.01
    lr_cls=2.00e-04; lr_rec=3.00e-04; wd_cls=1.00e-04; wd_rec=1.00e-04 ;;
  *) echo "Unknown DATA: $DATA (expected P12, P19, MIMICIII)" >&2; exit 2 ;;
esac

export TRACE_FFN="${TRACE_FFN:-true}"
export TRACE_NO_SOFTMAX="${TRACE_NO_SOFTMAX:-true}"
export TRACE_HEADS="${TRACE_HEADS:-$heads}"
export TRACE_LAYERS="${TRACE_LAYERS:-$layers}"

train_command=(python3 ours/train.py \
  --data "${DATA}" \
  --seed "${SEED}" \
  --run 1 \
  --epochs "$epochs" \
  --hidden_size 128 \
  --feature_dim 32 \
  --window_size "$window" \
  --batch_size 64 \
  --lambda_cls "$lambda_cls" \
  --lambda_graph "$lambda_graph" \
  --lr_cls "$lr_cls" \
  --lr_rec "$lr_rec" \
  --wd_cls "$wd_cls" \
  --wd_rec "$wd_rec" \
  --patience 5 \
  --warm_up 40 \
  --early_stopping 10 \
  --device "${DEVICE}" \
  --model "${DATA}_seed${SEED}")

# Inspect the exact invocation without loading data or starting training.
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'TRACE_HEADS=%s TRACE_LAYERS=%s TRACE_NO_SOFTMAX=%s TRACE_FFN=%s\n' \
    "$TRACE_HEADS" "$TRACE_LAYERS" "$TRACE_NO_SOFTMAX" "$TRACE_FFN"
  printf '%q ' "${train_command[@]}"
  printf '\n'
  exit 0
fi

"${train_command[@]}"
