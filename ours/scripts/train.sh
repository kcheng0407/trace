#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

SEED="${1:-100}"
DATA="${DATA:-P12}"
DEVICE="${DEVICE:-cuda:0}"

# Configurations of the paper (Table 5). On P12 and P19 the window, feature and
# hidden sizes, the batch size, the reconstruction optimiser settings and the
# graph weight are GARLIC's published values; the classifier learning rate, its
# weight decay and the number of retention layers were selected on an 18-point
# grid by validation AUPRC:
#   P12  lr_cls {1e-5, 3e-5, 1e-4} x wd_cls {1e-5, 1e-4, 1e-3} x layers {1, 2}
#   P19  lr_cls {1e-4, 3e-4, 1e-3} x wd_cls {1e-5, 1e-4, 1e-3} x layers {1, 3}
case "$DATA" in
  P12)
    heads=8; layers=2; window=3; feature=16; hidden=128; batch=64; patience=3
    lambda_cls=5; lambda_graph=0.01
    lr_cls=1e-4; lr_rec=1e-3; wd_cls=1e-4; wd_rec=5e-4 ;;
  P19)
    heads=8; layers=1; window=9; feature=32; hidden=512; batch=256; patience=3
    lambda_cls=5; lambda_graph=0.01
    lr_cls=1e-3; lr_rec=1e-3; wd_cls=1e-3; wd_rec=1e-4 ;;
  MIMICIII)
    heads=8; layers=1; window=7; feature=32; hidden=128; batch=64; patience=5
    lambda_cls=20; lambda_graph=0.01
    lr_cls=2e-4; lr_rec=3e-4; wd_cls=1e-4; wd_rec=1e-4 ;;
  *) echo "Unknown DATA: $DATA (expected P12, P19, MIMICIII)" >&2; exit 2 ;;
esac

# Any preset can be overridden from the environment, e.g. LR_CLS=3e-5 LAYERS=1.
layers="${LAYERS:-$layers}"; lr_cls="${LR_CLS:-$lr_cls}"; wd_cls="${WD_CLS:-$wd_cls}"

export TRACE_FFN="${TRACE_FFN:-true}"
export TRACE_NO_SOFTMAX="${TRACE_NO_SOFTMAX:-true}"
export TRACE_HEADS="${TRACE_HEADS:-$heads}"
export TRACE_LAYERS="${TRACE_LAYERS:-$layers}"

train_command=(python3 ours/train.py \
  --data "${DATA}" \
  --seed "${SEED}" \
  --run 1 \
  --epochs 100 \
  --hidden_size "$hidden" \
  --feature_dim "$feature" \
  --window_size "$window" \
  --batch_size "$batch" \
  --lambda_cls "$lambda_cls" \
  --lambda_graph "$lambda_graph" \
  --lr_cls "$lr_cls" \
  --lr_rec "$lr_rec" \
  --wd_cls "$wd_cls" \
  --wd_rec "$wd_rec" \
  --patience "$patience" \
  --warm_up 40 \
  --early_stopping 10 \
  --device "${DEVICE}" \
  --model "${DATA}_lr${lr_cls}_wd${wd_cls}_L${layers}_seed${SEED}")

# Inspect the exact invocation without loading data or starting training.
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'TRACE_HEADS=%s TRACE_LAYERS=%s TRACE_NO_SOFTMAX=%s TRACE_FFN=%s\n' \
    "$TRACE_HEADS" "$TRACE_LAYERS" "$TRACE_NO_SOFTMAX" "$TRACE_FFN"
  printf '%q ' "${train_command[@]}"
  printf '\n'
  exit 0
fi

"${train_command[@]}"
