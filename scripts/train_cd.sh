#!/usr/bin/env bash
# Complete the A/B factorial experiment with the geometric cost floor enabled.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    C) gpu=0; name=C_guard; carry=() ;;
    D) gpu=1; name=D_rnn_guard; carry=(--rnn-chunk-carry) ;;
    *) echo 'Usage: bash scripts/train_cd.sh C|D' >&2; exit 2 ;;
esac
out="$(pwd -P)/logs/exp_$1"
mkdir -p "$out"
export WANDB_DIR="$out"
export GPU="$gpu"
exec bash scripts/train_traffic.sh \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 \
    --reward-min -50 --traffic-reward reward_v1 --overlap-guard "${carry[@]}" \
    --seed 20261218 --use-proxy --name "$name" --log-dir "$out"
