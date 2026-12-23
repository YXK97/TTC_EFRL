#!/usr/bin/env bash
# Run the two arms in separate terminals. Only the obstacle cost floor differs.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    off) gpu=0; guard=--no-overlap-guard ;;
    on)  gpu=1; guard=--overlap-guard ;;
    *) echo 'Usage: bash scripts/train_pair.sh off|on [train.py options]' >&2; exit 2 ;;
esac
arm="guard_$1"
shift
out="$(pwd -P)/logs/$arm"
mkdir -p "$out"
export WANDB_DIR="$out"
export GPU="${GPU:-$gpu}"
exec bash scripts/train_traffic.sh \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 \
    --seed 20261218 --use-proxy --rnn-chunk-carry --traffic-reward reward_v1 \
    --name "$arm" --log-dir "$out" "$guard" "$@"
