#!/usr/bin/env bash
# Same training settings as B. Only the obstacle extension horizon changes.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    H) gpu=0; horizon=1.0 ;;
    I) gpu=1; horizon=0.75 ;;
    *) echo 'Usage: bash scripts/train_hi.sh H|I [--smoke]' >&2; exit 2 ;;
esac
out="$(pwd -P)/logs/exp_$1"
name="${1}_horizon${horizon}_baseB"
flags=()
if [[ $# == 2 && $2 == --smoke ]]; then
    out="$(pwd -P)/logs/smoke_$1"
    name="${name}_smoke"
    flags=(--iters 2 --save-interval 1 --eval-interval 1 --full-eval-interval 1)
elif [[ $# != 1 ]]; then
    echo 'Only --smoke is supported after the experiment letter' >&2
    exit 2
fi
mkdir -p "$out"
export GPU="${GPU:-$gpu}" WANDB_DIR="$out" WANDB_MODE=offline PYTHONUNBUFFERED=1
printf 'Run %s  GPU=%s  WANDB_MODE=%s  output=%s\n' "$name" "$GPU" "$WANDB_MODE" "$out"
exec bash scripts/train_traffic.sh \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 \
    --traffic-reward reward_v1 --rnn-chunk-carry --no-overlap-guard \
    --aheom-horizon "$horizon" --seed 20261218 --name "$name" --log-dir "$out" "${flags[@]}"
