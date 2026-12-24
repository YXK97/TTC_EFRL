#!/usr/bin/env bash
# Complete the F x H comparison for seed 20261218 and repeat it for 20261224.
set -euo pipefail
cd "$(dirname "$0")/.."
seed=20261224
case "${1:-}" in
    J) gpu=0; horizon=1.0; warmup=3000; seed=20261218 ;;
    K) gpu=1; horizon=1.5; warmup=1000 ;;
    L) gpu=0; horizon=1.0; warmup=1000 ;;
    M) gpu=1; horizon=1.0; warmup=3000 ;;
    N) gpu=0; horizon=1.5; warmup=3000 ;;
    *) echo 'Usage: bash scripts/train_jn.sh J|K|L|M|N [--smoke]' >&2; exit 2 ;;
esac
out="$(pwd -P)/logs/exp_$1"
name="${1}_horizon${horizon}_ent${warmup}"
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
log="$out/console_$(date +%Y%m%d_%H%M%S).log"
printf 'Run %s  seed=%s  GPU=%s  WANDB_MODE=%s  log=%s\n' "$name" "$seed" "$GPU" "$WANDB_MODE" "$log"
bash scripts/train_traffic.sh \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 \
    --traffic-reward reward_v1 --rnn-chunk-carry --no-overlap-guard \
    --aheom-horizon "$horizon" --coef-ent-warmup-iters "$warmup" \
    --seed "$seed" --name "$name" --log-dir "$out" "${flags[@]}" 2>&1 | tee "$log"
