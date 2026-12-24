#!/usr/bin/env bash
# Steering amplitude x per-step rate limit. Same seed and training settings as J.
set -euo pipefail
cd "$(dirname "$0")/.."
seed=20261218
case "${1:-}" in
    O) gpu=0; limit=20; step=1 ;;
    P) gpu=1; limit=40; step=1 ;;
    Q) gpu=0; limit=20; step=2 ;;
    R) gpu=1; limit=40; step=2 ;;
    *) echo 'Usage: bash scripts/train_opqr.sh O|P|Q|R [--smoke]' >&2; exit 2 ;;
esac
out="$(pwd -P)/logs/exp_$1"
name="${1}_steer${limit}_step${step}_baseJ"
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
    --aheom-horizon 1.0 --coef-ent-warmup-iters 3000 \
    --steer-limit-deg "$limit" --steer-step-deg "$step" \
    --seed "$seed" --name "$name" --log-dir "$out" "${flags[@]}" 2>&1 | tee "$log"
