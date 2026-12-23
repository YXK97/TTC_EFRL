#!/usr/bin/env bash
# Each arm changes one setting relative to the same A/B/C/D baseline.
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
    E) gpu=0; label=z20;     change=(--reward-min -20) ;;
    F) gpu=1; label=ent3000; change=(--coef-ent-warmup-iters 3000) ;;
    G) gpu=0; label=clip020; change=(--clip-eps-decay-ratio 1.5) ;;
    *) echo 'Usage: bash scripts/train_efg.sh E|F|G [--smoke]' >&2; exit 2 ;;
esac
case "${BASELINE:=B}" in
    A) flags=(--no-overlap-guard) ;;
    B) flags=(--no-overlap-guard --rnn-chunk-carry) ;;
    C) flags=(--overlap-guard) ;;
    D) flags=(--overlap-guard --rnn-chunk-carry) ;;
    *) echo 'BASELINE must be A, B, C or D' >&2; exit 2 ;;
esac
out="$(pwd -P)/logs/exp_$1"
name="${1}_${label}_base${BASELINE}"
if [[ $# == 2 && $2 == --smoke ]]; then
    # Keep the full training shapes, including the first PPO update and evaluation.
    out="$(pwd -P)/logs/smoke_$1"
    name="${name}_smoke"
    flags+=(--iters 2 --save-interval 1 --eval-interval 1 --full-eval-interval 1 --disable-wandb)
elif [[ $# != 1 ]]; then
    echo 'Only --smoke is supported after the experiment letter' >&2
    exit 2
fi
mkdir -p "$out"
export GPU="${GPU:-$gpu}" WANDB_DIR="$out" WANDB_MODE="${WANDB_MODE:-offline}"
export PYTHONUNBUFFERED=1
printf 'Run %s  GPU=%s  WANDB_MODE=%s  output=%s  change=%s\n' \
    "$name" "$GPU" "$WANDB_MODE" "$out" "${change[*]}"
exec bash scripts/train_traffic.sh \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 \
    --traffic-reward reward_v1 "${flags[@]}" "${change[@]}" \
    --seed 20261218 --name "$name" --log-dir "$out"
