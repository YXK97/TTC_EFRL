#!/usr/bin/env bash
# GPU=1 by default. Keep the original 10k schedule and seed for comparison.
set -eu
cd "$(dirname "$0")/.."
exec bash scripts/train_traffic.sh --env AHEOMTrafficV2 --rnn-chunk-carry \
    --n-env-train-per-gpu 128 --n-env-eval-per-gpu 128 --reward-min -30 \
    --seed 20261218 --name traffic_v2 --use-proxy "$@"
