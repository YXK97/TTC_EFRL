#!/usr/bin/env bash
# Run from the project root. Override the GPU with GPU=... and append CLI options as needed.
set -eu
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec python train.py --env AHEOMTraffic --algo defmarl --num-agents 1 --obs 8 \
    --visible-devices "$CUDA_VISIBLE_DEVICES" --n-env-train-per-gpu 32 --n-env-eval-per-gpu 32 \
    --reward-min -50 --save-interval 100 --eval-interval 100 --full-eval-interval 100 \
    --iters 10000 --batch-size 4096 --epoch_ppo 1 --max-step 512 --comm-radius 60 \
    --gnn-layers 8 --Vh-gnn-layers 4 --clip-eps-decay --clip-eps-init 0.30 \
    --clip-eps-decay-ratio 2 --clip-eps-warmup-iters 2000 --clip-eps-trans-iters 4000 \
    --lr-actor-decay --lr-actor-init 6e-5 --lr-actor-decay-ratio 3 \
    --lr-actor-warmup-iters 1000 --lr-actor-trans-iters 6000 \
    --lr-critic-decay --lr-critic-init 2e-4 --lr-critic-decay-ratio 10 \
    --lr-critic-warmup-iters 1000 --lr-critic-trans-iters 6000 \
    --coef-ent-decay --coef-ent-init 2e-2 --coef-ent-decay-ratio 50 \
    --coef-ent-warmup-iters 1000 --coef-ent-trans-iters 7000 \
    --project-name AHEOMTraffic_test --seed 20261216 "$@"
