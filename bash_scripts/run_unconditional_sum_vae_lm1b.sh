#!/bin/bash

source ./venv/bin/activate

torchrun \
    --nnodes=1 \
    --nproc-per-node=gpu \
    --rdzv-backend=c10d \
    ./scripts/unconditional_train.py \
    -- \
    --dit-heads 8 \
    --vae-path ../languageVAE/experiments/sum_fc_fineweb_16000steps_0712 \
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/lm1b/train \
    --val-data-dir /scratch/users/k25137033/dlms/languageVAE/data/lm1b/test \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_vae_lm1b_750k_steps" \
    --device-batch-size 128 \
    --dit-block-size 64 \
    --total-batch-size 65536 \
    --num-iterations 750000 \
    --adamw-warmup-steps 5000 \
    --eval-every 7500 \
    --save-every 25000