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
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/owt \
    --val-data-dir /scratch/users/k25137033/dlms/languageVAE/data/owt \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_vae_owt_175k_steps" \
    --device-batch-size 64 \
    --dit-block-size 512 \
    --total-batch-size 262144 \
    --num-iterations 175000 \
    --adamw-warmup-steps 2000 \
    --eval-every 2500 \
    --save-every 5000