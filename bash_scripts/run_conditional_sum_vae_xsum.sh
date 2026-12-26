#!/bin/bash

source ./venv/bin/activate


torchrun \
    --nnodes=1 \
    --nproc-per-node=gpu \
    --rdzv-backend=c10d \
    ./scripts/xsum_train.py \
    -- \
    --dit-heads 8 \
    --vae-path ../languageVAE/experiments/sum_fc_fineweb_16000steps_0712 \
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/xsum/train \
    --val-data-dir /scratch/users/k25137033/dlms/languageVAE/data/xsum/validation \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_vae_xsum_default_100k_steps" \
    --num-iterations 100000 \
    --adamw-warmup-steps 2000 \
    --device-batch-size 64 \
    --dit-block-size 32 \
    --max-src-seq-len 512 \
    --max-tgt-seq-len 64 \
    --total-batch-size 147456 \
    --eval-every 2500 \
    --save-every 5000