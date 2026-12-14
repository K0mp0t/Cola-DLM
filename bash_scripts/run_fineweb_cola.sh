#!/bin/bash

source ./venv/bin/activate

torchrun \
    --nnodes=1 \
    --nproc-per-node=gpu \
    --rdzv-backend=c10d \
    --rdzv-endpoint=localhost:33999 \
    ../scripts/cola_pretrain.py \
    -- \
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/fineweb \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_default_cola" \
    --device-batch-size 8 \
    --total-batch-size 524288 \
    --target-param-data-ratio 12 \
    --val-data-dirs /scratch/users/k25137033/dlms/languageVAE/data/lambada
