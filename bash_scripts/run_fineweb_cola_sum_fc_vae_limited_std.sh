#!/bin/bash

source ./venv/bin/activate

torchrun \
    --nnodes=1 \
    --nproc-per-node=gpu \
    --rdzv-backend=c10d \
    ../scripts/cola_pretrain_custom_vae.py \
    -- \
    --dit-heads 8 \
    --vae-path ../../languageVAE/experiments/sum_fc_fineweb_16000steps_0712  \
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/fineweb \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_custom_sum_fc_vae_causal_limitedstd" \
    --device-batch-size 32 \
    --dit-block-size 16 \
    --total-batch-size 524288 \
    --vae-sample-max-std-context 0.25 \
    --vae-sample-max-std-target 0.25 \
    --max-padded-tail-len 0 \
    --val-data-dirs /scratch/users/k25137033/dlms/languageVAE/data/lambada