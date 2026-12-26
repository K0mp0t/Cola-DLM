#!/bin/bash

source ./venv/bin/activate

torchrun \
    --nnodes=1 \
    --nproc-per-node=gpu \
    --rdzv-backend=c10d \
    ../scripts/cola_pretrain_custom_vae.py \
    -- \
    --dit-heads 8 \
    --vae-path ../../languageVAE/experiments/sum_fc_fineweb_16000steps_0712 \
    --data-dir /scratch/users/k25137033/dlms/languageVAE/data/climbmix \
    --attn-backend sdpa \
    --optimizer adamw \
    --run="fineweb_custom_sum_fc_vae_causal" \
    --device-batch-size 32 \
    --dit-block-size 16 \
    --total-batch-size 524288 \
    --vae-sample-max-std-context 1.0 \
    --vae-sample-max-std-target 1.0 \
    --max-padded-tail-len 0 \
    --val-data-dirs /scratch/users/k25137033/dlms/languageVAE/data/lambada/validation  /scratch/users/k25137033/dlms/languageVAE/data/fineweb


# torchrun --nnodes=1 --nproc-per-node=2 --rdzv-backend=c10d ./scripts/cola_pretrain_custom_vae.py -- --dit-heads 8 --vae-path ../languageVAE/experiments/sum_fc_fineweb_16000steps_0712 --data-dir /scratch/users/k25137033/dlms/languageVAE/data/climbmix --attn-backend sdpa --optimizer adamw --run debug --device-batch-size 16 --dit-block-size 16 --total-batch-size 32768 --val-data-dirs /scratch/users/k25137033/dlms/languageVAE/data/lambada/validation  /scratch/users/k25137033/dlms/languageVAE/data/fineweb --eval-every 50
# torchrun --standalone ./scripts/cola_pretrain_custom_vae.py -- --dit-heads 8 --vae-path ../languageVAE/experiments/sum_fc_fineweb_16000steps_0712 --data-dir /scratch/users/k25137033/dlms/languageVAE/data/climbmix --attn-backend sdpa --optimizer adamw --run debug --device-batch-size 16 --dit-block-size 16 --total-batch-size 32768 --val-nwp-data-dirs /scratch/users/k25137033/dlms/languageVAE/data/lambada/validation  /scratch/users/k25137033/dlms/languageVAE/data/fineweb --eval-every 50 --eval-steps 10 --val-data-filepaths ./generate_task_data/mmlu.jsonl ./generate_task_data/hellaswag.jsonl ./generate_task_data/siqa.jsonl