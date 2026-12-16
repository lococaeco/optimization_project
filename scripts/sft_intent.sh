#!/usr/bin/env bash
# Step 1. Intent SFT: teach the base model the two-agent format with intent tags.
# Data: data/sft_intent.parquet (817 LIMO solutions rewritten as high-level / low-level turns,
# one row per agent view).  The result is the starting point (and frozen reference) for RL.
#
#   BASE_MODEL=Qwen/Qwen2.5-7B N_GPUS=8 bash scripts/sft_intent.sh
#   -> checkpoints/sft_intent/global_step_*/huggingface
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

BASE_MODEL=${BASE_MODEL:-Qwen/Qwen2.5-7B}
N_GPUS=${N_GPUS:-8}
OUT=${OUT:-checkpoints/sft_intent}

torchrun --standalone --nnodes=1 --nproc_per_node="$N_GPUS" -m verl.trainer.fsdp_sft_trainer \
    data.train_files=data/sft_intent.parquet \
    data.val_files=data/sft_intent.parquet \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.max_length=5120 \
    data.truncation=error \
    data.train_batch_size=8 \
    data.micro_batch_size_per_gpu=1 \
    model.partial_pretrain="$BASE_MODEL" \
    model.fsdp_config.model_dtype=bf16 \
    use_remove_padding=true \
    optim.lr=1e-5 \
    optim.betas='[0.9,0.95]' \
    optim.weight_decay=0.01 \
    optim.clip_grad=1.0 \
    optim.lr_scheduler=cosine \
    optim.lr_warmup_steps_ratio=0.0 \
    trainer.default_local_dir="$OUT" \
    trainer.project_name=team12-sft \
    trainer.experiment_name=intent_sft \
    trainer.logger='[console]' \
    trainer.total_epochs=3 \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.checkpoint.save_contents='[hf_model]' \
    trainer.n_gpus_per_node="$N_GPUS" \
    hydra.run.dir="$OUT/hydra" \
    "$@"
