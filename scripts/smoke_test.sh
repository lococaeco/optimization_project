#!/usr/bin/env bash
# A few tiny training steps to check that everything runs (2 GPUs, 1.5B model, about 5 minutes).
# The same 8 problems are used every step, so the replay buffer gets used from step 2 on.
#
#   MODEL=/path/to/qwen2.5-1.5B-Instruct-Intent N_GPUS=2 OBJECTIVE=flow bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL=${MODEL:?set MODEL}
N_GPUS=${N_GPUS:-2}
OBJECTIVE=${OBJECTIVE:-flow}
ALPHA=${ALPHA:-0.2}
EPS=${EPS:-0.25}

python3 -m twoagent.main \
    worker.model.path="$MODEL" \
    algorithm.objective="$OBJECTIVE" \
    algorithm.alpha="$ALPHA" \
    algorithm.replay_fraction="$EPS" \
    data.train_files=data/math_train.parquet \
    data.train_max_samples=8 \
    data.train_batch_size=8 \
    data.val_files=data/math500.parquet \
    data.val_max_samples=16 \
    worker.rollout.n=4 \
    worker.rollout.max_num_turns=8 \
    worker.rollout.prompt_length=3072 \
    worker.rollout.val_kwargs.n=2 \
    worker.rollout.gpu_memory_utilization=0.4 \
    worker.actor.ppo_mini_batch_size=${MINI:-4} \
    worker.actor.ppo_micro_batch_size_per_gpu=4 \
    worker.rollout.log_prob_micro_batch_size_per_gpu=8 \
    reward.num_workers=8 \
    trainer.total_training_steps=${STEPS:-3} \
    trainer.test_freq=${STEPS:-3} \
    trainer.save_freq=${STEPS:-3} \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.experiment_name="smoke_${OBJECTIVE}_a${ALPHA}_e${EPS}" \
    "$@"
