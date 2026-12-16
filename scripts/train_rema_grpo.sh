#!/usr/bin/env bash
# Baselines with ReMA's objective: GRPO with turn-level ratio clipping, no KL, no replay.
#
#   ReMA (its own prompts, no intent tags):
#       MODEL=<starting checkpoint> bash scripts/train_rema_grpo.sh
#   GRPO + intents (same intent-SFT start point and prompts as ours, only the objective differs):
#       MODEL=checkpoints/sft_intent/.../huggingface INTENTS=true NAME=grpo_intent_7b bash scripts/train_rema_grpo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL=${MODEL:?set MODEL}
N_GPUS=${N_GPUS:-8}
INTENTS=${INTENTS:-false}
NAME=${NAME:-rema_grpo_7b}

python3 -m twoagent.main \
    worker.model.path="$MODEL" \
    algorithm.objective=grpo \
    algorithm.use_intents="$INTENTS" \
    algorithm.replay_fraction=0 \
    data.train_batch_size=128 \
    worker.rollout.n=16 \
    worker.actor.ppo_mini_batch_size=64 \
    worker.actor.optim.lr=1e-6 \
    trainer.total_training_steps=250 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.experiment_name="$NAME" \
    "$@"
