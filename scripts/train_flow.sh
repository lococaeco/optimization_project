#!/usr/bin/env bash
# Step 2. RL with our flow-balance objective (main 7B setting of the report).
#
#   MODEL=checkpoints/sft_intent/global_step_XXX/huggingface N_GPUS=8 bash scripts/train_flow.sh
#
# Any extra argument is a Hydra override, e.g.  algorithm.alpha=0  (= plain TB)
#                                               algorithm.replay_fraction=0  (= no replay)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL=${MODEL:?set MODEL to the intent-SFT checkpoint}
N_GPUS=${N_GPUS:-8}
NAME=${NAME:-flow_7b}

python3 -m twoagent.main \
    worker.model.path="$MODEL" \
    algorithm.objective=flow \
    algorithm.alpha=0.2 \
    algorithm.beta=3.0 \
    algorithm.replay_fraction=0.25 \
    data.train_batch_size=128 \
    worker.rollout.n=16 \
    worker.actor.ppo_mini_batch_size=64 \
    worker.actor.optim.lr=1e-6 \
    worker.actor.optim.flow_head_lr=1e-4 \
    trainer.total_training_steps=250 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.experiment_name="$NAME" \
    "$@"
