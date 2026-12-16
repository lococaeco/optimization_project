#!/usr/bin/env bash
# Evaluate a checkpoint on the 7 math benchmarks: avg@N and pass@N (default N=16, temperature 0.6).
#
#   MODEL=runs/flow_7b/global_step_250/actor/huggingface N_GPUS=8 NAME=eval_flow_7b bash scripts/eval.sh
#   -> runs/$NAME/metrics.jsonl, runs/$NAME/val_generations/   (summary: python tools/summarize.py runs/$NAME)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

MODEL=${MODEL:?set MODEL to a checkpoint (.../actor/huggingface)}
N_GPUS=${N_GPUS:-8}
N=${N:-16}
NAME=${NAME:-eval}

python3 -m twoagent.main \
    worker.model.path="$MODEL" \
    data.val_files="${VAL_FILES:-data/math_test.parquet}" \
    data.val_batch_size=1024 \
    worker.rollout.val_kwargs.n="$N" \
    worker.rollout.val_kwargs.temperature=0.6 \
    trainer.val_only=true \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.experiment_name="$NAME" \
    "$@"
