#!/usr/bin/env bash
# Hyper-parameter sweep 2: replay fraction epsilon (alpha fixed at 0.2).
# epsilon = 0 means no replay at all.  Run with the 1.5B intent model to keep it cheap.
#
#   MODEL=/path/to/qwen2.5-1.5B-Instruct-Intent N_GPUS=8 bash scripts/sweep_replay.sh
set -euo pipefail
cd "$(dirname "$0")/.."

for EPS in 0 0.1 0.25 0.5; do
    NAME="sweep_replay_${EPS}" bash scripts/train_flow.sh \
        algorithm.alpha=0.2 algorithm.replay_fraction="$EPS" "$@"
done
