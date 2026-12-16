#!/usr/bin/env bash
# Hyper-parameter sweep 1: weight alpha of the per-turn residuals (replay fixed at 0.25).
# alpha = 0 is plain trajectory balance.  Run with the 1.5B intent model to keep it cheap.
#
#   MODEL=/path/to/qwen2.5-1.5B-Instruct-Intent N_GPUS=8 bash scripts/sweep_alpha.sh
set -euo pipefail
cd "$(dirname "$0")/.."

for ALPHA in 0 0.1 0.2 0.5; do
    NAME="sweep_alpha_${ALPHA}" bash scripts/train_flow.sh \
        algorithm.alpha="$ALPHA" algorithm.replay_fraction=0.25 "$@"
done
