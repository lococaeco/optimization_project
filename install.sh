#!/usr/bin/env bash
# Create a virtual env and install the dependencies (Linux x86_64, Python 3.12, CUDA 12.x).
#   bash install.sh [VENV_DIR]      (default: .venv)
set -euo pipefail
cd "$(dirname "$0")"
VENV=${1:-.venv}

if command -v uv >/dev/null 2>&1; then   # uv is much faster, but plain pip also works
    uv venv "$VENV" --python 3.12 --seed
    PIP="uv pip install --python $VENV/bin/python"
else
    python3.12 -m venv "$VENV"
    "$VENV/bin/python" -m pip install -U pip wheel
    PIP="$VENV/bin/python -m pip install"
fi

$PIP -r requirements.txt
$PIP "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
$PIP flashinfer-python==0.3.1

"$VENV/bin/python" -c "import torch, vllm, flash_attn, transformers; print('torch', torch.__version__, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
echo "done. activate with: source $VENV/bin/activate"
