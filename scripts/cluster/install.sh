#!/usr/bin/env bash
set -euo pipefail
PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON_BIN="${PYTHON_BIN:-python}"
# Use the platform's matched torch/torch_npu/torchvision/CANN stack.
"${PYTHON_BIN}" -c 'import torch,torch_npu,torchvision,moxing; print("torch",torch.__version__,"torch_npu",torch_npu.__version__)'
CONSTRAINTS=$(mktemp)
trap 'rm -f -- "${CONSTRAINTS}"' EXIT
"${PYTHON_BIN}" - "${CONSTRAINTS}" <<'PY'
import importlib.metadata as metadata
import sys
from pathlib import Path
Path(sys.argv[1]).write_text("\n".join(
    f"{name}=={metadata.version(name)}" for name in ("torch", "torchvision", "torch-npu")
) + "\n")
PY
"${PYTHON_BIN}" -m pip install --constraint "${CONSTRAINTS}" numpy pillow pyyaml safetensors timm tensorboard
"${PYTHON_BIN}" -m pip install --no-deps -e "${PROJECT}"
