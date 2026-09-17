#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
source "${SCRIPT_DIR}/full_adapter_v5.env"
export CONFIG="${PROJECT}/configs/dl3dv_full_adapter.yaml"
export RUN_NAME="${RUN_NAME:-dl3dv_full_adapter_v5}"
export STOP_AFTER="${STOP_AFTER:-0}"
export TASK_MODE=train
export EXPERIMENT_BUILD=1
exec bash "${SCRIPT_DIR}/train_baseline.sh"
