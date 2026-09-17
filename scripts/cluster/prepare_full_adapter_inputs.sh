#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
source "${SCRIPT_DIR}/full_adapter_v5.env"
export RUN_NAME="${RUN_NAME:-dl3dv_full_adapter_v5_inputs}"
export TASK_MODE=prepare
export EXPERIMENT_BUILD=1
export RESUME=0
exec bash "${SCRIPT_DIR}/train_baseline.sh"
