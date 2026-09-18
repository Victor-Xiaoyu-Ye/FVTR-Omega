#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
# v6 used the published v5 input snapshot unchanged.
source "${SCRIPT_DIR}/full_adapter_v5.env"
export CONFIG="${PROJECT}/configs/dl3dv_omega_reference_v6.yaml"
export RUN_NAME="${RUN_NAME:-dl3dv_omega_reference_v6}"
export TASK_MODE=evaluate
export EXPERIMENT_BUILD=0
exec bash "${SCRIPT_DIR}/train_baseline.sh"
