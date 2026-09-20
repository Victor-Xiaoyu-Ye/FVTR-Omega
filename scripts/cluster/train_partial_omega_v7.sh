#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-3}}"
export EXPERIMENT_URL="${EXPERIMENT_URL:-${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}/fvtr_omega/dependencies/experiments/dl3dv_partial_omega_v7}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_partial_omega_v7}"
export EXPERIMENT_RECIPE="${EXPERIMENT_RECIPE:-${PROJECT}/configs/dl3dv_partial_omega_v7_inputs.json}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
export EXPERIMENT_MIRROR_URL="${EXPERIMENT_MIRROR_URL:-${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_partial_omega_v7}"
VARIANT="${VARIANT:-partial_omega}"
case "${VARIANT}" in
  partial_omega|camera_only) ;;
  *) echo 'VARIANT must be partial_omega or camera_only' >&2; exit 2 ;;
esac
export CONFIG="${PROJECT}/configs/dl3dv_${VARIANT}_v7.yaml"
export RUN_NAME="${RUN_NAME:-dl3dv_${VARIANT}_v7}"
export STOP_AFTER="${STOP_AFTER:-0}"
export TASK_MODE=train
export EXPERIMENT_BUILD=1
exec bash "${SCRIPT_DIR}/train_baseline.sh"
