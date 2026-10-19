#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
MEASURE_MODEL="${MEASURE_MODEL:-omega}"
case "${MEASURE_MODEL}" in
  omega) CONFIG_FILE=dl3dv_omega_measurement.yaml ;;
  v8) CONFIG_FILE=dl3dv_scene_v8.yaml ;;
  v9) CONFIG_FILE=dl3dv_joint_v9.yaml ;;
  dino_native|dino_pool4|fastvit_s4) CONFIG_FILE="dl3dv_control_${MEASURE_MODEL}.yaml" ;;
  *) echo 'Unknown MEASURE_MODEL' >&2; exit 2 ;;
esac
export CONFIG="${PROJECT}/configs/${CONFIG_FILE}"
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="${RUN_NAME:-measure_${MEASURE_MODEL}_v1}"
[[ "${RUN_NAME}" == measure_* ]] || { echo 'Measurement RUN_NAME must start with measure_' >&2; exit 2; }
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_joint_v9}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/dl3dv_joint_v9"
export EXPERIMENT_RECIPE="${PROJECT}/configs/dl3dv_joint_v9_inputs.json"
export EXPERIMENT_MIRROR_URL="${EXPERIMENT_MIRROR_URL:-${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_joint_v9}"
export EXPERIMENT_BUILD=1 TASK_MODE=measure RESUME=0
if [[ -n "${SOURCE_RUN_NAME:-}" ]]; then
  export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
fi
if [[ "${MEASURE_MODEL}" == v8 || "${MEASURE_MODEL}" == v9 || "${MEASURE_MODEL}" == fastvit_s4 ]]; then
  : "${MEASURE_SOURCE_ROOT:?Set SOURCE_RUN_NAME or MEASURE_SOURCE_ROOT for trained FastViT weights}"
fi
exec bash "${SCRIPT_DIR}/train_baseline.sh"
