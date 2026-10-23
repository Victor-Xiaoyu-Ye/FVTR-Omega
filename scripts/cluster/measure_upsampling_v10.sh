#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
EXPERIMENT_ARM="${EXPERIMENT_ARM:-lr2}"
case "${EXPERIMENT_ARM}" in lr2|lr_multi|hr1|hr2) ;; *) echo 'Invalid EXPERIMENT_ARM' >&2; exit 2 ;; esac
: "${SOURCE_RUN_NAME:?Set the completed v10 training run to measure}"
[[ "${SOURCE_RUN_NAME}" == dl3dv_upsampling_v10_${EXPERIMENT_ARM}* ]] || exit 2
export CONFIG="${PROJECT}/configs/dl3dv_upsampling_v10_${EXPERIMENT_ARM}.yaml"
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="${RUN_NAME:-measure_${SOURCE_RUN_NAME}_final}"
[[ "${RUN_NAME}" =~ ^measure_[a-zA-Z0-9_-]+$ ]] || exit 2
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_upsampling_v10}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/dl3dv_upsampling_v10"
export EXPERIMENT_RECIPE="${PROJECT}/configs/dl3dv_upsampling_v10_inputs.json"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_upsampling_v10"
# Measurement only reuses completed audited inputs; it must never rebuild them.
export EXPERIMENT_BUILD=0 TASK_MODE=measure RESUME=0
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
export SOURCE_POINTER="${SOURCE_POINTER:-final}"
export MEASURE_WARMUP="${MEASURE_WARMUP:-20}"
export MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
exec bash "${SCRIPT_DIR}/train_baseline.sh"
