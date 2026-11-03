#!/usr/bin/env bash
# Independent SP1 replicas, pinned final weights; no diagnostics or I/O in timing.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${OUTPUT_URL:?ModelArts output required}"
: "${SOURCE_RUN_NAME:?Set the completed v13 training run}"
: "${MEASURE_ID:?Use a unique measurement identity on every node}"
export RECOVERY_ARM="${RECOVERY_ARM:-late}"
case "${RECOVERY_ARM}" in late|pyramid) ;; *) exit 2 ;; esac
[[ "${SOURCE_RUN_NAME}" =~ ^scannetpp_recovery_v13_${RECOVERY_ARM}_[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "${MEASURE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="measure_recovery_v13_${RECOVERY_ARM}_${MEASURE_ID}"
export FVTR_RUN_DIR="${SUITE_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export SCANNET_SOURCE_ROOT="${SCANNET_SOURCE_ROOT:-${OWNER_ROOT}/dataset/wai_dataset/scannetppv2}"
export SCANNET_PREPARE=1
export INPUT_ATTEMPT_ID="recovery_measure_${RECOVERY_ARM}_${MEASURE_ID}"
export CONFIG="${PROJECT}/configs/scannetpp_recovery_v13_${RECOVERY_ARM}.yaml"
# Configuration interpolation needs this field; inference loads the final receipt below.
export FVTR_FULL_MODEL_RECEIPT=unused_for_inference
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT SOURCE_SHA256 EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
export MEASURE_SOURCE_MIRROR_ROOT="${OUTPUT_URL%/}/fvtr_omega/${SOURCE_RUN_NAME}"
export SOURCE_POINTER=final TASK_MODE=measure RESUME=0
export MEASURE_WARMUP="${MEASURE_WARMUP:-20}" MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points MEASURE_TIMING_ONLY=1 MEASURE_COMPONENTS=1
exec bash "${SCRIPT_DIR}/train_baseline.sh"
