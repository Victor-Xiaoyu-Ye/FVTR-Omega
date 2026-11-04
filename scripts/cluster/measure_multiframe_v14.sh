#!/usr/bin/env bash
# Same nested 1/2/4-view protocols, final full weights, independent inference timing.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${OUTPUT_URL:?ModelArts output required}"
: "${SOURCE_RUN_NAME:?Set completed v14 run}"
: "${MEASURE_ID:?Set a unique measurement ID}"
[[ "${SOURCE_RUN_NAME}" =~ ^scannetpp_multiframe_v14_[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "${MEASURE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="measure_multiframe_v14_${MEASURE_ID}"
export FVTR_RUN_DIR="${MEASURE_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_multiframe_v14_visibility_v2}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_multiframe_v14_visibility_v2"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_multiframe_v14_visibility_v2"
export SCANNET_PARENT_CACHE="${SCANNET_PARENT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export SCANNET_PARENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export SCANNET_PARENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export SCANNET_MULTIFRAME_PREPARE=1 INPUT_ATTEMPT_ID="measure_${MEASURE_ID}"
export CONFIG="${FVTR_EXPERIMENT}/scannetpp_multiframe_v14.yaml"
export FVTR_FULL_MODEL_RECEIPT=unused_for_inference
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT SOURCE_SHA256 EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE SCANNET_PREPARE RECOVERY_PROBE_PREPARE
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
export MEASURE_SOURCE_MIRROR_ROOT="${OUTPUT_URL%/}/fvtr_omega/${SOURCE_RUN_NAME}"
export SOURCE_POINTER=final TASK_MODE=measure RESUME=0
export MEASURE_WARMUP="${MEASURE_WARMUP:-20}" MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points MEASURE_TIMING_ONLY=1 MEASURE_COMPONENTS=1
exec bash "${SCRIPT_DIR}/train_baseline.sh"
