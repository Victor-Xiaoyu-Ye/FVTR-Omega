#!/usr/bin/env bash
# Independent SP1 replicas, pinned final weights; no diagnostics or I/O in timing.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${OUTPUT_URL:?ModelArts output required}"
: "${SOURCE_RUN_NAME:?Set the completed source run}"
: "${MEASURE_ID:?Use a unique measurement ID on every node}"
MEASURE_ARM="${MEASURE_ARM:-no_skip}"
case "${MEASURE_ARM}" in
  no_skip) [[ "${SOURCE_RUN_NAME}" =~ ^scannetpp_continuation_v15_[a-zA-Z0-9_-]+$ ]] || exit 2 ;;
  late) [[ "${SOURCE_RUN_NAME}" == scannetpp_recovery_v13_late_recovery_20261103_01 ]] || exit 2 ;;
  pyramid) [[ "${SOURCE_RUN_NAME}" == scannetpp_recovery_v13_pyramid_recovery_20261103_01 ]] || exit 2 ;;
  *) exit 2 ;;
esac
[[ "${MEASURE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="measure_continuation_v15_${MEASURE_ARM}_${MEASURE_ID}"
export FVTR_RUN_DIR="${MEASURE_RUN_BASE:-${SUITE_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}}/${RUN_NAME}"
export FVTR_EXPERIMENT="${CONTINUATION_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export RECOVERY_PROBE_PREPARE=1
case "${MEASURE_ARM}" in
  no_skip) export CONFIG="${PROJECT}/configs/scannetpp_continuation_v15.yaml" ;;
  *) export CONFIG="${PROJECT}/configs/scannetpp_recovery_v13_${MEASURE_ARM}.yaml" ;;
esac
# Configuration interpolation needs this field; inference loads the final receipt below.
export FVTR_FULL_MODEL_RECEIPT=unused_for_inference
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT SOURCE_SHA256 EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE SCANNET_PREPARE SCANNET_MULTIFRAME_PREPARE
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
export MEASURE_SOURCE_MIRROR_ROOT="${OUTPUT_URL%/}/fvtr_omega/${SOURCE_RUN_NAME}"
case "${MEASURE_ARM}" in
  late) export SOURCE_SHA256=c5760cd3fec461e495394136d8fa342045356027f9bd1318c3f945c4172cb916 ;;
  pyramid) export SOURCE_SHA256=f710dd7661ca8d5ac7aa903de79c84743712b9d3946128d54bc778b38de0d6f2 ;;
esac
export SOURCE_POINTER=final TASK_MODE=measure RESUME=0
export MEASURE_WARMUP="${MEASURE_WARMUP:-20}" MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points MEASURE_TIMING_ONLY=1 MEASURE_COMPONENTS=1
exec bash "${SCRIPT_DIR}/train_baseline.sh"
