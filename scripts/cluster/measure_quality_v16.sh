#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${SOURCE_RUN_NAME:?}" "${QUALITY_PHASE:?}" "${MEASURE_ID:?}"
[[ "${QUALITY_PHASE}" == joint4 || "${QUALITY_PHASE}" == joint8 ]] || exit 2
[[ "${MEASURE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN_NAME}"
export MEASURE_SOURCE_MIRROR_ROOT="${OUTPUT_URL%/}/fvtr_omega/${SOURCE_RUN_NAME}"
export RUN_NAME="measure_quality_v16_${QUALITY_PHASE}_${MEASURE_ID}"
export FVTR_RUN_DIR="${QUALITY_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}" FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
export CONFIG="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/quality.yaml"
export FVTR_FULL_MODEL_RECEIPT=unused_for_inference
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT
# SOURCE_SHA256 in the training environment identifies its parent, not this run.
unset SOURCE_SHA256
export SOURCE_POINTER=final TASK_MODE=measure RESUME=0
export MEASURE_WARMUP="${MEASURE_WARMUP:-20}" MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points MEASURE_TIMING_ONLY=1 MEASURE_COMPONENTS=0
# The template contains a parent pin used only for training initialization.
export QUALITY_PARENT_SHA256=unused_for_inference
bash "${SCRIPT_DIR}/train_baseline.sh"
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/completion"
"${PYTHON_BIN:-python}" "${PROJECT}/scripts/run_cpu_job.py" --devices "${NPROC_PER_NODE}" --directory "${directory}" \
  --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/completion" \
  --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/completion" \
  -- "${PYTHON_BIN:-python}" "${PROJECT}/scripts/check_run_completion.py" --measurement \
  --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
  --world "$((NNODES*NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
  --output "${directory}/complete.json" --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/completion" \
  --timeout "${INPUT_WAIT_SECONDS}"
