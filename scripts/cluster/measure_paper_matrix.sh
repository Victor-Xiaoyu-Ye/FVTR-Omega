#!/usr/bin/env bash
# Same checkout and ModelArts flow; eight independent node lanes, no training.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
# Pip uses the cluster's configured intranet index. Model APIs stay offline.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
: "${CAMPAIGN_ID:?Set a fresh paper evaluation CAMPAIGN_ID}"
: "${MATRIX_ATTEMPT_ID:?Set a fresh MATRIX_ATTEMPT_ID for this allocation}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
[[ "${CAMPAIGN_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid CAMPAIGN_ID' >&2; exit 2; }
[[ "${MATRIX_ATTEMPT_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid MATRIX_ATTEMPT_ID' >&2; exit 2; }
NNODES="${NNODES:-${VC_WORKER_NUM:-8}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK+x}" && -z "${VC_TASK_INDEX+x}" ]]; then
  echo 'Multi-node launch requires NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
[[ "${NPROC_PER_NODE}" == 8 ]] || { echo 'This matrix requires 8 devices per node' >&2; exit 2; }
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export FVTR_DEPS="${FVTR_DEPS:-/cache/yexiaoyu/fvtr_omega/dependencies/v1}"
PAPER_CACHE="${PAPER_CACHE:-/cache/yexiaoyu/fvtr_omega/paper-matrix-cache}"
DA3_BUNDLE="${DA3_BUNDLE:-/cache/yexiaoyu/fvtr_omega/dependencies/da3_giant_v1}"
DA3_ROOT="${DA3_ROOT:-${OWNER_ROOT%/}/fvtr_omega/dependencies/v1/DA3}"
RUN_NAME="measure_paper_matrix_${CAMPAIGN_ID}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_ARGS=()
if [[ "${INSTALL_EVAL_DEPS:-1}" == 1 ]]; then
  CHECK_ARGS+=(--install-missing)
fi
CHECK_JOB="dependencies-$(date +%s)-$$"
CHECK_REL="attempts/${MATRIX_ATTEMPT_ID}/logs/node${NODE_RANK}/${CHECK_JOB}"
"${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices 8 \
  --directory "/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}/node${NODE_RANK}/${CHECK_JOB}" \
  --root "${OWNER_ROOT%/}/fvtr_omega/runs/${RUN_NAME}/${CHECK_REL}" \
  --root "${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}/${CHECK_REL}" \
  --max-runtime-seconds 1800 -- \
  "${PYTHON_BIN}" "${PROJECT}/scripts/check_paper_dependencies.py" --require-npu \
    --output "/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}/node${NODE_RANK}/${CHECK_JOB}/dependency_report.json" \
    "${CHECK_ARGS[@]}"
ARGS=(--campaign "${CAMPAIGN_ID}" --attempt "${MATRIX_ATTEMPT_ID}" --nodes "${NNODES}" --node-rank "${NODE_RANK}"
  --local "/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}/node${NODE_RANK}"
  --cache "${PAPER_CACHE}" --deps "${FVTR_DEPS}" --da3-bundle "${DA3_BUNDLE}" --da3-root "${DA3_ROOT}"
  --owner "${OWNER_ROOT}" --owner-run "${OWNER_ROOT%/}/fvtr_omega/runs/${RUN_NAME}"
  --output-run "${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
  --resume "${RESUME:-1}" --warmup "${MEASURE_WARMUP:-10}" --iterations "${MEASURE_ITERATIONS:-50}"
  --cell-timeout "${CELL_TIMEOUT_SECONDS:-5400}")
exec "${PYTHON_BIN}" "${PROJECT}/scripts/paper_matrix_suite.py" "${ARGS[@]}"
