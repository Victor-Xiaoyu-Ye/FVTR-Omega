#!/usr/bin/env bash
# All long CPU-only jobs on NPU allocations must use this entry.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
RUN_NAME="${RUN_NAME:-cpu_job}"
[[ "${RUN_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required for dual logs}"
NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node CPU work requires NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
ATTEMPT="${CPU_JOB_ATTEMPT:-$(date -u +%Y%m%dT%H%M%S)-${BASHPID}}"
[[ "${ATTEMPT}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
LOG_REL="launcher/node${NODE_RANK}/${ATTEMPT}"
LOCAL="${CPU_JOB_LOG_DIR:-/cache/yexiaoyu/fvtr_omega/cpu-jobs/${RUN_NAME}/${LOG_REL}}"
CURRENT="${CPU_JOB_CURRENT_ROOT:-${OUTPUT_URL%/}/fvtr_omega/cpu-jobs/${RUN_NAME}}"
MIRROR="${CPU_JOB_MIRROR_ROOT:-${OWNER_ROOT}/fvtr_omega/cpu-jobs/${RUN_NAME}}"
if [[ "${1:-}" == -- ]]; then shift; fi
(( $# > 0 )) || { echo 'Pass the CPU command after --' >&2; exit 2; }
exec "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
  --devices "${NPROC_PER_NODE:-8}" --mib "${HOLD_NPU_MIB:-256}" \
  --matrix-size "${HOLD_NPU_MATRIX_SIZE:-4096}" \
  --active-seconds "${HOLD_NPU_ACTIVE_SECONDS:-2}" \
  --period-seconds "${HOLD_NPU_PERIOD_SECONDS:-2}" \
  --directory "${LOCAL}" --root "${CURRENT}/${LOG_REL}" --root "${MIRROR}/${LOG_REL}" -- "$@"
