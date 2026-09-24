#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NNODES="${NNODES:-${VC_WORKER_NUM:-3}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node repair requires NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
RUN_NAME="${RUN_NAME:-wai_dl3dv_repair_v1}"
[[ "${RUN_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required for audit dual-write}"
LOCAL="${REPAIR_LOCAL:-/cache/yexiaoyu/fvtr_omega/data-repair/${RUN_NAME}}"
OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
HOLD_NPU_MEMORY="${HOLD_NPU_MEMORY:-1}"
APPLY="${APPLY:-0}"
VERIFY_EXISTING="${VERIFY_EXISTING:-0}"
if [[ "${NNODES}" != 1 ]]; then
  : "${REPAIR_JOB_ID:?Set a new shared REPAIR_JOB_ID for every multi-node attempt}"
fi
for value in "${HOLD_NPU_MEMORY}" "${APPLY}" "${VERIFY_EXISTING}"; do
  [[ "${value}" == 0 || "${value}" == 1 ]] || exit 2
done
HOLDER=""
finish() {
  code=$?
  trap - EXIT
  if [[ -n "${HOLDER}" ]]; then
    kill -TERM "${HOLDER}" 2>/dev/null || true
    deadline=$((SECONDS + 30))
    while kill -0 "${HOLDER}" 2>/dev/null; do
      if (( SECONDS >= deadline )); then kill -KILL "${HOLDER}" 2>/dev/null || true; break; fi
      sleep 1
    done
    wait "${HOLDER}" || code=70
  fi
  exit "${code}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "${HOLD_NPU_MEMORY}" == 1 ]]; then
  HOLD_DIR="${LOCAL}/memory/node${NODE_RANK}-${BASHPID}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/hold_npu_memory.py" --devices "${NPROC_PER_NODE}" \
    --mib "${HOLD_NPU_MIB:-256}" --directory "${HOLD_DIR}" --parent-pid "$$" &
  HOLDER=$!
  deadline=$((SECONDS + 300))
  until [[ -f "${HOLD_DIR}/ready.json" ]]; do
    kill -0 "${HOLDER}" 2>/dev/null || { echo 'NPU holder failed' >&2; exit 70; }
    (( SECONDS < deadline )) || { echo 'NPU holder readiness timed out' >&2; exit 70; }
    sleep 1
  done
fi
ARGS=(--recipe "${PROJECT}/configs/wai_dl3dv_repair.json" --local "${LOCAL}"
  --nodes "${NNODES}" --node-rank "${NODE_RANK}" --workers "${REPAIR_WORKERS:-4}"
  --backend "${REPAIR_BACKEND:-auto}"
  --report-root "${OUTPUT_URL%/}/fvtr_omega/data-repair/${RUN_NAME}"
  --report-root "${OWNER_ROOT}/fvtr_omega/data-repair/${RUN_NAME}")
if [[ "${APPLY}" == 1 ]]; then ARGS+=(--apply); fi
if [[ "${VERIFY_EXISTING}" == 1 ]]; then ARGS+=(--verify-existing); fi
if [[ -n "${REPAIR_SCENE:-}" ]]; then ARGS+=(--scene "${REPAIR_SCENE}"); fi
if [[ "${NNODES}" != 1 ]]; then
  ARGS+=(--job-id "${REPAIR_JOB_ID}"
    --exchange-root "${OWNER_ROOT}/fvtr_omega/data-repair/${RUN_NAME}/exchange"
    --wait-seconds "${REPAIR_WAIT_SECONDS:-86400}")
fi
"${PYTHON_BIN}" "${PROJECT}/scripts/repair_wai_dataset.py" "${ARGS[@]}"
