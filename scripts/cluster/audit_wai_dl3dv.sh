#!/usr/bin/env bash
# Audit label contents without modifying the dataset or training inputs.
set -euo pipefail
# Set before any Python/MoXing import, including the CPU-job supervisor.
# Mutable audit summaries must not use the dataset read cache.
export USE_MEMARTS=0
export USE_MEMARTS_PROXY=0
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-3}}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node audit requires NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
export RUN_NAME="${RUN_NAME:-wai_dl3dv_labels_v1}"
: "${AUDIT_JOB_ID:?Set a new shared AUDIT_JOB_ID for every attempt}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required for dual-write}"
[[ "${RUN_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "${AUDIT_JOB_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
LOCAL="${AUDIT_LOCAL:-/cache/yexiaoyu/fvtr_omega/data-audit/${RUN_NAME}}"
CURRENT="${OUTPUT_URL%/}/fvtr_omega/data-audit/${RUN_NAME}"
MIRROR="${OWNER_ROOT}/fvtr_omega/data-audit/${RUN_NAME}"
ARGS=(--recipe "${AUDIT_RECIPE:-${PROJECT}/configs/wai_dl3dv_audit.json}" --local "${LOCAL}"
  --report-root "${CURRENT}" --report-root "${MIRROR}"
  --nodes "${NNODES}" --node-rank "${NODE_RANK}"
  --job-id "${AUDIT_JOB_ID}" --backend "${AUDIT_BACKEND:-auto}")
case "${AUDIT_SCOPE:-pilot}" in
  pilot) ARGS+=(--max-scenes "${AUDIT_MAX_SCENES:-33}");;
  full) ;;
  scene) : "${AUDIT_SCENE:?Set AUDIT_SCENE for scene scope}"
    ARGS+=(--scene "${AUDIT_SCENE}");;
  *) echo 'AUDIT_SCOPE must be pilot, full or scene' >&2; exit 2;;
esac
if [[ "${1:-}" == --inside-cpu-job ]]; then
  "${PYTHON_BIN}" "${PROJECT}/scripts/audit_wai_dataset.py" "${ARGS[@]}" \
    --workers "${AUDIT_WORKERS:-4}"
  exec "${PYTHON_BIN}" "${PROJECT}/scripts/summarize_wai_audit.py" "${ARGS[@]}" \
    --wait-seconds "${AUDIT_WAIT_SECONDS:-7200}"
fi
(( $# == 0 )) || { echo 'Configure this launcher with environment variables' >&2; exit 2; }
# Fail before allocating keepalive if the optional audit decoder is absent.
"${PYTHON_BIN}" -c 'import OpenEXR; assert hasattr(OpenEXR, "File"), "Install requirements-audit.txt"; print("OpenEXR", OpenEXR.__version__)'
export CPU_JOB_LOG_DIR="${LOCAL}/launcher/node${NODE_RANK}/${AUDIT_JOB_ID}-${BASHPID}"
export CPU_JOB_CURRENT_ROOT="${CURRENT}" CPU_JOB_MIRROR_ROOT="${MIRROR}"
exec bash "${SCRIPT_DIR}/run_cpu_job.sh" -- bash "${SCRIPT_DIR}/audit_wai_dl3dv.sh" --inside-cpu-job
