#!/usr/bin/env bash
# Read existing run metadata/logs; allocated devices stay active during CPU I/O.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
: "${SOURCE_OUTPUT_ROOT:?Set SOURCE_OUTPUT_ROOT to the existing fvtr_omega output prefix}"
: "${SUITE_ID:?Set SUITE_ID to the failed suite}"
[[ "${SUITE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
[[ "${NNODES}" =~ ^[1-9][0-9]*$ && "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ && "${NODE_RANK}" =~ ^[0-9]+$ ]] || exit 2
(( NODE_RANK < NNODES )) || exit 2
ATTEMPT="$(date -u +%Y%m%dT%H%M%S)-${BASHPID}"
DIRECTORY="${DIAGNOSTIC_BASE:-/cache/yexiaoyu/fvtr_omega/diagnostics}/${SUITE_ID}/node${NODE_RANK}/${ATTEMPT}"
printf 'Read-only publication diagnosis: source=%s suite=%s node=%s/%s\n' \
  "${SOURCE_OUTPUT_ROOT}" "${SUITE_ID}" "${NODE_RANK}" "${NNODES}"
# The collector prints its findings to the platform console and writes a local
# report. It never publishes into the failed run or depends on its Publisher.
exec "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
  --devices "${NPROC_PER_NODE}" --directory "${DIRECTORY}/runner" \
  -- "${PYTHON_BIN}" "${PROJECT}/scripts/diagnose_publication.py" \
  --root "${SOURCE_OUTPUT_ROOT}" --suite-id "${SUITE_ID}" \
  --output "${DIRECTORY}/report.json" --backend "${DIAGNOSTIC_BACKEND:-auto}"
