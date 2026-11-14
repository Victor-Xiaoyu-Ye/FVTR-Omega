#!/usr/bin/env bash
# Matched module retraining: every node executes the same selected sequence.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}" PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ -n "${FVTR_SHARED_OUTPUT_ROOT:-}" ]]; then
  [[ "${FVTR_SHARED_OUTPUT_ROOT}" == obs://* ]] || { echo 'FVTR_SHARED_OUTPUT_ROOT must be an explicit shared OBS URI' >&2; exit 2; }
  export OUTPUT_URL="${FVTR_SHARED_OUTPUT_ROOT}"
fi
: "${SUITE_ID:?Set one new SUITE_ID on all eight nodes}" "${OUTPUT_URL:?}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-8}}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:?Platform node rank is required}}"
[[ "${NNODES}" == 8 && "${NPROC_PER_NODE}" == 8 && "${NODE_RANK}" =~ ^[0-7]$ ]] || {
  echo 'Matched module ablation requires eight nodes with eight devices each' >&2; exit 2;
}
hosts="${VC_WORKER_HOSTS:-}"
export MASTER_ADDR="${MASTER_ADDR:-${hosts%%,*}}" MASTER_PORT="${MASTER_PORT:-29860}"
: "${MASTER_ADDR:?A common master host is required}"
export ABLATION_ATTEMPT_ID="${ABLATION_ATTEMPT_ID:-${SUITE_ID}_${MASTER_ADDR}}"
[[ "${SUITE_ID}" =~ ^[a-zA-Z0-9_-]+$ && "${ABLATION_ATTEMPT_ID}" =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export FVTR_DEPS="${FVTR_DEPS:-/cache/yexiaoyu/fvtr_omega/dependencies/v1}"
export ABLATION_CACHE="${ABLATION_CACHE:-/cache/yexiaoyu/fvtr_omega/ablation-v19-cache}"
export ABLATION_RUN_BASE="${ABLATION_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}"
export FVTR_CPU_STAGE_TIMEOUT_SECONDS="${FVTR_CPU_STAGE_TIMEOUT_SECONDS:-7200}"
export MAIN16_SYNC_TIMEOUT_SECONDS="${MAIN16_SYNC_TIMEOUT_SECONDS:-1800}"
export HOLD_NPU_MEMORY=1
ABLATION_PLAN="${ABLATION_PLAN:-core}"
[[ "${ABLATION_PLAN}" == core || "${ABLATION_PLAN}" == full ]] || exit 2
phases=(no_spatial_recovery no_query_context)
[[ "${ABLATION_PLAN}" != full ]] || phases+=(no_scene_context)
START_PHASE="${START_PHASE:-${phases[0]}}" END_PHASE="${END_PHASE:-${phases[-1]}}"
START_STAGE="${START_STAGE:-pilot}" RESUME="${RESUME:-0}"
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == measure ]] || exit 2
[[ "${RESUME}" == 0 || "${RESUME}" == 1 ]] || exit 2
[[ "${START_STAGE}" != train || "${RESUME}" == 1 ]] || {
  echo 'START_STAGE=train requires RESUME=1 and an accepted 64-step pilot' >&2; exit 2;
}
first=-1; last=-1
for i in "${!phases[@]}"; do
  [[ "${phases[$i]}" != "${START_PHASE}" ]] || first=$i
  [[ "${phases[$i]}" != "${END_PHASE}" ]] || last=$i
done
(( first >= 0 && last >= first )) || { echo 'Invalid START_PHASE/END_PHASE interval' >&2; exit 2; }
for ((i=first; i<=last; i++)); do
  stage=pilot; resume=0
  if (( i == first )); then stage="${START_STAGE}"; resume="${RESUME}"; fi
  echo "Module ablation: mode=${phases[$i]} stage=${stage} world=64; shared joint4 parent, fresh optimizer per arm"
  ABLATION_MODE="${phases[$i]}" START_STAGE="${stage}" RESUME="${resume}" \
    bash "${SCRIPT_DIR}/ablation_v19_phase.sh"
done
echo "Requested ablation phases completed; runs: ${OWNER_ROOT}/fvtr_omega/runs/scannetpp_ablation_v19_<mode>_${SUITE_ID}"
