#!/usr/bin/env bash
# One additional allocation; all nodes execute this same entry, never on main16 nodes.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}" PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
: "${SUITE_ID:?Set one new SUITE_ID on all three nodes}" "${OUTPUT_URL:?}"
[[ "${SUITE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export NNODES="${NNODES:-${VC_WORKER_NUM:-3}}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:?Platform node rank is required}}"
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export FVTR_DEPS="${FVTR_DEPS:-/cache/yexiaoyu/fvtr_omega/dependencies/v1}"
export PAPER_INPUT_CACHE="${PAPER_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/paper-inputs/v18}"
export PAPER_RUN_BASE="${PAPER_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}"
export PAPER_SEEDS="${PAPER_SEEDS:-1}"
export PAPER_PLAN="${PAPER_PLAN:-full}"
export PAPER_REUSE_POOL4="${PAPER_REUSE_POOL4:-0}"
[[ "${PAPER_REUSE_POOL4}" == 0 || "${PAPER_REUSE_POOL4}" == 1 ]] || exit 2
export MEASURE_ATTEMPT_ID="${MEASURE_ATTEMPT_ID:-${SUITE_ID}}"
[[ "${MEASURE_ATTEMPT_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "${PAPER_SEEDS}" == 1 || "${PAPER_SEEDS}" == 2 ]] || exit 2
hosts="${VC_WORKER_HOSTS:-}"
export MASTER_ADDR="${MASTER_ADDR:-${hosts%%,*}}"
: "${MASTER_ADDR:?A common master host is required}"
export PAPER_ATTEMPT_ID="${PAPER_ATTEMPT_ID:-${SUITE_ID}_${MASTER_ADDR}}"
[[ "${PAPER_ATTEMPT_ID}" =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 2
plan=$("${PYTHON_BIN}" "${PROJECT}/scripts/paper_suite.py" plan --seeds "${PAPER_SEEDS}" --plan "${PAPER_PLAN}")
mapfile -t phases <<< "${plan//$'\r'/}"
START_PHASE="${START_PHASE:-${phases[0]}}"
END_PHASE="${END_PHASE:-${phases[-1]}}"
[[ " ${phases[*]} " == *" ${END_PHASE} "* ]] || { echo 'Unknown END_PHASE' >&2; exit 2; }
first=-1; last=-1
for i in "${!phases[@]}"; do
  [[ "${phases[$i]}" != "${START_PHASE}" ]] || first=$i
  [[ "${phases[$i]}" != "${END_PHASE}" ]] || last=$i
done
(( first >= 0 && last >= first )) || { echo 'Invalid START_PHASE/END_PHASE interval' >&2; exit 2; }
if [[ "${PAPER_REUSE_POOL4}" == 1 ]]; then
  [[ "${PAPER_PLAN}" == controls_followup && "${PAPER_SEEDS}" == 1 &&
     "${SUITE_ID}" == paper_20261111_02 && "${START_PHASE}" != control_dino_pool4_s3407 ]] || {
    echo 'Reviewed pool4 reuse requires its original suite, single-seed followup, and a later phase' >&2; exit 2;
  }
fi
START_STAGE="${START_STAGE:-pilot}"
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == measure ]] || exit 2
RESUME="${RESUME:-0}"
if [[ "${PAPER_PLAN}" == controls_followup ]]; then
  [[ "${NNODES}" == 3 && "${NPROC_PER_NODE}" == 8 ]] || {
    echo 'Matched DINO evidence requires NNODES=3 NPROC_PER_NODE=8' >&2; exit 2;
  }
  echo "Reusing pinned completed measurement evidence; include_pool4=${PAPER_REUSE_POOL4}"
  PAPER_PHASE=reuse_dino bash "${SCRIPT_DIR}/paper_v18_phase.sh"
fi
found=0
for phase in "${phases[@]}"; do
  if [[ "${found}" == 0 ]]; then
    [[ "${phase}" == "${START_PHASE}" ]] || continue
    found=1
    stage="${START_STAGE}"; resume="${RESUME}"
  else
    stage=pilot; resume=0
  fi
  echo "Paper suite phase=${phase}; stage=${stage}; world=$((NNODES*NPROC_PER_NODE))"
  PAPER_PHASE="${phase}" START_STAGE="${stage}" RESUME="${resume}" \
    bash "${SCRIPT_DIR}/paper_v18_phase.sh"
  [[ "${phase}" != "${END_PHASE}" ]] || break
done
[[ "${found}" == 1 ]] || { echo 'Unknown START_PHASE' >&2; exit 2; }
echo "Requested paper phases finished; owner report: ${OWNER_ROOT}/fvtr_omega/runs/paper_suite_v18_${SUITE_ID}/report/${MEASURE_ATTEMPT_ID}/report.html"
