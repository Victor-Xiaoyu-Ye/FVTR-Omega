#!/usr/bin/env bash
# Sequential full-allocation experiments; each stage retains its automatic gates.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
: "${SUITE_ID:?Set the same unique SUITE_ID on all nodes}"
[[ "${SUITE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid SUITE_ID' >&2; exit 2; }
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node suite requires NODE_RANK or VC_TASK_INDEX on every node' >&2; exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
[[ "${NNODES}" =~ ^[1-9][0-9]*$ && "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ && "${NODE_RANK}" =~ ^[0-9]+$ ]] || exit 2
(( NODE_RANK < NNODES )) || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
SUITE_RUN_BASE="${SUITE_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}"
SUITE_START_ARM="${SUITE_START_ARM:-control}"
SUITE_START_STAGE="${SUITE_START_STAGE:-pilot}"
SUITE_RESUME="${SUITE_RESUME:-0}"
case "${SUITE_START_ARM}" in control|loss|skip|combined) ;; *) echo 'Invalid SUITE_START_ARM' >&2; exit 2 ;; esac
case "${SUITE_START_STAGE}" in pilot|train|review|verify) ;; *) echo 'Invalid SUITE_START_STAGE' >&2; exit 2 ;; esac
[[ "${SUITE_RESUME}" == 0 || "${SUITE_RESUME}" == 1 ]] || exit 2
started=0
for member in control loss skip combined; do
  if [[ "${started}" == 0 && "${member}" != "${SUITE_START_ARM}" ]]; then continue; fi
  if [[ "${started}" == 0 ]]; then
    stage="${SUITE_START_STAGE}"
    resume="${SUITE_RESUME}"
    started=1
  else
    stage=pilot
    resume=0
  fi
  run="scannetpp_detail_v12_${member}_${SUITE_ID}"
  entry=train_detail_v12.sh
  campaign="${SUITE_ID}_${member}"
  local_run="${SUITE_RUN_BASE%/}/${run}"
  current="${OUTPUT_URL%/}/fvtr_omega/${run}"
  mirror="${OWNER_ROOT}/fvtr_omega/runs/${run}"
  printf 'Suite %s: arm=%s run=%s start=%s; every experiment uses %sx%s devices\n' \
    "${SUITE_ID}" "${member}" "${run}" "${stage}" "${NNODES}" "${NPROC_PER_NODE}"
  if [[ "${stage}" != verify ]]; then
    RUN_NAME="${run}" CAMPAIGN_ID="${campaign}" DETAIL_ARM="${member}" \
      FVTR_RUN_DIR="${local_run}" AUTO_CONTINUE=1 START_STAGE="${stage}" RESUME="${resume}" \
      bash "${SCRIPT_DIR}/${entry}"
  fi
  # A final.json also exists after a pilot. Require all ranks to reach the
  # configured total steps and both destinations to finish publication.
  attempt="completion-$(date -u +%Y%m%dT%H%M%S)-${BASHPID}"
  relative="launcher/node${NODE_RANK}/${attempt}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
    --devices "${NPROC_PER_NODE}" --directory "${local_run}/${relative}" \
    --root "${current}/${relative}" --root "${mirror}/${relative}" \
    -- "${PYTHON_BIN}" "${PROJECT}/scripts/check_run_completion.py" \
    --root "${current}" --root "${mirror}" --world "$((NNODES * NPROC_PER_NODE))" \
    --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --output "${local_run}/${relative}/complete.json" \
    --exchange-root "${mirror}/launcher/suite/${SUITE_ID}/completion" \
    --timeout "${SUITE_WAIT_SECONDS:-1800}"
done
if [[ "${NODE_RANK}" == 0 ]]; then
  comparison="${SUITE_RUN_BASE%/}/detail_v12_${SUITE_ID}/comparison"
  comparison_args=()
  for member in control loss skip combined; do
    run="scannetpp_detail_v12_${member}_${SUITE_ID}"
    comparison_args+=(--arm "${member}=${OWNER_ROOT}/fvtr_omega/runs/${run}")
    comparison_args+=(--arm "${member}=${OUTPUT_URL%/}/fvtr_omega/${run}")
  done
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
    --devices "${NPROC_PER_NODE}" --directory "${comparison}/launcher" \
    -- "${PYTHON_BIN}" "${PROJECT}/scripts/compare_detail_v12.py" \
    "${comparison_args[@]}" --output "${comparison}/report" \
    --publish-root "${OWNER_ROOT}/fvtr_omega/suites/detail_v12_${SUITE_ID}" \
    --publish-root "${OUTPUT_URL%/}/fvtr_omega/suites/detail_v12_${SUITE_ID}"
fi
printf 'Suite %s completed: all selected experiments finished and double-published.\n' "${SUITE_ID}"
