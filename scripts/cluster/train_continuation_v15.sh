#!/usr/bin/env bash
# Independent no-skip continuation control; same v12 parent/budget as the completed v13 arms.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
: "${CAMPAIGN_ID:?Set the same unique CAMPAIGN_ID on every node}"
[[ "${CAMPAIGN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node launch requires NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
[[ "${NNODES}" =~ ^[1-9][0-9]*$ && "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ && "${NODE_RANK}" =~ ^[0-9]+$ ]] || exit 2
(( NODE_RANK < NNODES )) || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="${RUN_NAME:-scannetpp_continuation_v15_${CAMPAIGN_ID}}"
[[ "${RUN_NAME}" =~ ^scannetpp_continuation_v15_[a-zA-Z0-9_-]+$ ]] || exit 2
export FVTR_RUN_DIR="${FVTR_RUN_DIR:-/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
export FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
export FVTR_EXPERIMENT="${CONTINUATION_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
# Reuse a published snapshot only; missing inputs must not trigger a full audit.
export RECOVERY_PROBE_PREPARE=1
export INPUT_WAIT_SECONDS="${INPUT_WAIT_SECONDS:-21600}"
export FULL_INIT_SOURCE_ROOT="${FULL_INIT_SOURCE_ROOT:-${OWNER_ROOT}/fvtr_omega/runs/scannetpp_detail_v12_control_detail_20261102_01}"
export SOURCE_SHA256=a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc
export SOURCE_POINTER=final
export CONFIG="${PROJECT}/configs/scannetpp_continuation_v15.yaml"
export TASK_MODE="${TASK_MODE:-train}"
unset EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE SCANNET_PREPARE SCANNET_MULTIFRAME_PREPARE
START_STAGE="${START_STAGE:-pilot}"
AUTO_COMPARE="${AUTO_COMPARE:-1}"
AUTO_CONTINUE="${AUTO_CONTINUE:-1}"
AUTO_MEASURE="${AUTO_MEASURE:-1}"
[[ "${AUTO_COMPARE}" == 0 || "${AUTO_COMPARE}" == 1 ]] || exit 2
[[ "${AUTO_MEASURE}" == 0 || "${AUTO_MEASURE}" == 1 ]] || exit 2
[[ "${AUTO_CONTINUE}" == 0 || "${AUTO_CONTINUE}" == 1 ]] || exit 2
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == review || "${START_STAGE}" == measure || "${START_STAGE}" == compare ]] || exit 2
if [[ -n "${TRAIN_OUTPUT_ROOT:-}" ]]; then
  [[ "${START_STAGE}" == review || "${START_STAGE}" == measure || "${START_STAGE}" == compare ]] || exit 2
  export FVTR_CURRENT_OUTPUT="${TRAIN_OUTPUT_ROOT%/}/${RUN_NAME}"
fi
if [[ "${TASK_MODE}" == prepare ]]; then
  RESUME=0 bash "${SCRIPT_DIR}/train_baseline.sh"
  exit 0
fi
[[ "${TASK_MODE}" == train ]] || exit 2
quality_exit=0
if [[ "${START_STAGE}" != measure && "${START_STAGE}" != compare ]]; then
  gate() {
    local step=$1 started=$2
    local attempt="gate-${CAMPAIGN_ID}-${step}-$(date +%s)-${BASHPID}"
    local directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/${attempt}"
    "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
      --devices "${NPROC_PER_NODE}" --directory "${directory}" \
      --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/${attempt}" \
      --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/${attempt}" \
      -- "${PYTHON_BIN}" "${PROJECT}/scripts/check_longrun_gate.py" \
      --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
      --step "${step}" --world "$((NNODES * NPROC_PER_NODE))" --started "${started}" \
      --output "${directory}/gate.json" --node-rank "${NODE_RANK}" --nodes "${NNODES}" \
      --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}"
  }
  if [[ "${START_STAGE}" == pilot ]]; then
    started=$(date +%s)
    RESUME="${RESUME:-0}" STOP_AFTER=64 bash "${SCRIPT_DIR}/train_baseline.sh"
    gate 64 "${started}"
    if [[ "${AUTO_CONTINUE}" == 0 ]]; then
      echo 'No-skip continuation pilot passed; fixed step0/64 previews are published. Resume with START_STAGE=train.'
      exit 0
    fi
  fi
  quality_exit=0
  if [[ "${START_STAGE}" != review ]]; then
    directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/pilot-approval-$(date +%s)-${BASHPID}"
    "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
      --devices "${NPROC_PER_NODE}" --directory "${directory}" \
      -- "${PYTHON_BIN}" "${PROJECT}/scripts/check_longrun_approval.py" \
      --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}" \
      --run-root "${FVTR_MIRROR_OUTPUT}" --nodes "${NNODES}" \
      --world "$((NNODES * NPROC_PER_NODE))" --step 64
    started=$(date +%s)
    RESUME=1 STOP_AFTER=0 bash "${SCRIPT_DIR}/train_baseline.sh"
    # Any gate failure preserves the final artifacts but blocks automatic measurement.
    gate 1000 "${started}" || quality_exit=$?
  fi
  attempt="completion-$(date +%s)-${BASHPID}"
  directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/${attempt}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
    --devices "${NPROC_PER_NODE}" --directory "${directory}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/${attempt}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/${attempt}" \
    -- "${PYTHON_BIN}" "${PROJECT}/scripts/check_run_completion.py" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --world "$((NNODES * NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --output "${directory}/complete.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}/completion" \
    --timeout "${INPUT_WAIT_SECONDS}"

  echo "ScanNet++ run complete: ${FVTR_MIRROR_OUTPUT}/review/report.html"
fi
export LATE_RUN_NAME=scannetpp_recovery_v13_late_recovery_20261103_01
export PYRAMID_RUN_NAME=scannetpp_recovery_v13_pyramid_recovery_20261103_01
measurement_id() {
  case "$1" in
    no_skip) printf '%s' "${NO_SKIP_MEASURE_ID:-${MEASURE_ID:-${CAMPAIGN_ID}}}" ;;
    late) printf '%s' "${LATE_MEASURE_ID:-${MEASURE_ID:-${CAMPAIGN_ID}}}" ;;
    pyramid) printf '%s' "${PYRAMID_MEASURE_ID:-${MEASURE_ID:-${CAMPAIGN_ID}}}" ;;
  esac
}
if [[ "${AUTO_MEASURE}" == 1 && "${quality_exit}" == 0 && "${START_STAGE}" != compare ]]; then
  started=0
  case "${START_MEASURE_ARM:-no_skip}" in no_skip|late|pyramid) ;; *) exit 2 ;; esac
  for arm in no_skip late pyramid; do
    if [[ "${started}" == 0 && "${arm}" != "${START_MEASURE_ARM:-no_skip}" ]]; then continue; fi
    started=1
    measure_id=$(measurement_id "${arm}")
    case "${arm}" in
      no_skip) source_run="${RUN_NAME}" ;;
      late) source_run="${LATE_RUN_NAME}" ;;
      pyramid) source_run="${PYRAMID_RUN_NAME}" ;;
    esac
    SOURCE_RUN_NAME="${source_run}" MEASURE_ARM="${arm}" MEASURE_ID="${measure_id}" \
      bash "${SCRIPT_DIR}/measure_continuation_v15.sh"
    measured="measure_continuation_v15_${arm}_${measure_id}"
    directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/measure-${arm}-completion-$(date +%s)-${BASHPID}"
    "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
      --devices "${NPROC_PER_NODE}" --directory "${directory}" \
      --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/measure-${arm}-completion" \
      --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/measure-${arm}-completion" \
      -- "${PYTHON_BIN}" "${PROJECT}/scripts/check_run_completion.py" --measurement \
      --root "${OUTPUT_URL%/}/fvtr_omega/${measured}" --root "${OWNER_ROOT}/fvtr_omega/runs/${measured}" \
      --world "$((NNODES * NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
      --output "${directory}/complete.json" \
      --exchange-root "${OWNER_ROOT}/fvtr_omega/runs/${measured}/launcher/completion" \
      --timeout "${INPUT_WAIT_SECONDS}"
  done
fi
if [[ "${AUTO_COMPARE}" == 1 && "${quality_exit}" == 0 ]]; then
  args=()
  for arm in no_skip late pyramid; do
    case "${arm}" in
      no_skip) source_run="${RUN_NAME}" ;;
      late) source_run="${LATE_RUN_NAME}" ;;
      pyramid) source_run="${PYRAMID_RUN_NAME}" ;;
    esac
    args+=(--arm "${arm}=${OWNER_ROOT}/fvtr_omega/runs/${source_run}")
    if [[ "${arm}" == no_skip ]]; then
      args+=(--arm "${arm}=${FVTR_CURRENT_OUTPUT}")
    else
      args+=(--arm "${arm}=${OUTPUT_URL%/}/fvtr_omega/${source_run}")
    fi
    if [[ "${AUTO_MEASURE}" == 1 ]]; then
      measured="measure_continuation_v15_${arm}_$(measurement_id "${arm}")"
      args+=(--measurement "${arm}=${OWNER_ROOT}/fvtr_omega/runs/${measured}")
      args+=(--measurement "${arm}=${OUTPUT_URL%/}/fvtr_omega/${measured}")
    fi
  done
  directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/comparison-$(date +%s)-${BASHPID}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
    --devices "${NPROC_PER_NODE}" --directory "${directory}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/comparison" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/comparison" \
    -- "${PYTHON_BIN}" "${PROJECT}/scripts/compare_continuation_v15.py" "${args[@]}" \
    --output "${FVTR_RUN_DIR}/comparison" --node-rank "${NODE_RANK}" \
    --attempt-id "${COMPARISON_ATTEMPT_ID:-${CAMPAIGN_ID}}" \
    --publish-root "${FVTR_CURRENT_OUTPUT}/comparison" --publish-root "${FVTR_MIRROR_OUTPUT}/comparison" \
    --timeout "${INPUT_WAIT_SECONDS}"
fi
# Without the comparison stage, still produce the control's own GT/cloud review.
if [[ "${AUTO_COMPARE}" == 0 || "${quality_exit}" != 0 ]]; then
  if [[ "${NODE_RANK}" == 0 ]]; then
    directory="${FVTR_RUN_DIR}/launcher/node0/report-$(date +%s)-${BASHPID}"
    "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
      --devices "${NPROC_PER_NODE}" --directory "${directory}" \
      --root "${FVTR_CURRENT_OUTPUT}/launcher/node0/visualization" \
      --root "${FVTR_MIRROR_OUTPUT}/launcher/node0/visualization" \
      -- "${PYTHON_BIN}" "${PROJECT}/scripts/build_scannet_report.py" \
      --run-root "${FVTR_MIRROR_OUTPUT}" --run-root "${FVTR_CURRENT_OUTPUT}" \
      --output "${FVTR_RUN_DIR}/review" \
      --publish-root "${FVTR_CURRENT_OUTPUT}/review" --publish-root "${FVTR_MIRROR_OUTPUT}/review"
  fi
fi
exit "${quality_exit}"
