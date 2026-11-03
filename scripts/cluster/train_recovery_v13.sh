#!/usr/bin/env bash
# One controlled recovery ablation. All arms initialize from the same v12 control final1000.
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
RECOVERY_ARM="${RECOVERY_ARM:-late}"
case "${RECOVERY_ARM}" in late|pyramid) ;; *) echo "Invalid RECOVERY_ARM" >&2; exit 2 ;; esac
export RUN_NAME="${RUN_NAME:-scannetpp_recovery_v13_${RECOVERY_ARM}_${CAMPAIGN_ID}}"
[[ "${RUN_NAME}" =~ ^scannetpp_recovery_v13_[a-zA-Z0-9_-]+$ ]] || exit 2
export FVTR_RUN_DIR="${FVTR_RUN_DIR:-/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
export FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export SCANNET_SOURCE_ROOT="${SCANNET_SOURCE_ROOT:-${OWNER_ROOT}/dataset/wai_dataset/scannetppv2}"
export SCANNET_PREPARE=1
export INPUT_ATTEMPT_ID="${INPUT_ATTEMPT_ID:-${CAMPAIGN_ID}}"
export INPUT_WORKERS="${INPUT_WORKERS:-4}"
export INPUT_WAIT_SECONDS="${INPUT_WAIT_SECONDS:-21600}"
export FULL_INIT_SOURCE_ROOT="${FULL_INIT_SOURCE_ROOT:-${OWNER_ROOT}/fvtr_omega/runs/scannetpp_detail_v12_control_detail_20261102_01}"
export SOURCE_SHA256=a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc
export SOURCE_POINTER=final
export CONFIG="${PROJECT}/configs/scannetpp_recovery_v13_${RECOVERY_ARM}.yaml"
export TASK_MODE="${TASK_MODE:-train}"
unset EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE
START_STAGE="${START_STAGE:-pilot}"
AUTO_CONTINUE="${AUTO_CONTINUE:-1}"
[[ "${AUTO_CONTINUE}" == 0 || "${AUTO_CONTINUE}" == 1 ]] || exit 2
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == review ]] || exit 2
if [[ "${TASK_MODE}" == prepare ]]; then
  RESUME=0 bash "${SCRIPT_DIR}/train_baseline.sh"
  exit 0
fi
[[ "${TASK_MODE}" == train ]] || exit 2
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
    echo 'ScanNet++ pilot passed; fixed step0/64 previews are published. Resume with START_STAGE=train.'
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
  # Completion remains independent of this quality gate. A rejected adaptation
  # keeps its final checkpoint and previews for diagnosis, and does not promote.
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
echo "ScanNet++ run complete: ${FVTR_MIRROR_OUTPUT}/review/report.html"
exit "${quality_exit}"
