#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
: "${CAMPAIGN_ID:?Set the same unique CAMPAIGN_ID on every node}"
[[ "${CAMPAIGN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid CAMPAIGN_ID' >&2; exit 2; }
CONTROL="${CONTROL:?Set CONTROL to dino_native, dino_pool4 or fastvit_s4}"
case "${CONTROL}" in dino_native|dino_pool4|fastvit_s4) ;; *) echo 'Invalid CONTROL' >&2; exit 2 ;; esac
export RUN_NAME="${RUN_NAME:-dl3dv_control_${CONTROL}_v1}"
[[ "${RUN_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
# Keep attribution experiments away from the historic v8/v9 outputs.
[[ "${RUN_NAME}" == "dl3dv_control_${CONTROL}_"* ]] || {
  echo "RUN_NAME must start with dl3dv_control_${CONTROL}_" >&2; exit 2;
}
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export FVTR_RUN_DIR="${FVTR_RUN_DIR:-/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
export FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
# Reuse only the fixed data catalog/windows. The exported v8 stage remains
# in this shared input bundle, but no control config loads it. Prepare this
# shared input in one job at a time; ready bundles can subsequently be reused.
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/dl3dv_joint_v9"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/dl3dv_joint_v9}"
export EXPERIMENT_RECIPE="${PROJECT}/configs/dl3dv_joint_v9_inputs.json"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_joint_v9"
export EXPERIMENT_STATUS_URL="${FVTR_MIRROR_OUTPUT}/launcher/input-preparation/${CAMPAIGN_ID}"
export CONFIG="${PROJECT}/configs/dl3dv_control_${CONTROL}.yaml"
export TASK_MODE=train EXPERIMENT_BUILD=1
# Each stage uses a fresh torchrun and full-state resume of one contract.
# Automatic continuation keeps the same checks between stages.
START_STAGE="${START_STAGE:-pilot}"
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == soak || "${START_STAGE}" == train ]] || exit 2
AUTO_CONTINUE="${AUTO_CONTINUE:-0}"
[[ "${AUTO_CONTINUE}" == 0 || "${AUTO_CONTINUE}" == 1 ]] || {
  echo 'AUTO_CONTINUE must be 0 or 1' >&2; exit 2;
}
if [[ "${AUTO_CONTINUE}" == 1 ]]; then
  case "${START_STAGE}" in
    pilot) stages=(pilot soak train) ;;
    soak) stages=(soak train) ;;
    train) stages=(train) ;;
  esac
  for stage in "${stages[@]}"; do
    echo "Automatic continuation: ${RUN_NAME} stage=${stage}"
    AUTO_CONTINUE=0 START_STAGE="${stage}" bash "${SCRIPT_DIR}/train_token_control.sh"
  done
  exit 0
fi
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
  PHASE_STARTED=$(date +%s)
  RESUME="${RESUME:-0}" STOP_AFTER=64 bash "${SCRIPT_DIR}/train_baseline.sh"
  gate 64 "${PHASE_STARTED}"
  echo 'Pilot gate passed at step 64; requested stage finished.'
  exit 0
fi
if [[ "${START_STAGE}" == soak ]]; then
  PHASE_STARTED=$(date +%s)
  RESUME=1 STOP_AFTER=1000 bash "${SCRIPT_DIR}/train_baseline.sh"
  gate 1000 "${PHASE_STARTED}"
  echo 'Full-state resume and soak gate passed at step 1000; requested stage finished.'
  exit 0
else
  # Final-stage continuation requires a completed soak gate of this campaign.
  "${PYTHON_BIN}" "${PROJECT}/scripts/check_longrun_approval.py" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}" \
    --run-root "${FVTR_MIRROR_OUTPUT}" --nodes "${NNODES}" --world "$((NNODES * NPROC_PER_NODE))"
fi
RESUME=1 STOP_AFTER=0 bash "${SCRIPT_DIR}/train_baseline.sh"
