#!/usr/bin/env bash
# One allocation: frozen 4v warmup -> joint 4v -> joint 8v, with durable handoffs.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
: "${CAMPAIGN_ID:?Set the same unique CAMPAIGN_ID on all nodes}"
[[ "${CAMPAIGN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export NNODES="${NNODES:-${VC_WORKER_NUM:-1}}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node launch needs NODE_RANK or VC_TASK_INDEX' >&2; exit 2
fi
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
[[ "${NNODES}" =~ ^[1-9][0-9]*$ && "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ && "${NODE_RANK}" =~ ^[0-9]+$ ]] || exit 2
(( NODE_RANK < NNODES )) || exit 2
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export FVTR_FOUR_INPUT="${FVTR_FOUR_INPUT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_multiframe_v14_visibility_v2}"
export SCANNET_PARENT_CACHE="${SCANNET_PARENT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export SCANNET_PARENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export SCANNET_PARENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export INPUT_WAIT_SECONDS="${INPUT_WAIT_SECONDS:-21600}" INPUT_WORKERS="${INPUT_WORKERS:-2}"
START_PHASE="${START_PHASE:-warm4}"; START_STAGE="${START_STAGE:-pilot}"
FIRST_RESUME="${RESUME:-0}"; AUTO_MEASURE="${AUTO_MEASURE:-1}"
TASK_MODE="${TASK_MODE:-train}"
[[ "${START_PHASE}" == warm4 || "${START_PHASE}" == joint4 || "${START_PHASE}" == joint8 ]] || exit 2
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == review || "${START_STAGE}" == measure ]] || exit 2
[[ "${FIRST_RESUME}" == 0 || "${FIRST_RESUME}" == 1 ]] || exit 2
[[ "${AUTO_MEASURE}" == 0 || "${AUTO_MEASURE}" == 1 ]] || exit 2
[[ "${TASK_MODE}" == train || "${TASK_MODE}" == capacity || "${TASK_MODE}" == prepare ]] || exit 2
if [[ "${START_STAGE}" == measure && ( "${START_PHASE}" == warm4 || "${AUTO_MEASURE}" != 1 || "${TASK_MODE}" != train ) ]]; then
  echo 'Measurement retry requires joint4/joint8, AUTO_MEASURE=1 and TASK_MODE=train.' >&2; exit 2
fi
if [[ -n "${RUN_NAME:-}" ]]; then echo 'RUN_NAME is derived per phase; use CAMPAIGN_ID and START_PHASE.' >&2; exit 2; fi
unset EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD MVS_PREPARE SCANNET_PREPARE RECOVERY_PROBE_PREPARE
cpu() {
  local directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/suite-${BASHPID}-${RANDOM}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices "${NPROC_PER_NODE}" \
    --directory "${directory}" --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/$(basename "${directory}")" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/$(basename "${directory}")" \
    -- "${PYTHON_BIN}" "$@"
}
gate() {
  cpu "${PROJECT}/scripts/check_longrun_gate.py" --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --step "$1" --started "$2" --world "$((NNODES*NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/gate-$1.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}"
}
complete() {
  local args=(); [[ "${1:-}" != measurement ]] || args+=(--measurement)
  cpu "${PROJECT}/scripts/check_run_completion.py" "${args[@]}" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --world "$((NNODES*NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/complete.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}/completion" --timeout "${INPUT_WAIT_SECONDS}"
}
active=0
for phase in warm4 joint4 joint8; do
  if [[ "${active}" == 0 && "${phase}" != "${START_PHASE}" ]]; then continue; fi
  if [[ "${active}" == 0 ]]; then stage="${START_STAGE}"; resume="${FIRST_RESUME}"; else stage=pilot; resume=0; fi
  active=1
  export RUN_NAME="scannetpp_quality_v16_${phase}_${CAMPAIGN_ID}"
  export FVTR_RUN_DIR="${QUALITY_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
  export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}" FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
  export MULTIFRAME_CONFIG_TEMPLATE="${PROJECT}/configs/scannetpp_quality_v16_${phase}.yaml"
  export CONFIG="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/quality.yaml"
  export SCANNET_MULTIFRAME_PREPARE=1
  unset MULTIFRAME_ANCHOR_LOCAL MULTIFRAME_ANCHOR_URL MULTIFRAME_ANCHOR_MIRROR_URL
  input_name=scannetpp_multiframe_v14_visibility_v2
  export FVTR_EXPERIMENT="${FVTR_FOUR_INPUT}"
  if [[ "${phase}" == joint8 ]]; then
    input_name=scannetpp_quality_v16_8v
    export FVTR_EXPERIMENT="${EIGHT_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_quality_v16_8v}"
    export MULTIFRAME_ANCHOR_LOCAL="${FVTR_FOUR_INPUT}"
    export MULTIFRAME_ANCHOR_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_multiframe_v14_visibility_v2"
    export MULTIFRAME_ANCHOR_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_multiframe_v14_visibility_v2"
  fi
  export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/${input_name}"
  export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/${input_name}"
  export INPUT_ATTEMPT_ID="${CAMPAIGN_ID}_${phase}_${INPUT_ATTEMPT_SUFFIX:-01}"
  mkdir -p "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}"
  # Pure preparation is independent of the not-yet-trained previous stage.
  if [[ "${TASK_MODE}" == prepare ]]; then
    anchor_args=()
    if [[ -n "${MULTIFRAME_ANCHOR_LOCAL:-}" ]]; then
      anchor_args+=(--anchor-local "${MULTIFRAME_ANCHOR_LOCAL}" --anchor-root "${MULTIFRAME_ANCHOR_URL}" --anchor-root "${MULTIFRAME_ANCHOR_MIRROR_URL}")
    fi
    cpu "${PROJECT}/scripts/prepare_multiframe_inputs.py" \
      --root "${EXPERIMENT_URL}" --root "${EXPERIMENT_MIRROR_URL}" --local "${FVTR_EXPERIMENT}" \
      --parent-local "${SCANNET_PARENT_CACHE}" --parent-root "${SCANNET_PARENT_URL}" --parent-root "${SCANNET_PARENT_MIRROR_URL}" \
      --nodes "${NNODES}" --node-rank "${NODE_RANK}" --attempt-id "${INPUT_ATTEMPT_ID}" \
      --workers "${INPUT_WORKERS}" --timeout "${INPUT_WAIT_SECONDS}" \
      --config-template "${MULTIFRAME_CONFIG_TEMPLATE}" --config-output "${CONFIG}" "${anchor_args[@]}"
    exit 0
  fi
  pin_args=()
  case "${phase}" in
    warm4)
      parent="scannetpp_multiframe_v14_multiframe_20261105_02"; steps=200
      pin_args+=(--expected-sha256 4238818e0ae49e100b17836570a3839c23873b513e8b1a58df7fc005727a70ec --expected-step 1000)
      unset FULL_INIT_MIRROR_ROOT ;;
    joint4)
      parent="scannetpp_quality_v16_warm4_${CAMPAIGN_ID}"; steps=1800
      pin_args+=(--expected-step 200)
      export FULL_INIT_MIRROR_ROOT="${PARENT_OUTPUT_URL:-${OUTPUT_URL%/}}/fvtr_omega/${parent}" ;;
    joint8)
      parent="scannetpp_quality_v16_joint4_${CAMPAIGN_ID}"; steps=2000
      pin_args+=(--expected-step 1800)
      export FULL_INIT_MIRROR_ROOT="${PARENT_OUTPUT_URL:-${OUTPUT_URL%/}}/fvtr_omega/${parent}" ;;
  esac
  export FULL_INIT_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${parent}" SOURCE_POINTER=final
  pin_args+=(--root "${FULL_INIT_SOURCE_ROOT}")
  [[ -z "${FULL_INIT_MIRROR_ROOT:-}" ]] || pin_args+=(--root "${FULL_INIT_MIRROR_ROOT}")
  pin="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/parent.json"
  cpu "${PROJECT}/scripts/quality_stage.py" pin "${pin_args[@]}" --output "${pin}"
  SOURCE_SHA256=$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "${pin}")
  export SOURCE_SHA256
  export QUALITY_PARENT_SHA256="${SOURCE_SHA256}"
  if [[ "${TASK_MODE}" != train ]]; then
    RESUME=0 TASK_MODE="${TASK_MODE}" bash "${SCRIPT_DIR}/train_baseline.sh"
    exit 0
  fi
  if [[ "${stage}" == pilot ]]; then
    started=$(date +%s)
    RESUME="${resume}" STOP_AFTER=64 TASK_MODE=train bash "${SCRIPT_DIR}/train_baseline.sh"
    gate 64 "${started}"
  fi
  if [[ "${stage}" == pilot || "${stage}" == train ]]; then
    cpu "${PROJECT}/scripts/check_longrun_approval.py" --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}" \
      --run-root "${FVTR_MIRROR_OUTPUT}" --nodes "${NNODES}" --world "$((NNODES*NPROC_PER_NODE))" --step 64
    started=$(date +%s)
    RESUME=1 STOP_AFTER=0 TASK_MODE=train bash "${SCRIPT_DIR}/train_baseline.sh"
    gate "${steps}" "${started}"
  fi
  if [[ "${stage}" == measure ]]; then
    cpu "${PROJECT}/scripts/quality_stage.py" reviewed-parent \
      --root "${FVTR_MIRROR_OUTPUT}" --root "${FVTR_CURRENT_OUTPUT}" --expected-step "${steps}" \
      --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/measurement-parent.json"
  else
    complete
    cpu "${PROJECT}/scripts/quality_stage.py" review --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
      --output "${FVTR_RUN_DIR}/review" --node-rank "${NODE_RANK}" --timeout "${INPUT_WAIT_SECONDS}" \
      --attempt-id "${INPUT_ATTEMPT_ID}_${REVIEW_ATTEMPT_SUFFIX:-01}"
  fi
  if [[ "${AUTO_MEASURE}" == 1 && "${phase}" != warm4 ]]; then
    SOURCE_RUN_NAME="${RUN_NAME}" QUALITY_PHASE="${phase}" MEASURE_ID="${MEASURE_ATTEMPT_ID:-${CAMPAIGN_ID}}" \
      bash "${SCRIPT_DIR}/measure_quality_v16.sh"
  fi
  echo "Quality phase complete: ${phase}; ${FVTR_MIRROR_OUTPUT}/review/report.html"
  unset PARENT_OUTPUT_URL
done
summary_args=()
if [[ "${AUTO_MEASURE}" == 1 ]]; then summary_args+=(--measurement-id "${MEASURE_ATTEMPT_ID:-${CAMPAIGN_ID}}"); fi
cpu "${PROJECT}/scripts/quality_stage.py" campaign \
  --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
  --run-base "${OWNER_ROOT}/fvtr_omega/runs" --run-base "${OUTPUT_URL%/}/fvtr_omega" \
  --campaign-id "${CAMPAIGN_ID}" --attempt-id "${INPUT_ATTEMPT_ID}_${REVIEW_ATTEMPT_SUFFIX:-01}" \
  --output "${FVTR_RUN_DIR}/review/campaign" --node-rank "${NODE_RANK}" --timeout "${INPUT_WAIT_SECONDS}" "${summary_args[@]}"
echo 'Quality campaign complete: 4v warmup200 + joint1800, then 8v joint2000.'
