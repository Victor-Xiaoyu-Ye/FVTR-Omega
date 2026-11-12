#!/usr/bin/env bash
# One native16 joint run on the complete8x8 allocation; never resume old world24.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
export CAMPAIGN_ID="${CAMPAIGN_ID:-main16_20261110_01}"
[[ "${CAMPAIGN_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export NNODES="${NNODES:-${VC_WORKER_NUM:-8}}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export FVTR_SCENE_PARALLEL_SIZE=8
if [[ "${NNODES}" != 8 || "${NPROC_PER_NODE}" != 8 ]]; then
  echo 'Main16 requires the entire8-node/64-card allocation, SP8/DP8.' >&2; exit 2
fi
: "${NODE_RANK:=${VC_TASK_INDEX:?Set NODE_RANK or VC_TASK_INDEX on every node}}"
export NODE_RANK
[[ "${NODE_RANK}" =~ ^[0-7]$ ]] || exit 2
[[ "${HOLD_NPU_MEMORY:-1}" == 1 && "${AUTO_MEASURE:-1}" == 1 ]] || {
  echo 'Full-card CPU keepalive and final independent measurement are mandatory.' >&2; exit 2;
}
export HOLD_NPU_MEMORY=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
# Bounds apply to CPU startup only, never to the real training budget.
export FVTR_CPU_STAGE_TIMEOUT_SECONDS="${FVTR_CPU_STAGE_TIMEOUT_SECONDS:-5400}"
export MAIN16_SYNC_TIMEOUT_SECONDS="${MAIN16_SYNC_TIMEOUT_SECONDS:-900}"
export FVTR_PUBLICATION_TIMEOUT_SECONDS="${FVTR_PUBLICATION_TIMEOUT_SECONDS:-300}"
for bound in "${FVTR_CPU_STAGE_TIMEOUT_SECONDS}" "${MAIN16_SYNC_TIMEOUT_SECONDS}" "${FVTR_PUBLICATION_TIMEOUT_SECONDS}"; do
  [[ "${bound}" =~ ^[1-9][0-9]*$ ]] || { echo 'Startup time limits must be positive seconds.' >&2; exit 2; }
done
TASK_MODE="${TASK_MODE:-train}"; START_STAGE="${START_STAGE:-pilot}"; RESUME="${RESUME:-0}"
[[ "${TASK_MODE}" == train || "${TASK_MODE}" == prepare || "${TASK_MODE}" == capacity ]] || exit 2
[[ "${START_STAGE}" == pilot || "${START_STAGE}" == train || "${START_STAGE}" == review || "${START_STAGE}" == measure ]] || exit 2
[[ "${RESUME}" == 0 || "${RESUME}" == 1 ]] || exit 2
if [[ "${START_STAGE}" == train && "${RESUME}" != 1 ]]; then
  echo 'START_STAGE=train requires RESUME=1 and an accepted64-step gate.' >&2; exit 2
fi
if [[ -n "${RUN_NAME:-}" || -n "${STOP_AFTER:-}" || -n "${TRAIN_STEPS:-}" ]]; then
  echo 'Run name and budget are derived; do not override RUN_NAME, STOP_AFTER or TRAIN_STEPS.' >&2; exit 2
fi
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
export RUN_NAME="scannetpp_main16_v17_${CAMPAIGN_ID}"
export FVTR_RUN_DIR="${MAIN16_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
export FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
MAIN16_INPUT_RECOVERY="${MAIN16_INPUT_RECOVERY:-0}"
[[ "${MAIN16_INPUT_RECOVERY}" == 0 || "${MAIN16_INPUT_RECOVERY}" == 1 ]] || exit 2
input_name=scannetpp_main16_v17
if [[ "${MAIN16_INPUT_RECOVERY}" == 1 ]]; then input_name=scannetpp_main16_v17_recovery_v1; fi
export FVTR_EXPERIMENT="${MAIN16_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/${input_name}}"
export FVTR_FOUR_INPUT="${FVTR_FOUR_INPUT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_multiframe_v14_visibility_v2}"
export FVTR_EIGHT_INPUT="${FVTR_EIGHT_INPUT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_quality_v16_8v}"
export SCANNET_PARENT_CACHE="${SCANNET_PARENT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export INPUT_WAIT_SECONDS="${INPUT_WAIT_SECONDS:-21600}" INPUT_WORKERS="${INPUT_WORKERS:-2}"
INPUT_ATTEMPT_ID="${INPUT_ATTEMPT_ID:-${CAMPAIGN_ID}_inputs_${INPUT_ATTEMPT_SUFFIX:-01}}"
CAPACITY_ATTEMPT_ID="${CAPACITY_ATTEMPT_ID:-${CAMPAIGN_ID}_capacity_${INPUT_ATTEMPT_SUFFIX:-01}}"
MAIN16_REUSE_CAPACITY_ATTEMPT="${MAIN16_REUSE_CAPACITY_ATTEMPT:-}"
MAIN16_REUSE_RUN="${MAIN16_REUSE_RUN:-${RUN_NAME}}"
MAIN16_TARGET_STEPS="${MAIN16_TARGET_STEPS:-}"
if [[ -n "${MAIN16_TARGET_STEPS}" ]]; then
  if [[ ! "${MAIN16_TARGET_STEPS}" =~ ^[1-9][0-9]{2,3}$ ]] || \
      (( MAIN16_TARGET_STEPS < 128 || MAIN16_TARGET_STEPS > 4096 || MAIN16_TARGET_STEPS % 64 != 0 )); then
    echo 'MAIN16_TARGET_STEPS must be a multiple of64 in128..4096.' >&2; exit 2
  fi
fi
reuse_source_root="${OWNER_ROOT}/fvtr_omega/runs/${MAIN16_REUSE_RUN}"
if [[ -n "${MAIN16_REUSE_CAPACITY_ATTEMPT}" ]]; then
  [[ "${MAIN16_REUSE_CAPACITY_ATTEMPT}" =~ ^[a-zA-Z0-9_-]+$ && "${MAIN16_REUSE_RUN}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  [[ "${START_STAGE}" == pilot && "${RESUME}" == 0 && "${TASK_MODE}" == train ]] || {
    echo 'Capacity reuse applies only to a fresh pilot; it is not a training resume or new capacity measurement.' >&2; exit 2;
  }
fi
MEASURE_ID="${MEASURE_ATTEMPT_ID:-${CAMPAIGN_ID}}"
for token in "${INPUT_ATTEMPT_ID}" "${CAPACITY_ATTEMPT_ID}" "${MEASURE_ID}" "${REVIEW_ATTEMPT_SUFFIX:-01}"; do
  [[ "${token}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
done
node_dir="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}"
mkdir -p "${node_dir}"
exec > >(tee -a "${node_dir}/main16-startup-${CAPACITY_ATTEMPT_ID}.log") 2>&1
SOURCE_REVISION=$(git -C "${PROJECT}" rev-parse --short HEAD 2>/dev/null || printf 'unavailable')
printf '[main16-startup-v2] source=%s node=%s/8 campaign=%s attempt=%s stage=%s\n' \
  "${SOURCE_REVISION}" "${NODE_RANK}" "${CAMPAIGN_ID}" "${CAPACITY_ATTEMPT_ID}" "${START_STAGE}"
printf '[main16-startup-v2] cpu_timeout=%ss peer_timeout=%ss publication_timeout=%ss\n' \
  "${FVTR_CPU_STAGE_TIMEOUT_SECONDS}" "${MAIN16_SYNC_TIMEOUT_SECONDS}" "${FVTR_PUBLICATION_TIMEOUT_SECONDS}"
export MAIN16_LAUNCH_SYNC="${FVTR_MIRROR_OUTPUT}/launcher/startup/${CAPACITY_ATTEMPT_ID}"
base_template="${PROJECT}/configs/scannetpp_main16_v17.yaml"
export MULTIFRAME_CONFIG_TEMPLATE="${base_template}" CONFIG="${node_dir}/main16.yaml"
# The wrapper owns dataset preparation. Never accidentally route a second recipe.
unset EXPERIMENT_URL EXPERIMENT_MIRROR_URL EXPERIMENT_RECIPE EXPERIMENT_SHA256 EXPERIMENT_BUILD
unset MVS_PREPARE SCANNET_PREPARE RECOVERY_PROBE_PREPARE SCANNET_MULTIFRAME_PREPARE
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT SOURCE_SHA256
cpu() {
  local directory="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/main16-${BASHPID}-${RANDOM}"
  local stage_started=${SECONDS}
  printf '[main16-startup] begin %s\n' "$*"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices 8 --directory "${directory}" \
    --max-runtime-seconds "${FVTR_CPU_STAGE_TIMEOUT_SECONDS}" \
    --publication-timeout-seconds "${FVTR_PUBLICATION_TIMEOUT_SECONDS}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/$(basename "${directory}")" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/$(basename "${directory}")" \
    -- "${PYTHON_BIN}" "$@"
  printf '[main16-startup] end %s elapsed_seconds=%s\n' "$(basename "$1")" "$((SECONDS - stage_started))"
}
meta() {
  local action="$1"; shift
  local target_args=()
  if [[ -n "${MAIN16_TARGET_STEPS}" ]]; then target_args+=(--target-steps "${MAIN16_TARGET_STEPS}"); fi
  cpu "${PROJECT}/scripts/prepare_main16_stage.py" "${action}" \
    --root "${FVTR_MIRROR_OUTPUT}" --root "${FVTR_CURRENT_OUTPUT}" \
    --node-rank "${NODE_RANK}" --campaign-id "${CAMPAIGN_ID}" \
    --attempt-id "${CAPACITY_ATTEMPT_ID}" --timeout "${INPUT_WAIT_SECONDS}" "${target_args[@]}" "$@"
}
field() {
  "${PYTHON_BIN}" -c 'import json,sys; v=json.load(open(sys.argv[1])); print(v[sys.argv[2]])' "$1" "$2"
}
prepare_inputs() {
  local recovery_args=()
  if [[ "${MAIN16_INPUT_RECOVERY}" == 1 ]]; then
    recovery_args+=(--geometry-recovery
      --reuse-root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_main16_v17"
      --reuse-root "${MAIN16_REUSE_INPUT_ROOT:-${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_main16_v17}"
      --reuse-local "${MAIN16_REUSE_INPUT_CACHE:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_main16_v17}")
  fi
  cpu "${PROJECT}/scripts/prepare_multiframe_inputs.py" \
    --root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/${input_name}" \
    --root "${OUTPUT_URL%/}/fvtr_omega/inputs/${input_name}" --local "${FVTR_EXPERIMENT}" \
    --parent-local "${SCANNET_PARENT_CACHE}" \
    --parent-root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11" \
    --parent-root "${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11" \
    --anchor-local "${FVTR_FOUR_INPUT}" \
    --anchor-root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_multiframe_v14_visibility_v2" \
    --anchor-root "${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_multiframe_v14_visibility_v2" \
    --eight-anchor-local "${FVTR_EIGHT_INPUT}" \
    --eight-anchor-root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_quality_v16_8v" \
    --eight-anchor-root "${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_quality_v16_8v" \
    --nodes 8 --node-rank "${NODE_RANK}" --attempt-id "${INPUT_ATTEMPT_ID}" \
    --workers "${INPUT_WORKERS}" --timeout "${INPUT_WAIT_SECONDS}" \
    --config-template "${MULTIFRAME_CONFIG_TEMPLATE}" --config-output "${CONFIG}" "${recovery_args[@]}"
}
complete() {
  local args=(); [[ "${1:-}" != measurement ]] || args+=(--measurement)
  cpu "${PROJECT}/scripts/check_run_completion.py" "${args[@]}" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" --world 64 --nodes 8 --node-rank "${NODE_RANK}" \
    --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/complete.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}/completion" --timeout "${INPUT_WAIT_SECONDS}"
}
cpu "${PROJECT}/scripts/check_main16_launch.py" \
  --root "${MAIN16_LAUNCH_SYNC}/source" --node-rank "${NODE_RANK}" --nodes 8 \
  --local "${node_dir}/startup-source-${CAPACITY_ATTEMPT_ID}.json" --timeout "${MAIN16_SYNC_TIMEOUT_SECONDS}"
if [[ "${TASK_MODE}" == prepare ]]; then
  # No parent checkpoint, optimizer budget or trained joint8 is needed for input preparation.
  prepare_inputs
  echo 'Main16 inputs prepared; no capacity/training/quality claim.'
  exit 0
fi
started=$(date +%s)
if [[ "${START_STAGE}" == pilot && "${RESUME}" == 0 ]]; then
  cpu "${PROJECT}/scripts/check_run_start.py" --local "${FVTR_RUN_DIR}" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}"
fi
parent_args=()
if [[ "${RESUME}" == 1 || "${START_STAGE}" != pilot ]]; then parent_args+=(--require-existing); fi
if [[ -n "${MAIN16_REUSE_CAPACITY_ATTEMPT}" ]]; then parent_args+=(--reuse-source-root "${reuse_source_root}"); fi
meta parent --owner-base "${OWNER_ROOT}/fvtr_omega/runs" --output "${node_dir}/parent.json" "${parent_args[@]}"
export SOURCE_SHA256="$(field "${node_dir}/parent.json" sha256)" MAIN16_PARENT_SHA256
MAIN16_PARENT_SHA256="${SOURCE_SHA256}"
export FULL_INIT_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/$(field "${node_dir}/parent.json" run)" SOURCE_POINTER=final
# The durable owner pin is enough for the explicitly authorized4v fallback.
export FVTR_FULL_MODEL_RECEIPT="${node_dir}/full-model-source.json"
if [[ "${START_STAGE}" == pilot && "${RESUME}" == 0 ]]; then
  if [[ -n "${MAIN16_REUSE_CAPACITY_ATTEMPT}" ]]; then
    meta reuse-budget --template "${base_template}" \
      --reuse-source-root "${reuse_source_root}" --reuse-capacity-attempt "${MAIN16_REUSE_CAPACITY_ATTEMPT}" \
      --started "${started}" --total-hours "${MAIN16_TOTAL_HOURS:-48}" --output "${node_dir}/budget.json"
    echo 'Verified prior all64 SP/capacity evidence; no repeated device probe. Real-data pilot remains mandatory.'
  else
    capacity_started=$(date +%s)
    export MAIN16_SP_GATE_DIR="${node_dir}/sp-gate-${CAPACITY_ATTEMPT_ID}"
    SCANNET_MULTIFRAME_PREPARE=1 RESUME=0 TASK_MODE=capacity bash "${SCRIPT_DIR}/train_baseline.sh"
    meta budget --template "${base_template}" --capacity-directory "${node_dir}" --capacity-since "${capacity_started}" \
      --sp-gate-directory "${MAIN16_SP_GATE_DIR}" \
      --started "${started}" --total-hours "${MAIN16_TOTAL_HOURS:-48}" --output "${node_dir}/budget.json"
    unset MAIN16_SP_GATE_DIR
  fi
else
  [[ "${TASK_MODE}" != capacity ]] || { echo 'Capacity-only requires fresh pilot mode.' >&2; exit 2; }
  meta restore --template "${base_template}" --output "${node_dir}/budget.json"
fi
if [[ "${TASK_MODE}" == capacity ]]; then
  echo 'All64 capacity ranks passed; measured budget sealed, no real training yet.'
  exit 0
fi
steps="$(field "${node_dir}/budget.json" steps)"
meta template --template "${base_template}" --output "${node_dir}/budget.json" --config-output "${node_dir}/budget-template.yaml"
export MULTIFRAME_CONFIG_TEMPLATE="${node_dir}/budget-template.yaml"
if [[ "${START_STAGE}" == train ]]; then
  cpu "${PROJECT}/scripts/check_longrun_approval.py" --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}" \
    --run-root "${FVTR_MIRROR_OUTPUT}" --nodes 8 --world 64 --step 64
fi
if [[ "${START_STAGE}" == pilot || "${START_STAGE}" == train ]]; then
  prepare_inputs
  if [[ "${START_STAGE}" == pilot ]]; then
    phase_started=$(date +%s)
    RESUME="${RESUME}" STOP_AFTER=64 TASK_MODE=train bash "${SCRIPT_DIR}/train_baseline.sh"
    meta gate --step 64 --started "${phase_started}" --output "${node_dir}/gate-64.json"
    cpu "${PROJECT}/scripts/check_longrun_approval.py" --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${CAMPAIGN_ID}" \
      --run-root "${FVTR_MIRROR_OUTPUT}" --nodes 8 --world 64 --step 64
  fi
  phase_started=$(date +%s)
  RESUME=1 STOP_AFTER=0 TASK_MODE=train bash "${SCRIPT_DIR}/train_baseline.sh"
  meta gate --step "${steps}" --started "${phase_started}" --output "${node_dir}/gate-final.json"
  complete
fi
if [[ "${START_STAGE}" != measure ]]; then
  # Uses the recorded original output pair when retrying with a new OUTPUT_URL.
  meta review --template "${base_template}" --output "${node_dir}/completed-source.json" \
    --config-output "${FVTR_RUN_DIR}/review" --attempt-id "${INPUT_ATTEMPT_ID}_${REVIEW_ATTEMPT_SUFFIX:-01}"
fi
meta source --require-review --template "${base_template}" --output "${node_dir}/completed-source.json"
if [[ "${START_STAGE}" == review || "${START_STAGE}" == measure ]]; then prepare_inputs; fi
for measurement_sp in 1 8; do (
  # Independent full forward inference, no optimizer or auxiliary training decode.
  export MEASURE_SOURCE_ROOT="${FVTR_MIRROR_OUTPUT}"
  export SOURCE_SHA256="$(field "${node_dir}/completed-source.json" sha256)" SOURCE_POINTER=final
  export MEASURE_SOURCE_MIRROR_ROOT
  MEASURE_SOURCE_MIRROR_ROOT=$("${PYTHON_BIN}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(next(r for r in d["roots"] if r != sys.argv[2]))' "${node_dir}/completed-source.json" "${MEASURE_SOURCE_ROOT}")
  export RUN_NAME="measure_main16_v17_sp${measurement_sp}_${MEASURE_ID}"
  export FVTR_RUN_DIR="${MAIN16_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}/${RUN_NAME}"
  export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}" FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
  export MEASURE_WARMUP="${MEASURE_WARMUP:-20}" MEASURE_ITERATIONS="${MEASURE_ITERATIONS:-100}"
  export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points MEASURE_TIMING_ONLY=1 MEASURE_COMPONENTS=0
  export MEASURE_SCENE_PARALLEL_SIZE="${measurement_sp}"
  unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT
  RESUME=0 TASK_MODE=measure bash "${SCRIPT_DIR}/train_baseline.sh"
  complete measurement
); done
echo "Main16 campaign complete: all64 ranks, measured immutable budget${steps}, report, SP1 anchors and independent SP8 scene latency."
