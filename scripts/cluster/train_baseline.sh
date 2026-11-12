#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export PYTHONPATH="${PROJECT}/src:${PYTHONPATH:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"
RUN_NAME="${RUN_NAME:-dl3dv_lowres_adapter_v1}"
[[ "${RUN_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid RUN_NAME' >&2; exit 2; }
DEPS_CACHE_ORIGIN=default
DEPS_URL_ORIGIN=default
if [[ -n "${FVTR_DEPS:-}" ]]; then DEPS_CACHE_ORIGIN=environment; fi
if [[ -n "${DEPS_URL:-}" ]]; then DEPS_URL_ORIGIN=environment; fi
export FVTR_DEPS="${FVTR_DEPS:-/cache/yexiaoyu/fvtr_omega/dependencies/v1}"
export FVTR_RUN_DIR="${FVTR_RUN_DIR:-/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}}"
OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
DEPS_URL="${DEPS_URL:-${OWNER_ROOT}/fvtr_omega/dependencies/v1}"
DEPS_REFRESH="${DEPS_REFRESH:-0}"
[[ "${DEPS_REFRESH}" == 0 || "${DEPS_REFRESH}" == 1 ]] || { echo 'DEPS_REFRESH must be 0 or 1' >&2; exit 2; }
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required for the first output destination}"
export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
export FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/${RUN_NAME}"
export RESUME="${RESUME:-0}"
[[ "${RESUME}" == 0 || "${RESUME}" == 1 ]] || exit 2

# Scene-parallel layout is separately declared by the experiment wrapper.
NNODES="${NNODES:-${VC_WORKER_NUM:-1}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_NPUS:-8}}"
if [[ "${NNODES}" != 1 && -z "${NODE_RANK:-}" && -z "${VC_TASK_INDEX:-}" ]]; then
  echo 'Multi-node launch requires NODE_RANK or platform VC_TASK_INDEX on every node' >&2
  exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
MASTER_PORT="${MASTER_PORT:-29860}"
if [[ -z "${MASTER_ADDR:-}" && -n "${VC_WORKER_HOSTS:-}" ]]; then MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"; fi
if [[ "${NNODES}" == 1 ]]; then MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"; fi
: "${MASTER_ADDR:?Set MASTER_ADDR for multi-node DDP}"
export ASCEND_PROCESS_LOG_PATH="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/npu"
mkdir -p "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}"
SYNC_PID=""
finish() {
  code=$?
  trap - EXIT
  if [[ -n "${SYNC_PID}" ]]; then kill "${SYNC_PID}" 2>/dev/null || true; wait "${SYNC_PID}" 2>/dev/null || true; fi
  "${PYTHON_BIN}" - "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}" "${code}" <<'PY'
import sys,time
from pathlib import Path
from fvtr.io.artifacts import atomic_json
atomic_json(Path(sys.argv[1])/'exit.json',dict(exit_code=int(sys.argv[2]),unix_time=time.time()))
PY
  "${PYTHON_BIN}" "${PROJECT}/scripts/publish_run.py" \
    --source "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}" || code=74
  exit "${code}"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee -a "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/stdout.log") 2>&1
SOURCE_REVISION=$(git -C "${PROJECT}" rev-parse --short HEAD 2>/dev/null || printf 'unavailable')
printf 'Launcher: %s\nSource revision: %s\n' "${SCRIPT_DIR}/train_baseline.sh" "${SOURCE_REVISION}"
"${PYTHON_BIN}" "${PROJECT}/scripts/check_topology.py" \
  --nodes "${NNODES}" --rank "${NODE_RANK}" --processes "${NPROC_PER_NODE}" --master "${MASTER_ADDR}" \
  --scene-parallel-size "${MEASURE_SCENE_PARALLEL_SIZE:-${FVTR_SCENE_PARALLEL_SIZE:-1}}"
"${PYTHON_BIN}" "${PROJECT}/scripts/publish_run.py" \
  --source "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}" \
  --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
  --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}" --watch --interval 60 &
SYNC_PID=$!
HOLD_NPU_MEMORY="${HOLD_NPU_MEMORY:-1}"
[[ "${HOLD_NPU_MEMORY}" == 0 || "${HOLD_NPU_MEMORY}" == 1 ]] || { echo 'HOLD_NPU_MEMORY must be 0 or 1' >&2; exit 2; }
run_cpu_stage() {
  local stage_name stage_started
  stage_name=$(basename "$1")
  stage_started=${SECONDS}
  printf '[startup] begin %s\n' "${stage_name}"
  if [[ "${HOLD_NPU_MEMORY}" == 0 ]]; then
    "${PYTHON_BIN}" "$@"
  else
    "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" \
      --devices "${NPROC_PER_NODE}" --mib "${HOLD_NPU_MIB:-256}" \
      --max-runtime-seconds "${FVTR_CPU_STAGE_TIMEOUT_SECONDS:-0}" \
      --publication-timeout-seconds "${FVTR_PUBLICATION_TIMEOUT_SECONDS:-300}" \
      --matrix-size "${HOLD_NPU_MATRIX_SIZE:-4096}" \
      --active-seconds "${HOLD_NPU_ACTIVE_SECONDS:-2}" \
      --period-seconds "${HOLD_NPU_PERIOD_SECONDS:-2}" \
      --directory "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/cpu-stage-${BASHPID}-${RANDOM}" \
      -- "${PYTHON_BIN}" "$@"
  fi
  printf '[startup] end %s elapsed_seconds=%s\n' "${stage_name}" "$((SECONDS - stage_started))"
}
TASK_MODE="${TASK_MODE:-train}"
EARLY_CAPACITY=0
if [[ "${SCANNET_MULTIFRAME_PREPARE:-0}" == 1 && "${RESUME}" == 0 && ( "${TASK_MODE}" == train || "${TASK_MODE}" == capacity ) ]]; then
  EARLY_CAPACITY=1
  run_cpu_stage "${PROJECT}/scripts/check_run_start.py" --local "${FVTR_RUN_DIR}" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}"
  run_cpu_stage "${PROJECT}/scripts/check_publication_storage.py" \
    --local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/control-preflight" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}"
fi
prepare_full_source() {
  : "${SOURCE_SHA256:?Pin the full-model initialization SHA256}"
  export FVTR_FULL_MODEL_RECEIPT="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/full-model-source.json"
  local source_args=(--source-root "${FULL_INIT_SOURCE_ROOT}" --pointer "${SOURCE_POINTER:-final}"
    --expected-sha256 "${SOURCE_SHA256}"
    --resume "${RESUME}" --run-root "${FVTR_CURRENT_OUTPUT}" --run-root "${FVTR_MIRROR_OUTPUT}"
    --cache "${FULL_INIT_CACHE:-/cache/yexiaoyu/fvtr_omega/initialization-cache}"
    --receipt "${FVTR_FULL_MODEL_RECEIPT}")
  if [[ -n "${FULL_INIT_MIRROR_ROOT:-}" ]]; then source_args+=(--source-root "${FULL_INIT_MIRROR_ROOT}"); fi
  run_cpu_stage "${PROJECT}/scripts/prepare_full_model_source.py" "${source_args[@]}"
}
STAGE_ARGS=(--root "${DEPS_URL}")
printf 'Dependency source (%s): %s\nDependency cache (%s): %s\n' "${DEPS_URL_ORIGIN}" "${DEPS_URL}" "${DEPS_CACHE_ORIGIN}" "${FVTR_DEPS}"
if [[ -n "${DEPS_MIRROR_URL:-}" ]]; then STAGE_ARGS+=(--root "${DEPS_MIRROR_URL}"); fi
if [[ "${DEPS_REFRESH}" == 1 ]]; then STAGE_ARGS+=(--refresh); fi
run_cpu_stage "${PROJECT}/scripts/prepare_dependencies.py" "${STAGE_ARGS[@]}" --local "${FVTR_DEPS}"
if [[ "${PAPER_BASE_CAPACITY:-0}" == 1 && "${RESUME}" == 0 ]]; then
  run_cpu_stage "${PROJECT}/scripts/check_run_start.py" --local "${FVTR_RUN_DIR}" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}"
  run_cpu_stage "${PROJECT}/scripts/wait_launch_ready.py" \
    --root "${PAPER_LAUNCH_SYNC:?}/capacity" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --world "$((NNODES*NPROC_PER_NODE))" --local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/capacity-ready.json"
  "${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
    --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
    --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
    "${PROJECT}/scripts/check_training_capacity.py" --config "${CONFIG:?}" \
    --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/capacity"
fi
if [[ "${EARLY_CAPACITY}" == 1 ]]; then
  : "${FULL_INIT_SOURCE_ROOT:?Capacity probe requires pinned initialization}"
  prepare_full_source
  if [[ -n "${MAIN16_SP_GATE_DIR:-}" ]]; then
    trusted_config="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/trusted4.yaml"
    run_cpu_stage "${PROJECT}/scripts/prepare_scene_parallel_gate.py" \
      --local "${FVTR_FOUR_INPUT:?}" \
      --root "${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_multiframe_v14_visibility_v2" \
      --root "${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_multiframe_v14_visibility_v2" \
      --template "${MULTIFRAME_CONFIG_TEMPLATE:?}" --output "${trusted_config}"
    "${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
      --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
      --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
      "${PROJECT}/scripts/check_scene_parallel.py" --fixture \
      --config "${MULTIFRAME_CONFIG_TEMPLATE}" --trusted-config "${trusted_config}" \
      --output "${MAIN16_SP_GATE_DIR}"
  fi
  capacity_output="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/capacity-${BASHPID}"
  printf '[startup] capacity probe before dataset preparation: %s\n' "${capacity_output}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
    --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
    --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
    "${PROJECT}/scripts/check_training_capacity.py" \
    --config "${MULTIFRAME_CONFIG_TEMPLATE:-${PROJECT}/configs/scannetpp_multiframe_v14.yaml}" --output "${capacity_output}"
  if [[ "${TASK_MODE}" == capacity ]]; then
    echo 'Capacity-only check passed; no dataset preparation or training checkpoint was created.'
    exit 0
  fi
fi
if [[ "${SCANNET_MULTIFRAME_PREPARE:-0}" == 1 ]]; then
  MULTIFRAME_ANCHOR_ARGS=()
  if [[ -n "${MULTIFRAME_ANCHOR_LOCAL:-}" ]]; then
    MULTIFRAME_ANCHOR_ARGS+=(--anchor-local "${MULTIFRAME_ANCHOR_LOCAL}"
      --anchor-root "${MULTIFRAME_ANCHOR_URL:?}" --anchor-root "${MULTIFRAME_ANCHOR_MIRROR_URL:?}")
  fi
  run_cpu_stage "${PROJECT}/scripts/prepare_multiframe_inputs.py" \
    --root "${EXPERIMENT_URL:?}" --root "${EXPERIMENT_MIRROR_URL:?}" \
    --local "${FVTR_EXPERIMENT:?}" --parent-local "${SCANNET_PARENT_CACHE:?}" \
    --parent-root "${SCANNET_PARENT_URL:?}" --parent-root "${SCANNET_PARENT_MIRROR_URL:?}" \
    --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --attempt-id "${INPUT_ATTEMPT_ID:?}" --workers "${INPUT_WORKERS:-2}" \
    --timeout "${INPUT_WAIT_SECONDS:-21600}" \
    --config-template "${MULTIFRAME_CONFIG_TEMPLATE:-${PROJECT}/configs/scannetpp_multiframe_v14.yaml}" --config-output "${CONFIG:?}" \
    "${MULTIFRAME_ANCHOR_ARGS[@]}"
elif [[ "${RECOVERY_PROBE_PREPARE:-0}" == 1 ]]; then
  run_cpu_stage "${PROJECT}/scripts/prepare_recovery_probe_inputs.py" \
    --local "${FVTR_EXPERIMENT:?Set the existing ScanNet++ cache}" \
    --root "${EXPERIMENT_URL:?Set published input root}" \
    --root "${EXPERIMENT_MIRROR_URL:?Set second input root}"
elif [[ "${SCANNET_PREPARE:-0}" == 1 ]]; then
  [[ "${MVS_PREPARE:-0}" != 1 ]] || { echo 'Select one dataset preparation mode' >&2; exit 2; }
  : "${FVTR_EXPERIMENT:?Set the ScanNet++ input cache}"
  : "${EXPERIMENT_URL:?Set the ScanNet++ primary input destination}"
  : "${EXPERIMENT_MIRROR_URL:?Set the ScanNet++ second input destination}"
  : "${SCANNET_SOURCE_ROOT:?Set the ScanNet++ dataset root}"
  run_cpu_stage "${PROJECT}/scripts/prepare_scannet_inputs.py" \
    --root "${EXPERIMENT_URL}" --root "${EXPERIMENT_MIRROR_URL}" \
    --local "${FVTR_EXPERIMENT}" --source-root "${SCANNET_SOURCE_ROOT}" \
    --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --attempt-id "${INPUT_ATTEMPT_ID:?Set a shared input attempt ID}" \
    --workers "${INPUT_WORKERS:-4}" --timeout "${INPUT_WAIT_SECONDS:-21600}"
elif [[ "${MVS_PREPARE:-0}" == 1 ]]; then
  : "${FVTR_EXPERIMENT:?Set the MVS input cache}"
  : "${EXPERIMENT_URL:?Set the MVS primary input destination}"
  : "${EXPERIMENT_MIRROR_URL:?Set the MVS second input destination}"
  : "${MVS_SOURCE_ROOT:?Set the MVS-Synth dataset root}"
  run_cpu_stage "${PROJECT}/scripts/prepare_mvs_inputs.py" \
    --root "${EXPERIMENT_URL}" --root "${EXPERIMENT_MIRROR_URL}" \
    --local "${FVTR_EXPERIMENT}" --source-root "${MVS_SOURCE_ROOT}" \
    --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --attempt-id "${INPUT_ATTEMPT_ID:?Set a shared input attempt ID}" \
    --workers "${INPUT_WORKERS:-4}" --timeout "${INPUT_WAIT_SECONDS:-21600}"
elif [[ -n "${EXPERIMENT_URL:-}" ]]; then
  : "${FVTR_EXPERIMENT:?Set FVTR_EXPERIMENT for the experiment bundle}"
  EXPERIMENT_ARGS=(--root "${EXPERIMENT_URL}")
  if [[ -n "${EXPERIMENT_RECIPE:-}" ]]; then
    EXPERIMENT_MIRROR_URL="${EXPERIMENT_MIRROR_URL:-${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_full_adapter_v5}"
    EXPERIMENT_ARGS+=(--root "${EXPERIMENT_MIRROR_URL}" --recipe "${EXPERIMENT_RECIPE}"
      --deps "${FVTR_DEPS}" --node-rank "${NODE_RANK}" --nodes "${NNODES}"
      --status-root "${EXPERIMENT_STATUS_URL:-${FVTR_MIRROR_OUTPUT}/launcher/input-preparation/${MASTER_ADDR}}"
      --workers "${INPUT_WORKERS:-16}" --timeout "${INPUT_WAIT_SECONDS:-21600}")
    if [[ "${EXPERIMENT_BUILD:-0}" == 1 && "${RESUME}" == 0 ]]; then EXPERIMENT_ARGS+=(--build); fi
    run_cpu_stage "${PROJECT}/scripts/ensure_experiment.py" "${EXPERIMENT_ARGS[@]}" --local "${FVTR_EXPERIMENT}"
  else
    : "${EXPERIMENT_SHA256:?Pin EXPERIMENT_SHA256}"
    if [[ -n "${EXPERIMENT_MIRROR_URL:-}" ]]; then EXPERIMENT_ARGS+=(--root "${EXPERIMENT_MIRROR_URL}"); fi
    run_cpu_stage "${PROJECT}/scripts/prepare_experiment.py" "${EXPERIMENT_ARGS[@]}" \
      --local "${FVTR_EXPERIMENT}" --sha256 "${EXPERIMENT_SHA256}"
  fi
fi
if [[ -n "${FULL_INIT_SOURCE_ROOT:-}" && "${EARLY_CAPACITY}" == 0 ]]; then
  prepare_full_source
fi
# Verify mutable metadata freshness with the actual credentials and destinations
# before torchrun/model allocation. CPU preparation keeps every NPU active.
if [[ "${EARLY_CAPACITY}" == 0 ]]; then
  run_cpu_stage "${PROJECT}/scripts/check_publication_storage.py" \
  --local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/control-preflight" \
  --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
  --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}"
fi
if [[ "${TASK_MODE}" == prepare ]]; then
  printf 'Input preparation complete; no NPU training processes launched.\n'
  exit 0
fi
if [[ "${TASK_MODE}" == train ]]; then
  TASK_ARGS=("${PROJECT}/scripts/train.py" --config "${CONFIG:-${PROJECT}/configs/dl3dv_baseline.yaml}" --stop-after "${STOP_AFTER:-0}")
elif [[ "${TASK_MODE}" == evaluate ]]; then
  [[ "${RESUME}" == 0 ]] || { echo 'Evaluation requires a new run' >&2; exit 2; }
  TASK_ARGS=("${PROJECT}/scripts/evaluate.py" --config "${CONFIG:?Evaluation CONFIG is required}")
elif [[ "${TASK_MODE}" == measure || "${TASK_MODE}" == diagnose ]]; then
  [[ "${RESUME}" == 0 ]] || { echo 'Measurement requires a new run' >&2; exit 2; }
  if [[ "${TASK_MODE}" == diagnose ]]; then
    : "${MEASURE_SOURCE_ROOT:?Diagnostic requires a trained source}"
    : "${SOURCE_SHA256:?Diagnostic requires a pinned checkpoint}"
    TASK_ARGS=("${PROJECT}/scripts/diagnose_recovery_v13.py" --config "${CONFIG:?Diagnostic CONFIG is required}"
      --cpu-threads "${MEASURE_CPU_THREADS:-4}")
  else
    TASK_ARGS=("${PROJECT}/scripts/measure_reconstruction.py" --config "${CONFIG:?Measurement CONFIG is required}"
      --warmup "${MEASURE_WARMUP:-10}" --iterations "${MEASURE_ITERATIONS:-50}"
      --windows-per-protocol "${MEASURE_WINDOWS:-3}" --cpu-threads "${MEASURE_CPU_THREADS:-4}"
      --output-tasks "${MEASURE_OUTPUT_TASKS:-depth_camera_points}"
      --scene-parallel-size "${MEASURE_SCENE_PARALLEL_SIZE:-1}")
  fi
  if [[ -n "${MEASURE_SOURCE_ROOT:-}" ]]; then
    RECEIPT="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/inference-source.json"
    SOURCE_ARGS=(--root "${MEASURE_SOURCE_ROOT}" --pointer "${SOURCE_POINTER:-best}"
      --cache "${INFERENCE_CACHE:-${FVTR_RUN_DIR}/.checkpoint-cache}" --receipt "${RECEIPT}")
    if [[ -n "${MEASURE_SOURCE_MIRROR_ROOT:-}" ]]; then SOURCE_ARGS+=(--root "${MEASURE_SOURCE_MIRROR_ROOT}"); fi
    if [[ -n "${SOURCE_SHA256:-}" ]]; then SOURCE_ARGS+=(--expected-sha256 "${SOURCE_SHA256}"); fi
    run_cpu_stage "${PROJECT}/scripts/prepare_inference_checkpoint.py" "${SOURCE_ARGS[@]}"
    TASK_ARGS+=(--source-receipt "${RECEIPT}")
  fi
  if [[ "${TASK_MODE}" == measure ]]; then
    [[ "${MEASURE_TIMING_ONLY:-0}" == 0 || "${MEASURE_TIMING_ONLY:-0}" == 1 ]] || exit 2
    if [[ "${MEASURE_TIMING_ONLY:-0}" == 1 ]]; then TASK_ARGS+=(--timing-only); fi
    [[ "${MEASURE_COMPONENTS:-0}" == 0 || "${MEASURE_COMPONENTS:-0}" == 1 ]] || exit 2
    if [[ "${MEASURE_COMPONENTS:-0}" == 1 ]]; then TASK_ARGS+=(--profile-components); fi
    if [[ "${MEASURE_NATIVE_CAPACITY_LIMIT:-0}" == 1 ]]; then TASK_ARGS+=(--record-native-capacity-limit); fi
  fi
  # Final exit still double-publishes logs; stop background traffic for timing.
  kill "${SYNC_PID}" 2>/dev/null || true
  wait "${SYNC_PID}" 2>/dev/null || true
  SYNC_PID=""
else
  echo 'TASK_MODE must be train, evaluate, measure or diagnose' >&2; exit 2
fi
if [[ -n "${PAPER_LAUNCH_SYNC:-}" ]]; then
  run_cpu_stage "${PROJECT}/scripts/wait_launch_ready.py" \
    --root "${PAPER_LAUNCH_SYNC}/ready" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --world "$((NNODES*NPROC_PER_NODE))" --local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/launch-ready.json"
fi
if [[ -n "${MAIN16_LAUNCH_SYNC:-}" ]]; then
  # Every node has staged its input/config/checkpoint before entering torchrun.
  # Distinct phase paths prevent pilot receipts from authorizing longrun/measure.
  run_cpu_stage "${PROJECT}/scripts/check_main16_launch.py" \
    --root "${MAIN16_LAUNCH_SYNC}/${TASK_MODE}-stop${STOP_AFTER:-0}-sp${MEASURE_SCENE_PARALLEL_SIZE:-8}" \
    --nodes "${NNODES}" --node-rank "${NODE_RANK}" --config "${CONFIG:?}" \
    --local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/main16-launch-ready.json" \
    --timeout "${MAIN16_SYNC_TIMEOUT_SECONDS:-900}"
fi
"${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
  --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
  "${TASK_ARGS[@]}"
