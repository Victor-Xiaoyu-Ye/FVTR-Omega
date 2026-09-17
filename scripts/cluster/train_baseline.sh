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

# SP=1 is independent of DDP size. Each rank receives a complete scene.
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
MEMORY_HOLD_PID=""
stop_memory_hold() {
  if [[ -n "${MEMORY_HOLD_PID}" ]]; then
    local hold_code=0
    kill -TERM "${MEMORY_HOLD_PID}" 2>/dev/null || true
    local release_deadline=$((SECONDS + 30))
    while kill -0 "${MEMORY_HOLD_PID}" 2>/dev/null; do
      if (( SECONDS >= release_deadline )); then
        kill -KILL "${MEMORY_HOLD_PID}" 2>/dev/null || true
        break
      fi
      sleep 1
    done
    wait "${MEMORY_HOLD_PID}" || hold_code=$?
    MEMORY_HOLD_PID=""
    if [[ "${hold_code}" != 0 ]]; then
      echo "NPU memory holder exited with ${hold_code}; refusing to start training" >&2
      return "${hold_code}"
    fi
  fi
}
finish() {
  code=$?
  trap - EXIT
  stop_memory_hold || code=70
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
  --nodes "${NNODES}" --rank "${NODE_RANK}" --processes "${NPROC_PER_NODE}" --master "${MASTER_ADDR}"
"${PYTHON_BIN}" "${PROJECT}/scripts/publish_run.py" \
  --source "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}" \
  --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
  --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}" --watch --interval 60 &
SYNC_PID=$!
HOLD_NPU_MEMORY="${HOLD_NPU_MEMORY:-1}"
[[ "${HOLD_NPU_MEMORY}" == 0 || "${HOLD_NPU_MEMORY}" == 1 ]] || { echo 'HOLD_NPU_MEMORY must be 0 or 1' >&2; exit 2; }
if [[ "${HOLD_NPU_MEMORY}" == 1 ]]; then
  MEMORY_HOLD_DIR="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/memory-hold-${BASHPID}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/hold_npu_memory.py" \
    --devices "${NPROC_PER_NODE}" --mib "${HOLD_NPU_MIB:-256}" \
    --directory "${MEMORY_HOLD_DIR}" --parent-pid "$$" &
  MEMORY_HOLD_PID=$!
  HOLD_DEADLINE=$((SECONDS + 300))
  while [[ ! -f "${MEMORY_HOLD_DIR}/ready.json" ]]; do
    if ! kill -0 "${MEMORY_HOLD_PID}" 2>/dev/null; then
      wait "${MEMORY_HOLD_PID}" || true
      MEMORY_HOLD_PID=""
      echo 'NPU memory reservation failed before preparation' >&2
      exit 70
    fi
    if (( SECONDS >= HOLD_DEADLINE )); then
      echo 'Timed out waiting for NPU memory reservation' >&2
      exit 70
    fi
    sleep 1
  done
fi
STAGE_ARGS=(--root "${DEPS_URL}")
printf 'Dependency source (%s): %s\nDependency cache (%s): %s\n' "${DEPS_URL_ORIGIN}" "${DEPS_URL}" "${DEPS_CACHE_ORIGIN}" "${FVTR_DEPS}"
if [[ -n "${DEPS_MIRROR_URL:-}" ]]; then STAGE_ARGS+=(--root "${DEPS_MIRROR_URL}"); fi
if [[ "${DEPS_REFRESH}" == 1 ]]; then STAGE_ARGS+=(--refresh); fi
"${PYTHON_BIN}" "${PROJECT}/scripts/prepare_dependencies.py" "${STAGE_ARGS[@]}" --local "${FVTR_DEPS}"
if [[ -n "${EXPERIMENT_URL:-}" ]]; then
  : "${FVTR_EXPERIMENT:?Set FVTR_EXPERIMENT for the experiment bundle}"
  EXPERIMENT_ARGS=(--root "${EXPERIMENT_URL}")
  if [[ -n "${EXPERIMENT_RECIPE:-}" ]]; then
    EXPERIMENT_MIRROR_URL="${EXPERIMENT_MIRROR_URL:-${OUTPUT_URL%/}/fvtr_omega/inputs/dl3dv_full_adapter_v5}"
    EXPERIMENT_ARGS+=(--root "${EXPERIMENT_MIRROR_URL}" --recipe "${EXPERIMENT_RECIPE}"
      --deps "${FVTR_DEPS}" --node-rank "${NODE_RANK}" --nodes "${NNODES}"
      --status-root "${EXPERIMENT_STATUS_URL:-${FVTR_MIRROR_OUTPUT}/launcher/input-preparation/${MASTER_ADDR}}"
      --workers "${INPUT_WORKERS:-16}" --timeout "${INPUT_WAIT_SECONDS:-21600}")
    if [[ "${EXPERIMENT_BUILD:-0}" == 1 && "${RESUME}" == 0 ]]; then EXPERIMENT_ARGS+=(--build); fi
    "${PYTHON_BIN}" "${PROJECT}/scripts/ensure_experiment.py" "${EXPERIMENT_ARGS[@]}" --local "${FVTR_EXPERIMENT}"
  else
    : "${EXPERIMENT_SHA256:?Pin EXPERIMENT_SHA256}"
    if [[ -n "${EXPERIMENT_MIRROR_URL:-}" ]]; then EXPERIMENT_ARGS+=(--root "${EXPERIMENT_MIRROR_URL}"); fi
    "${PYTHON_BIN}" "${PROJECT}/scripts/prepare_experiment.py" "${EXPERIMENT_ARGS[@]}" \
      --local "${FVTR_EXPERIMENT}" --sha256 "${EXPERIMENT_SHA256}"
  fi
fi
stop_memory_hold
TASK_MODE="${TASK_MODE:-train}"
if [[ "${TASK_MODE}" == prepare ]]; then
  printf 'Input preparation complete; no NPU training processes launched.\n'
  exit 0
fi
if [[ "${TASK_MODE}" == train ]]; then
  TASK_ARGS=("${PROJECT}/scripts/train.py" --config "${CONFIG:-${PROJECT}/configs/dl3dv_baseline.yaml}" --stop-after "${STOP_AFTER:-0}")
elif [[ "${TASK_MODE}" == evaluate ]]; then
  [[ "${RESUME}" == 0 ]] || { echo 'Evaluation requires a new run' >&2; exit 2; }
  TASK_ARGS=("${PROJECT}/scripts/evaluate.py" --config "${CONFIG:?Evaluation CONFIG is required}")
else
  echo 'TASK_MODE must be train or evaluate' >&2; exit 2
fi
"${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
  --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
  --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" \
  "${TASK_ARGS[@]}"
