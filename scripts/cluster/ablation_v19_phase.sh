#!/usr/bin/env bash
# Internal child: isolate checkpoint/measurement environment between arms.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${ABLATION_MODE:?}" "${SUITE_ID:?}" "${ABLATION_ATTEMPT_ID:?}" "${NODE_RANK:?}"
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT MEASURE_SOURCE_ROOT MEASURE_SOURCE_MIRROR_ROOT SOURCE_SHA256
unset EXPERIMENT_URL EXPERIMENT_MIRROR_URL EXPERIMENT_RECIPE EXPERIMENT_SHA256 FVTR_FULL_MODEL_RECEIPT PAPER_LAUNCH_SYNC
unset MEASURE_SCENE_PARALLEL_SIZE
export SCANNET_MULTIFRAME_PREPARE=0 SCANNET_PREPARE=0 SCANNETPP_PREPARE=0 MVS_PREPARE=0 RECOVERY_PROBE_PREPARE=0
export PAPER_BASE_CAPACITY=0 FVTR_SCENE_PARALLEL_SIZE=8
run_identity() {
  export RUN_NAME="$1" FVTR_RUN_DIR="${ABLATION_RUN_BASE}/$1"
  export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/$1" FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/$1"
  NODE_DIR="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}"
  mkdir -p "${NODE_DIR}"
  export CONFIG="${NODE_DIR}/ablation.yaml"
  export MAIN16_LAUNCH_SYNC="${FVTR_MIRROR_OUTPUT}/launcher/ablation-sync/${ABLATION_ATTEMPT_ID}"
}
cpu() {
  local suffix="ablation-cpu-${BASHPID}-${RANDOM}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices "${NPROC_PER_NODE}" \
    --max-runtime-seconds "${FVTR_CPU_STAGE_TIMEOUT_SECONDS}" \
    --directory "${NODE_DIR}/${suffix}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/${suffix}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/${suffix}" \
    -- "${PYTHON_BIN}" "$@"
}
publish() {
  cpu "${PROJECT}/scripts/publish_run.py" --source "${NODE_DIR}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}"
}
finish() {
  code=$?
  trap - EXIT
  publish || { [[ "${code}" != 0 ]] || code=74; }
  exit "${code}"
}
distributed() {
  "${PYTHON_BIN}" "${PROJECT}/scripts/launch_distributed.py" \
    --nnodes "${NNODES}" --nproc_per_node "${NPROC_PER_NODE}" --node_rank "${NODE_RANK}" \
    --master_addr "${MASTER_ADDR}" --master_port "${MASTER_PORT}" "$@"
}
agree() {
  cpu "${PROJECT}/scripts/check_main16_launch.py" --config "${CONFIG}" \
    --root "${MAIN16_LAUNCH_SYNC}/$1" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --local "${NODE_DIR}/ablation-ready-$1.json" --timeout "${MAIN16_SYNC_TIMEOUT_SECONDS}"
}
complete() {
  cpu "${PROJECT}/scripts/check_run_completion.py" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --world 64 --nodes 8 --node-rank "${NODE_RANK}" \
    --output "${NODE_DIR}/completion.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/completion/${ABLATION_ATTEMPT_ID}" --timeout 3600 "$@"
}
train_run="scannetpp_ablation_v19_${ABLATION_MODE}_${SUITE_ID}"
run_identity "${train_run}"
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee -a "${NODE_DIR}/ablation-${ABLATION_ATTEMPT_ID}.log") 2>&1
if [[ "${START_STAGE}" != measure ]]; then
  FVTR_CPU_STAGE_TIMEOUT_SECONDS=360 cpu "${PROJECT}/scripts/check_ablation_storage.py" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --attempt "${ABLATION_ATTEMPT_ID}" --node-rank "${NODE_RANK}" --nodes 8 \
    --directory "${NODE_DIR}/output-visibility-${ABLATION_ATTEMPT_ID}" --timeout 180
fi
if [[ "${NODE_RANK}" == 0 ]]; then
  dependency_args=()
  [[ "${INSTALL_EVAL_DEPS:-1}" != 1 ]] || dependency_args+=(--install-missing)
  cpu "${PROJECT}/scripts/check_paper_dependencies.py" --require-npu \
    --output "${NODE_DIR}/evaluation-dependencies.json" "${dependency_args[@]}"
fi
cpu "${PROJECT}/scripts/prepare_ablation_v19.py" --mode "${ABLATION_MODE}" \
  --cache "${ABLATION_CACHE}" --deps "${FVTR_DEPS}" --owner "${OWNER_ROOT}" \
  --output-root "${OUTPUT_URL}" --config-output "${CONFIG}"
if [[ "${START_STAGE}" != measure ]]; then
  if [[ "${START_STAGE}" == pilot ]]; then
    if [[ "${RESUME}" == 0 ]]; then
      cpu "${PROJECT}/scripts/check_run_start.py" --local "${FVTR_RUN_DIR}" \
        --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}"
    fi
    agree preflight
    gate="${NODE_DIR}/sp-gate-${ABLATION_ATTEMPT_ID}"
    capacity="${NODE_DIR}/capacity-${ABLATION_ATTEMPT_ID}"
    distributed "${PROJECT}/scripts/check_scene_parallel.py" --fixture --config "${CONFIG}" \
      --trusted-config "${NODE_DIR}/trusted4.yaml" --output "${gate}"
    distributed "${PROJECT}/scripts/check_training_capacity.py" --config "${CONFIG}" --output "${capacity}"
    cpu "${PROJECT}/scripts/ablation_stage.py" verify --config "${CONFIG}" \
      --sp-gate "${gate}" --capacity "${capacity}" --node-rank "${NODE_RANK}" \
      --output "${NODE_DIR}/preflight-${ABLATION_ATTEMPT_ID}.json"
    publish
    agree preflight-passed
    started=$(date +%s)
    TASK_MODE=train STOP_AFTER=64 bash "${SCRIPT_DIR}/train_baseline.sh"
    cpu "${PROJECT}/scripts/check_longrun_gate.py" --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
      --step 64 --world 64 --started "${started}" --output "${NODE_DIR}/gate64.json" \
      --node-rank "${NODE_RANK}" --nodes 8 \
      --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${SUITE_ID}" --timeout 3600
  fi
  cpu "${PROJECT}/scripts/check_longrun_approval.py" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${SUITE_ID}" \
    --run-root "${FVTR_MIRROR_OUTPUT}" --nodes 8 --world 64 --step 64
  TASK_MODE=train RESUME=1 STOP_AFTER=0 bash "${SCRIPT_DIR}/train_baseline.sh"
  complete
fi
train_config="${CONFIG}"
train_owner="${FVTR_MIRROR_OUTPUT}"; train_output="${FVTR_CURRENT_OUTPUT}"
pin="${NODE_DIR}/final-pin.json"
cpu "${PROJECT}/scripts/quality_stage.py" pin --root "${train_owner}" \
  --root "${train_output}" --expected-step 4096 --output "${pin}"
SOURCE_SHA256=$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "${pin}")
export SOURCE_SHA256
publish
agree measurement-ready
run_identity "measure_ablation_v19_${ABLATION_MODE}_${SUITE_ID}_${ABLATION_ATTEMPT_ID}"
cell_args=(--config "${train_config}" --pin "${pin}" --attempt "${ABLATION_ATTEMPT_ID}"
  --directory "${NODE_DIR}/native16" --root "${FVTR_CURRENT_OUTPUT}/native16"
  --root "${FVTR_MIRROR_OUTPUT}/native16" --shared-root "${FVTR_MIRROR_OUTPUT}/native16" --timeout 5400)
if [[ "${NODE_RANK}" == 0 ]]; then
  receipt="${NODE_DIR}/inference-source.json"
  cpu "${PROJECT}/scripts/prepare_inference_checkpoint.py" --root "${train_owner}" \
    --root "${train_output}" --pointer final --expected-sha256 "${SOURCE_SHA256}" \
    --cache "${ABLATION_CACHE}/inference-cache" --receipt "${receipt}"
  # No keepalive or concurrent publisher competes with these eight inference replicas.
  measure_code=0
  "${PYTHON_BIN}" "${PROJECT}/scripts/ablation_measurement.py" workers "${cell_args[@]}" \
    --cache "${ABLATION_CACHE}/inputs" --deps "${FVTR_DEPS}" --source-receipt "${receipt}" || measure_code=$?
  cpu "${PROJECT}/scripts/ablation_measurement.py" publish "${cell_args[@]}"
  [[ "${measure_code}" == 0 ]] || exit "${measure_code}"
fi
# Waiting nodes keep all devices active; exact identity and two copies are required.
cpu "${PROJECT}/scripts/ablation_measurement.py" wait "${cell_args[@]}"
