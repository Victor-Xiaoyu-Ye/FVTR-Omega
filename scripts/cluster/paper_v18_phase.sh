#!/usr/bin/env bash
# Internal child: a fresh environment per phase prevents parent/checkpoint leakage.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${PAPER_PHASE:?}" "${SUITE_ID:?}" "${NODE_RANK:?}" "${PAPER_ATTEMPT_ID:?}"
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT MEASURE_SOURCE_ROOT MEASURE_SOURCE_MIRROR_ROOT SOURCE_SHA256
unset EXPERIMENT_URL EXPERIMENT_RECIPE EXPERIMENT_SHA256 FVTR_FULL_MODEL_RECEIPT
export SCANNET_MULTIFRAME_PREPARE=0 SCANNETPP_PREPARE=0 MVS_PREPARE=0 RECOVERY_PROBE_PREPARE=0
export MEASURE_SCENE_PARALLEL_SIZE=1 FVTR_SCENE_PARALLEL_SIZE=1
export INFERENCE_CACHE="${PAPER_RUN_BASE}/.paper-inference-cache"
export MEASURE_TIMING_ONLY=0 MEASURE_COMPONENTS=0 MEASURE_WARMUP=20 MEASURE_ITERATIONS=100
export MEASURE_WINDOWS=3 MEASURE_OUTPUT_TASKS=depth_camera_points
export MEASURE_CPU_THREADS=4
export MEASURE_NATIVE_CAPACITY_LIMIT=0 PAPER_BASE_CAPACITY=0
run_identity() {
  export RUN_NAME="$1" FVTR_RUN_DIR="${PAPER_RUN_BASE}/$1"
  export FVTR_CURRENT_OUTPUT="${OUTPUT_URL%/}/fvtr_omega/$1" FVTR_MIRROR_OUTPUT="${OWNER_ROOT}/fvtr_omega/runs/$1"
  export CONFIG="${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/paper.yaml"
}
cpu() {
  local suffix="cpu-${BASHPID}-${RANDOM}"
  "${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices "${NPROC_PER_NODE}" \
    --directory "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/${suffix}" \
    --root "${FVTR_CURRENT_OUTPUT}/launcher/node${NODE_RANK}/${suffix}" \
    --root "${FVTR_MIRROR_OUTPUT}/launcher/node${NODE_RANK}/${suffix}" \
    -- "${PYTHON_BIN}" "$@"
}
complete() {
  cpu "${PROJECT}/scripts/check_run_completion.py" \
    --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
    --world "$((NNODES*NPROC_PER_NODE))" --nodes "${NNODES}" --node-rank "${NODE_RANK}" \
    --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/completion.json" \
    --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/completion/${PAPER_ATTEMPT_ID}" \
    --timeout 7200 "$@"
}
render() { "${PYTHON_BIN}" "${PROJECT}/scripts/paper_suite.py" render --phase "${PAPER_PHASE}" --output "${CONFIG}"; }
report() {
  local history_args=()
  [[ "${PAPER_REUSE_POOL4:-0}" != 1 ]] || history_args+=(--reuse-pool4)
  cpu "${PROJECT}/scripts/paper_suite.py" "$1" --suite "${SUITE_ID}" --seeds "${PAPER_SEEDS}" \
    --plan "${PAPER_PLAN:-full}" \
    "${history_args[@]}" \
    --phase "${PAPER_PHASE}" --node-rank "${NODE_RANK}" --nodes "${NNODES}" \
    --world "$((NNODES*NPROC_PER_NODE))" --attempt-id "${PAPER_ATTEMPT_ID}" \
    --sync-local "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/paper-collection" \
    --measurement-id "${MEASURE_ATTEMPT_ID}" \
    --output "${PAPER_RUN_BASE}/paper_suite_v18_${SUITE_ID}/report/${MEASURE_ATTEMPT_ID}" \
    --root "${OWNER_ROOT}/fvtr_omega/runs" --root "${OUTPUT_URL%/}/fvtr_omega" \
    --destination "${OWNER_ROOT}/fvtr_omega/runs/paper_suite_v18_${SUITE_ID}/report/${MEASURE_ATTEMPT_ID}" \
    --destination "${OUTPUT_URL%/}/fvtr_omega/paper_suite_v18_${SUITE_ID}/report/${MEASURE_ATTEMPT_ID}"
}
if [[ "${PAPER_PHASE}" == reuse_dino ]]; then
  run_identity "paper_suite_v18_${SUITE_ID}"
  report history
  exit 0
fi
if [[ "${PAPER_PHASE}" == control_* ]]; then
  train_run="paper_v18_${PAPER_PHASE}_${SUITE_ID}"
  run_identity "${train_run}"
  render
  cpu "${PROJECT}/scripts/paper_suite.py" prepare --phase "${PAPER_PHASE}" \
    --cache "${PAPER_INPUT_CACHE}" --owner "${OWNER_ROOT}" --platform-output "${OUTPUT_URL}"
  if [[ "${START_STAGE}" != measure ]]; then
    if [[ "${START_STAGE}" == pilot ]]; then
      export PAPER_BASE_CAPACITY=1
      export PAPER_LAUNCH_SYNC="${FVTR_MIRROR_OUTPUT}/launcher/launch-sync/${PAPER_ATTEMPT_ID}/pilot"
      started=$(date +%s)
      TASK_MODE=train STOP_AFTER=64 bash "${SCRIPT_DIR}/train_baseline.sh"
      cpu "${PROJECT}/scripts/check_longrun_gate.py" --root "${FVTR_CURRENT_OUTPUT}" --root "${FVTR_MIRROR_OUTPUT}" \
        --step 64 --world "$((NNODES*NPROC_PER_NODE))" --started "${started}" \
        --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/gate64.json" \
        --node-rank "${NODE_RANK}" --nodes "${NNODES}" \
        --exchange-root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${SUITE_ID}" --timeout 7200
    fi
    cpu "${PROJECT}/scripts/check_longrun_approval.py" --root "${FVTR_MIRROR_OUTPUT}/launcher/campaign/${SUITE_ID}" \
      --run-root "${FVTR_MIRROR_OUTPUT}" --nodes "${NNODES}" --world "$((NNODES*NPROC_PER_NODE))" --step 64
    export PAPER_BASE_CAPACITY=0
    export PAPER_LAUNCH_SYNC="${FVTR_MIRROR_OUTPUT}/launcher/launch-sync/${PAPER_ATTEMPT_ID}/train"
    TASK_MODE=train RESUME=1 STOP_AFTER=0 bash "${SCRIPT_DIR}/train_baseline.sh"
    complete
  fi
  export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${train_run}"
  export MEASURE_SOURCE_MIRROR_ROOT="${OUTPUT_URL%/}/fvtr_omega/${train_run}" SOURCE_POINTER=final
  # Enforce final2000, even on a manually requested measurement restart.
  cpu "${PROJECT}/scripts/quality_stage.py" pin --root "${MEASURE_SOURCE_ROOT}" \
    --root "${MEASURE_SOURCE_MIRROR_ROOT}" --expected-step 2000 --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/final-pin.json"
  SOURCE_SHA256=$("${PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/final-pin.json")
  export SOURCE_SHA256
fi
run_identity "measure_paper_v18_${PAPER_PHASE}_${MEASURE_ATTEMPT_ID}"
render
cpu "${PROJECT}/scripts/paper_suite.py" prepare --phase "${PAPER_PHASE}" \
  --cache "${PAPER_INPUT_CACHE}" --owner "${OWNER_ROOT}" --platform-output "${OUTPUT_URL}"
if [[ "${PAPER_PHASE}" == native_* ]]; then
  parent_pin=$("${PYTHON_BIN}" "${PROJECT}/scripts/paper_suite.py" parent --phase "${PAPER_PHASE}")
  read -r parent steps digest <<< "${parent_pin//$'\r'/}"
  export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${parent}" SOURCE_POINTER=final SOURCE_SHA256="${digest}"
  cpu "${PROJECT}/scripts/quality_stage.py" pin --root "${MEASURE_SOURCE_ROOT}" \
    --expected-step "${steps}" --expected-sha256 "${digest}" --output "${FVTR_RUN_DIR}/launcher/node${NODE_RANK}/source-pin.json"
elif [[ "${PAPER_PHASE}" == omega_* ]]; then
  export MEASURE_NATIVE_CAPACITY_LIMIT=1
fi
export PAPER_LAUNCH_SYNC="${FVTR_MIRROR_OUTPUT}/launcher/launch-sync/${PAPER_ATTEMPT_ID}/measure"
TASK_MODE=measure RESUME=0 PAPER_BASE_CAPACITY=0 bash "${SCRIPT_DIR}/train_baseline.sh"
complete --measurement --allow-capacity-limit
report collect
