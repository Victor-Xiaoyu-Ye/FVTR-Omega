#!/usr/bin/env bash
# Three-node fixed-view external-domain inference; same checkout and ModelArts flow.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
export FVTR_PROJECT="${PROJECT}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${CAMPAIGN_ID:?Set DTU campaign ID}"
: "${DTU_ATTEMPT_ID:?Set a fresh DTU_ATTEMPT_ID for every allocation}"
: "${OUTPUT_URL:?ModelArts OUTPUT_URL is required}"
[[ "${CAMPAIGN_ID}" =~ ^[A-Za-z0-9_-]+$ && "${DTU_ATTEMPT_ID}" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
NNODES="${NNODES:-${VC_WORKER_NUM:-3}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
[[ "${NPROC_PER_NODE}" == 8 ]] || { echo 'DTU uses eight independent device replicas per node'; exit 2; }
if [[ -z "${NODE_RANK+x}" && -z "${VC_TASK_INDEX+x}" ]]; then
  echo 'DTU requires NODE_RANK or VC_TASK_INDEX'; exit 2
fi
NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX}}"
OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
FVTR_DEPS="${FVTR_DEPS:-/cache/yexiaoyu/fvtr_omega/dependencies/v1}"
DA3_BUNDLE="${DA3_BUNDLE:-/cache/yexiaoyu/fvtr_omega/dependencies/da3_giant_v1}"
DA3_ROOT="${DA3_ROOT:-${OWNER_ROOT%/}/fvtr_omega/dependencies/v1/DA3}"
RUN_NAME="evaluate_dtu_v20_${CAMPAIGN_ID}"
LOCAL="/cache/yexiaoyu/fvtr_omega/runs/${RUN_NAME}/node${NODE_RANK}"
OWNER_RUN="${OWNER_ROOT%/}/fvtr_omega/runs/${RUN_NAME}"
OUTPUT_RUN="${OUTPUT_URL%/}/fvtr_omega/${RUN_NAME}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CHECK_ARGS=()
[[ "${INSTALL_EVAL_DEPS:-1}" != 1 ]] || CHECK_ARGS+=(--install-missing)
"${PYTHON_BIN}" "${PROJECT}/scripts/run_cpu_job.py" --devices 8 \
  --directory "${LOCAL}/dependencies-${DTU_ATTEMPT_ID}" \
  --root "${OWNER_RUN}/attempts/${DTU_ATTEMPT_ID}/logs/node${NODE_RANK}/dependencies" \
  --root "${OUTPUT_RUN}/attempts/${DTU_ATTEMPT_ID}/logs/node${NODE_RANK}/dependencies" \
  --max-runtime-seconds 1800 -- \
  "${PYTHON_BIN}" "${PROJECT}/scripts/check_paper_dependencies.py" --require-npu \
  --output "${LOCAL}/dependencies-${DTU_ATTEMPT_ID}/report.json" "${CHECK_ARGS[@]}"
read -r -a VIEWS <<< "${DTU_VIEWS:-4 16}"
read -r -a MODELS <<< "${DTU_MODELS:-ours omega da3}"
read -r -a SKIP_CASES <<< "${DTU_SKIP_CASES:-}"
ARGS=(--campaign "${CAMPAIGN_ID}" --attempt "${DTU_ATTEMPT_ID}" --nodes "${NNODES}" --node-rank "${NODE_RANK}"
  --local "${LOCAL}" --cache "${DTU_CACHE:-/cache/yexiaoyu/fvtr_omega/dtu-eval-cache}"
  --deps "${FVTR_DEPS}" --da3-bundle "${DA3_BUNDLE}" --da3-root "${DA3_ROOT}"
  --owner "${OWNER_ROOT}" --owner-run "${OWNER_RUN}" --output-run "${OUTPUT_RUN}"
  --resume "${RESUME:-1}" --views "${VIEWS[@]}" --models "${MODELS[@]}"
  --warmup "${MEASURE_WARMUP:-3}" --iterations "${MEASURE_ITERATIONS:-10}"
  --cell-timeout "${CELL_TIMEOUT_SECONDS:-3600}" --cpu-timeout "${CPU_TIMEOUT_SECONDS:-7200}")
[[ -z "${DTU_SOURCE_ROOT:-}" ]] || ARGS+=(--source "${DTU_SOURCE_ROOT}")
[[ -z "${DTU_MASK_ROOT:-}" ]] || ARGS+=(--mask-root "${DTU_MASK_ROOT}")
[[ -z "${DTU_OBS_ROOT:-}" ]] || ARGS+=(--obs-root "${DTU_OBS_ROOT}")
[[ -z "${DTU_REUSE_AUDIT_ROOT:-}" ]] || ARGS+=(--reuse-audit-root "${DTU_REUSE_AUDIT_ROOT}")
for CASE in "${SKIP_CASES[@]}"; do ARGS+=(--skip-case "${CASE}"); done
[[ "${AUDIT_ONLY:-0}" != 1 ]] || ARGS+=(--audit-only)
exec "${PYTHON_BIN}" "${PROJECT}/scripts/dtu_suite.py" "${ARGS[@]}"
