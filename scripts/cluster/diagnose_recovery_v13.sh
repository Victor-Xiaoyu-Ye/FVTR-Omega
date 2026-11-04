#!/usr/bin/env bash
# One pinned arm, six 2v windows, seven forward-only controls; no training.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "${SCRIPT_DIR}/../.." && pwd)
: "${OUTPUT_URL:?ModelArts output required}"
: "${DIAG_ID:?Set a fresh shared diagnostic ID on every node}"
[[ "${DIAG_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
export RECOVERY_ARM="${RECOVERY_ARM:-pyramid}"
case "${RECOVERY_ARM}" in
  late) export SOURCE_SHA256=c5760cd3fec461e495394136d8fa342045356027f9bd1318c3f945c4172cb916 ;;
  pyramid) export SOURCE_SHA256=f710dd7661ca8d5ac7aa903de79c84743712b9d3946128d54bc778b38de0d6f2 ;;
  *) echo 'RECOVERY_ARM must be late or pyramid' >&2; exit 2 ;;
esac
export OWNER_ROOT="${OWNER_ROOT:-obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448}"
SOURCE_RUN="scannetpp_recovery_v13_${RECOVERY_ARM}_recovery_20261103_01"
export RUN_NAME="diagnose_recovery_v13_${RECOVERY_ARM}_${DIAG_ID}"
RUN_BASE="${SUITE_RUN_BASE:-/cache/yexiaoyu/fvtr_omega/runs}"
export FVTR_RUN_DIR="${RUN_BASE}/${RUN_NAME}"
export FVTR_EXPERIMENT="${FVTR_EXPERIMENT:-/cache/yexiaoyu/fvtr_omega/experiments/scannetpp_v11}"
export EXPERIMENT_URL="${OWNER_ROOT}/fvtr_omega/dependencies/experiments/scannetpp_v11"
export EXPERIMENT_MIRROR_URL="${OUTPUT_URL%/}/fvtr_omega/inputs/scannetpp_v11"
export CONFIG="${PROJECT}/configs/scannetpp_recovery_v13_${RECOVERY_ARM}.yaml"
export MEASURE_SOURCE_ROOT="${OWNER_ROOT}/fvtr_omega/runs/${SOURCE_RUN}"
export MEASURE_SOURCE_MIRROR_ROOT="${SOURCE_OUTPUT_ROOT:-${OUTPUT_URL%/}/fvtr_omega}/${SOURCE_RUN}"
# The previous measurement already staged this exact final checkpoint per node.
# Verify/reuse it; if absent, stage to this cache once with the pinned SHA.
export INFERENCE_CACHE="${INFERENCE_CACHE:-${RUN_BASE}/measure_recovery_v13_${RECOVERY_ARM}_recovery_20261103_01/.checkpoint-cache}"
export FVTR_FULL_MODEL_RECEIPT=unused_for_diagnostic
export TASK_MODE=diagnose SOURCE_POINTER=final RESUME=0 RECOVERY_PROBE_PREPARE=1
export SCANNET_PREPARE=0 MVS_PREPARE=0
unset FULL_INIT_SOURCE_ROOT FULL_INIT_MIRROR_ROOT EXPERIMENT_RECIPE EXPERIMENT_BUILD
exec bash "${SCRIPT_DIR}/train_baseline.sh"
