#!/usr/bin/env bash
# Retry only an already reviewed native16 final checkpoint, using a fresh MEASURE_ATTEMPT_ID.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
START_STAGE=measure TASK_MODE=train RESUME=0 bash "${SCRIPT_DIR}/train_main16_v17.sh"
