"""Exercise actual v10 shell routing without hardware or network side effects."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and Path("C:/Program Files/Git/bin/bash.exe").is_file():
    BASH = "C:/Program Files/Git/bin/bash.exe"
pytestmark = pytest.mark.skipif(not BASH, reason="Bash is required")


def workspace(tmp_path, entry):
    cluster = tmp_path / "scripts" / "cluster"
    cluster.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts" / "cluster" / entry, cluster / entry)
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("FVTR_", "SUITE_", "EXPERIMENT_", "MEASURE_", "SOURCE_")):
            env.pop(key)
    env.update(
        PYTHON_BIN="/usr/bin/bash",
        PYTHONPATH="",
        OUTPUT_URL="/output",
        OWNER_ROOT="obs://test/owner",
        NNODES="3",
        NPROC_PER_NODE="8",
        NODE_RANK="1",
        TEST_EVENTS=(tmp_path / "events.txt").as_posix(),
        CAMPAIGN_ID="test",
        RUN_NAME="dl3dv_upsampling_v10_lr2_test",
        FVTR_RUN_DIR=(tmp_path / "run").as_posix(),
        EXPERIMENT_ARM="lr2",
        TASK_MODE="train",
        AUTO_CONTINUE="0",
        START_STAGE="pilot",
        RESUME="0",
    )
    return cluster, env


def invoke(script, env):
    result = subprocess.run(
        [BASH, script.as_posix()], env=env, capture_output=True, text=True, timeout=30
    )
    path = Path(env["TEST_EVENTS"])
    return result, path.read_text().splitlines() if path.exists() else []


def test_stage_sequence_checks_and_stops_after_gate_failure(tmp_path):
    cluster, env = workspace(tmp_path, "train_upsampling_v10.sh")
    (cluster / "train_baseline.sh").write_text(
        'echo "train:$EXPERIMENT_ARM:$RESUME:$STOP_AFTER" >> "$TEST_EVENTS"\n'
    )
    (tmp_path / "scripts/run_cpu_job.py").write_text(
        'previous=""; step=""\n'
        'for arg in "$@"; do\n'
        ' if [[ "$previous" == --step ]]; then step="$arg"; fi\n'
        ' previous="$arg"\ndone\n'
        'echo "gate:$step" >> "$TEST_EVENTS"\n'
        '[[ "${FAIL_GATE:-}" != "$step" ]] || exit 19\n'
    )
    (tmp_path / "scripts/check_longrun_approval.py").write_text(
        'echo approved >> "$TEST_EVENTS"\n'
    )
    env["AUTO_CONTINUE"] = "1"
    result, events = invoke(cluster / "train_upsampling_v10.sh", env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "train:lr2:0:64",
        "gate:64",
        "train:lr2:1:1000",
        "gate:1000",
        "approved",
        "train:lr2:1:0",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_GATE"] = "64"
    result, events = invoke(cluster / "train_upsampling_v10.sh", env)
    assert result.returncode == 19
    assert events == ["train:lr2:0:64", "gate:64"]


def test_suite_isolates_arms_and_checks_completion(tmp_path):
    cluster, env = workspace(tmp_path, "train_upsampling_suite.sh")
    env.update(SUITE_ID="test", SUITE_RUN_BASE="/cache/test-runs")
    (cluster / "train_upsampling_v10.sh").write_text(
        'echo "train:$EXPERIMENT_ARM:$RUN_NAME:$START_STAGE:$RESUME:$AUTO_CONTINUE" >> "$TEST_EVENTS"\n'
    )
    (tmp_path / "scripts/run_cpu_job.py").write_text(
        'echo complete >> "$TEST_EVENTS"\n[[ "${FAIL_COMPLETE:-0}" == 0 ]] || exit 23\n'
    )
    result, events = invoke(cluster / "train_upsampling_suite.sh", env)
    assert result.returncode == 0, result.stderr
    expected = []
    for arm in ("lr2", "lr_multi", "hr1", "hr2"):
        expected += [
            f"train:{arm}:dl3dv_upsampling_v10_{arm}_test:pilot:0:1",
            "complete",
        ]
    assert events == expected
    Path(env["TEST_EVENTS"]).unlink()
    env.update(SUITE_START_ARM="hr1", SUITE_START_STAGE="soak", SUITE_RESUME="1")
    result, events = invoke(cluster / "train_upsampling_suite.sh", env)
    assert result.returncode == 0, result.stderr
    assert events[0].endswith(":soak:1:1")
    assert events[2].endswith(":pilot:0:1")
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_COMPLETE"] = "1"
    result, events = invoke(cluster / "train_upsampling_suite.sh", env)
    assert result.returncode == 23
    assert len(events) == 2


def test_measurement_pins_trained_weights_and_reuses_inputs(tmp_path):
    cluster, env = workspace(tmp_path, "measure_upsampling_v10.sh")
    env.pop("RUN_NAME")
    env.update(EXPERIMENT_ARM="hr1", SOURCE_RUN_NAME="dl3dv_upsampling_v10_hr1_test")
    (cluster / "train_baseline.sh").write_text(
        'echo "$TASK_MODE:$RESUME:$EXPERIMENT_BUILD:$SOURCE_POINTER:$MEASURE_WARMUP:$MEASURE_ITERATIONS" >> "$TEST_EVENTS"\n'
        'echo "$CONFIG" >> "$TEST_EVENTS"\n'
        'echo "$MEASURE_SOURCE_ROOT" >> "$TEST_EVENTS"\n'
    )
    result, events = invoke(cluster / "measure_upsampling_v10.sh", env)
    assert result.returncode == 0, result.stderr
    assert events[0] == "measure:0:0:final:20:100"
    assert events[1].endswith("/configs/dl3dv_upsampling_v10_hr1.yaml")
    assert events[2] == "obs://test/owner/fvtr_omega/runs/dl3dv_upsampling_v10_hr1_test"
    Path(env["TEST_EVENTS"]).unlink()
    env["SOURCE_RUN_NAME"] = "dl3dv_upsampling_v10_lr2_wrong"
    result, events = invoke(cluster / "measure_upsampling_v10.sh", env)
    assert result.returncode != 0 and not events
