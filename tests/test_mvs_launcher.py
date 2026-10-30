"""Run the real shell state machine with harmless child commands."""

import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
BASH = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash")


def setup(tmp_path, dataset="mvs_synth"):
    scannet = dataset == "scannetpp"
    launcher = "train_scannetpp_v11.sh" if scannet else "train_mvs_synth_v11.sh"
    prepare_flag = "SCANNET_PREPARE" if scannet else "MVS_PREPARE"
    cluster = tmp_path / "scripts/cluster"
    cluster.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/cluster" / launcher, cluster / "entry.sh")
    (cluster / "train_baseline.sh").write_text(
        f'echo "train:$RESUME:$STOP_AFTER:${prepare_flag}" >> "$TEST_EVENTS"\n'
    )
    (tmp_path / "scripts/run_cpu_job.py").write_text("""
step=""; previous=""; action=""
for arg in "$@"; do
 [[ "$previous" != --step ]] || step="$arg"
 case "$arg" in
  */check_longrun_gate.py) action=gate ;;
  */check_longrun_approval.py) action=approval ;;
  */check_run_completion.py) action=complete ;;
  */build_mvs_report.py|*/build_scannet_report.py) action=report ;;
 esac
 previous="$arg"
done
echo "$action:$step" >> "$TEST_EVENTS"
[[ "${FAIL_ACTION:-}" != "$action:$step" ]] || exit 19
""")
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(
            ("FVTR_", "MVS_", "SCANNET_", "EXPERIMENT_", "SOURCE_", "FULL_INIT_")
        ):
            env.pop(key)
    env.update(
        PYTHON_BIN="/usr/bin/bash",
        OUTPUT_URL="/output",
        OWNER_ROOT="obs://test/owner",
        CAMPAIGN_ID="test",
        NNODES="3",
        NPROC_PER_NODE="8",
        NODE_RANK="0",
        RUN_NAME="scannetpp_v11_native_test" if scannet else "mvs_synth_v11_1080p_test",
        AUTO_CONTINUE="1",
        START_STAGE="pilot",
        TASK_MODE="train",
        RESUME="0",
        FVTR_RUN_DIR=(tmp_path / "run").as_posix(),
        TEST_EVENTS=(tmp_path / "events").as_posix(),
    )
    return cluster / "entry.sh", env


def invoke(script, env):
    result = subprocess.run(
        [BASH, script.as_posix()], env=env, capture_output=True, text=True, timeout=30
    )
    events = Path(env["TEST_EVENTS"])
    return result, events.read_text().splitlines() if events.exists() else []


def test_full_chain_and_quality_failure_keeps_review(tmp_path):
    script, env = setup(tmp_path)
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    expected = [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
        "report:",
    ]
    assert events == expected
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:1000"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == expected


def test_failed_pilot_blocks_training_and_missing_completion_blocks_report(tmp_path):
    script, env = setup(tmp_path)
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["train:0:64:1", "gate:64"]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(START_STAGE="review", FAIL_ACTION="complete:")
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["complete:"]


def test_nonleader_does_not_race_report_publication(tmp_path):
    script, env = setup(tmp_path)
    env.update(START_STAGE="review", NODE_RANK="2")
    result, events = invoke(script, env)
    assert result.returncode == 0 and events == ["complete:"]
