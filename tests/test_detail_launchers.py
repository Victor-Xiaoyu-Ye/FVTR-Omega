"""Run real Bash orchestration with fake children, including failure gates."""

from pathlib import Path
import shutil

from test_mvs_launcher import ROOT, setup, invoke


def detail_setup(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/train_detail_v12.sh", script)
    env.update(RUN_NAME="scannetpp_detail_v12_control_test", DETAIL_ARM="control")
    return script, env


def test_detail_arm_checks_and_automatic_exact_resume(tmp_path):
    script, env = detail_setup(tmp_path)
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
        "report:",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["train:0:64:1", "gate:64"]
    Path(env["TEST_EVENTS"]).unlink()
    env["DETAIL_ARM"] = "unknown"
    result, events = invoke(script, env)
    assert result.returncode == 2 and not events


def test_detail_suite_full_allocation_order_and_no_silent_restart(tmp_path):
    script, env = detail_setup(tmp_path)
    shutil.copyfile(ROOT / "scripts/cluster/train_detail_suite.sh", script)
    entry = script.parent / "train_detail_v12.sh"
    entry.write_text(
        'echo "arm:$DETAIL_ARM:$START_STAGE:$RESUME:$NNODES:$NPROC_PER_NODE" >> "$TEST_EVENTS"\n[[ "$DETAIL_ARM" != "${FAIL_ARM:-}" ]] || exit 23\n'
    )
    env.update(
        SUITE_ID="test", SUITE_RUN_BASE=(tmp_path / "runs").as_posix(), NODE_RANK="1"
    )
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        item
        for arm in ("control", "loss", "skip", "combined")
        for item in (f"arm:{arm}:pilot:0:3:8", "complete:")
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(
        SUITE_START_ARM="skip",
        SUITE_START_STAGE="train",
        SUITE_RESUME="1",
        FAIL_ARM="skip",
    )
    result, events = invoke(script, env)
    assert result.returncode == 23 and events == ["arm:skip:train:1:3:8"]
