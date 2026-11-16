"""Dedicated allocations can wait on CPU without changing legacy device policy."""

import json
import sys
from unittest.mock import Mock

import pytest
from test_cluster_inputs import script

from fvtr.io.artifacts import atomic_json


def test_no_keepalive_policy_is_explicit_and_directory_scoped(tmp_path):
    module = script("run_cpu_job.py")
    out = tmp_path / "prepare_model"
    assert module.keepalive_enabled(out)
    assert not module.keepalive_enabled(out, disabled=True)
    policy = {
        "schema": "fvtr-cpu-wait-policy-v1",
        "directory": str(tmp_path.resolve()),
        "keepalive": False,
    }
    atomic_json(tmp_path / "cpu_wait_policy.json", policy)
    assert not module.keepalive_enabled(out)
    policy["directory"] = str(tmp_path / "different_allocation")
    atomic_json(tmp_path / "cpu_wait_policy.json", policy)
    with pytest.raises(ValueError, match="exact directory"):
        module.keepalive_enabled(out)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_no_holder_launch_or_release_preserves_command_exit(
    tmp_path, monkeypatch, exit_code
):
    module = script("run_cpu_job.py")
    child = Mock(pid=456, poll=Mock(return_value=exit_code))
    tee = Mock(is_alive=Mock(return_value=False))
    launch = Mock(return_value=(child, tee))
    release = Mock(side_effect=AssertionError("No holder may be constructed"))
    finalize = Mock()
    monkeypatch.setattr(module, "launch", launch)
    monkeypatch.setattr(module, "release_holder", release)
    monkeypatch.setattr(module, "stop_process", Mock())
    assert (
        module.supervise(["cpu"], None, tmp_path, lambda: False, finalize=finalize)
        == exit_code
    )
    launch.assert_called_once_with(["cpu"], tmp_path / "command.log")
    release.assert_not_called()
    finalize.assert_called_once()
    assert not (tmp_path / "keepalive").exists()


def test_cpu_only_real_command_and_timeout_are_still_supervised(tmp_path, monkeypatch):
    module = script("run_cpu_job.py")
    release = Mock(side_effect=AssertionError("No NPU holder"))
    monkeypatch.setattr(module, "release_holder", release)
    assert (
        module.supervise(
            [sys.executable, "-c", "print('CPU wait only', flush=True)"],
            None,
            tmp_path,
            lambda: False,
            max_runtime_seconds=5,
        )
        == 0
    )
    assert "CPU wait only" in (tmp_path / "command.log").read_text()
    launched = []
    original = module.launch

    def track(*args):
        result = original(*args)
        launched.append(result[0])
        return result

    monkeypatch.setattr(module, "launch", track)
    with pytest.raises(TimeoutError, match="CPU command timed out"):
        module.supervise(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            None,
            tmp_path,
            lambda: False,
            max_runtime_seconds=0.1,
        )
    assert len(launched) == 1 and launched[0].poll() is not None
    assert json.loads((tmp_path / "status.json").read_text())["phase"] == "failed"
    release.assert_not_called()
