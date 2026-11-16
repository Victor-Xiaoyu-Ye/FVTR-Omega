"""Queue publication failures retain evidence without inventing quality scores."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def queue():
    path = Path(__file__).resolve().parents[1] / "scripts/run_extra_baselines.py"
    spec = importlib.util.spec_from_file_location("extra_baselines_queue_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_publication_transient_failure_retries_and_keeps_result(queue, tmp_path, monkeypatch):
    result = b'{"status":"complete","quality":{"depth_absrel":0.1}}\n'
    (tmp_path / "cell.json").write_bytes(result)
    attempts, delays = [], []
    remote = "obs://test-bucket/inference/cell"

    def publish(directory, root):
        assert directory == tmp_path and root == remote
        assert (directory / "cell.json").read_bytes() == result
        attempts.append(root)
        if len(attempts) == 1:
            raise OSError("temporary OBS service failure")
        pending = json.loads((directory / "publication.json").read_text())
        assert pending["status"] == "pending"
        assert pending["errors"] == ["OSError: temporary OBS service failure"]

    monkeypatch.setattr(queue, "publish", publish)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    assert queue.publish_bounded(tmp_path, remote, attempts=3) is True
    assert len(attempts) == 2
    assert delays == [1]
    assert json.loads((tmp_path / "publication.json").read_text()) == {
        "status": "published", "root": remote,
    }
    assert (tmp_path / "cell.json").read_bytes() == result


def test_publication_persistent_failure_retains_pending_without_deleting_evidence(queue, tmp_path, monkeypatch):
    result = b'{"status":"complete","quality":{"depth_absrel":0.1}}\n'
    preview = b"existing prediction artifact"
    (tmp_path / "cell.json").write_bytes(result)
    (tmp_path / "prediction.npz").write_bytes(preview)
    attempts, delays = [], []
    remote = "obs://test-bucket/inference/cell"

    def publish(directory, root):
        attempts.append((directory, root))
        raise OSError(f"readback failed {len(attempts)}")

    monkeypatch.setattr(queue, "publish", publish)
    monkeypatch.setattr(queue.time, "sleep", delays.append)
    assert queue.publish_bounded(tmp_path, remote, attempts=3) is False
    assert attempts == [(tmp_path, remote)] * 3
    assert delays == [1, 2]
    assert json.loads((tmp_path / "publication.json").read_text()) == {
        "status": "pending", "root": remote,
        "errors": [f"OSError: readback failed {i}" for i in (1, 2, 3)],
    }
    assert (tmp_path / "cell.json").read_bytes() == result
    assert (tmp_path / "prediction.npz").read_bytes() == preview


def test_partial_worker_startup_failure_is_complete_failed_cell_not_quality(queue, tmp_path, monkeypatch):
    launched = []

    class FinishedWorker:
        returncode = 0

        def poll(self):
            return self.returncode

    def start(command, **kwargs):
        if len(launched) == 3:
            raise OSError("worker launch unavailable")
        launched.append(command)
        return FinishedWorker()

    monkeypatch.setattr(queue.subprocess, "Popen", start)
    monkeypatch.setattr(queue.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    monkeypatch.setattr(sys, "argv", [str(queue.__file__), "--assets", str(tmp_path / "assets"),
                                    "--data-sha256", "a" * 64, "--source-root", str(tmp_path / "source"),
                                    "--output", str(tmp_path / "output"), "--models", "mapanything",
                                    "--views", "4"])
    queue.main()
    cell = tmp_path / "output/r1752x1168_4v_mapanything"
    summary = json.loads((cell / "cell.json").read_text())
    assert summary["status"] == "failed"
    assert summary["quality"] is None and summary["timing"] is None
    reports = [json.loads((cell / f"replica{i}/result.json").read_text()) for i in range(8)]
    assert [report["replica"] for report in reports] == list(range(8))
    assert all(report["status"] == "failed" for report in reports)
    assert all("worker launch unavailable" in report["error"] for report in reports)
    assert [report["exit_code"] for report in reports] == [0, 0, 0, None, None, None, None, None]
    complete = json.loads((tmp_path / "output/complete.json").read_text())
    assert complete["status"] == "queue_finished"
    assert complete["pending_publications"] == []
