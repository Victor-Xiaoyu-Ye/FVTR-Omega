"""Cooperative, bounded release of the NPU keepalive process tree.

The normal path sends no signals: each owner asks its children to stop, then
waits for process exit and a matching release receipt. Escalation is cleanup,
never proof that it is safe to start the next model.
"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from .artifacts import atomic_json


STOP_FILE = "stop.request.json"
WORKER_RELEASE_SECONDS = 120
HOLDER_RELEASE_SECONDS = 180
TERM_SECONDS = 10
KILL_SECONDS = 5


def stop_requested(directory):
    return (Path(directory) / STOP_FILE).is_file()


def _request(directory, process):
    atomic_json(
        Path(directory) / STOP_FILE,
        dict(pid=process.pid, requester_pid=os.getpid(), unix_time=time.time()),
    )


def _wait_all(processes, rows, seconds):
    deadline = time.monotonic() + seconds
    for process, row in zip(processes, rows):
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
        except OSError as error:
            row["error"].append(f"wait: {error}")


def _signal(process, row, *, kill=False, group=False):
    row["forced"] = True
    action = "kill" if kill else "terminate"
    row["actions"].append(action)
    try:
        if group and os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL if kill else signal.SIGTERM)
        elif kill:
            process.kill()
        else:
            process.terminate()
    except ProcessLookupError:
        # A child can exit between poll() and signaling. Still reap every child.
        pass
    except OSError as error:
        row["error"].append(f"{action}: {error}")


def _receipt(directory, process, row):
    try:
        path = Path(directory) / "status.json"
        if path.stat().st_size > 128 * 1024:
            raise ValueError("Oversized keepalive receipt")
        status = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(status, dict):
            raise ValueError("Keepalive receipt is not an object")
        row["last_status"] = status
        if status.get("phase") != "released" or status.get("pid") != process.pid:
            raise ValueError("Missing released phase or mismatched process PID")
    except (OSError, ValueError) as error:
        row["error"].append(f"release receipt: {error}")
    row["returncode"] = process.poll()
    if row["returncode"] != 0:
        row["error"].append(f"process exit code: {row['returncode']}")
    if row["forced"]:
        row["error"].append(
            "cooperative release timed out; forced cleanup was required"
        )


def release_workers(processes, directory, grace=WORKER_RELEASE_SECONDS):
    """Stop all device workers concurrently; a bad child cannot skip siblings."""
    out = Path(directory)
    started = time.monotonic()
    rows = [
        dict(device=i, pid=p.pid, forced=False, actions=[], error=[])
        for i, p in enumerate(processes)
    ]
    for process, row in zip(processes, rows):
        if process.poll() is None:
            try:
                _request(out / f"device{row['device']}", process)
            except OSError as error:
                row["error"].append(f"stop request: {error}")
    _wait_all(processes, rows, grace)
    for process, row in zip(processes, rows):
        if process.poll() is None:
            _signal(process, row)
    _wait_all(processes, rows, TERM_SECONDS)
    for process, row in zip(processes, rows):
        if process.poll() is None:
            _signal(process, row, kill=True)
    _wait_all(processes, rows, KILL_SECONDS)
    for process, row in zip(processes, rows):
        _receipt(out / f"device{row['device']}", process, row)
    failed = any(row["error"] for row in rows)
    report = dict(
        phase="failed" if failed else "released",
        pid=os.getpid(),
        unix_time=time.time(),
        seconds=time.monotonic() - started,
        workers=rows,
    )
    atomic_json(out / "release.json", report)
    if failed:
        raise RuntimeError(
            "NPU workers did not release cleanly; refusing model startup: "
            + json.dumps(rows, ensure_ascii=False)
        )
    return report


def release_holder(process, directory, grace=HOLDER_RELEASE_SECONDS):
    """Let the holder own worker shutdown before any emergency group signal."""
    out = Path(directory)
    started = time.monotonic()
    row = dict(pid=process.pid, forced=False, actions=[], error=[])
    if process.poll() is None:
        try:
            _request(out, process)
        except OSError as error:
            row["error"].append(f"stop request: {error}")
    _wait_all([process], [row], grace)
    if process.poll() is None:
        _signal(process, row, group=True)
        _wait_all([process], [row], TERM_SECONDS)
    if process.poll() is None:
        _signal(process, row, kill=True, group=True)
        _wait_all([process], [row], KILL_SECONDS)
    _receipt(out, process, row)
    if row["error"] and os.name == "posix":
        # The leader may already have failed while device descendants remain.
        # We own this new-session group. Cleanup must not bless a failed release.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as error:
            row["error"].append(f"emergency group cleanup: {error}")
    report = dict(
        row,
        phase="failed" if row["error"] else "released",
        unix_time=time.time(),
        seconds=time.monotonic() - started,
    )
    atomic_json(out / "holder_release.json", report)
    if row["error"]:
        raise RuntimeError("NPU keepalive release failed: " + json.dumps(report))
    return report
