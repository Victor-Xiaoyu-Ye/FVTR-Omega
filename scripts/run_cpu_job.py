"""Supervise a CPU command and all-card NPU activity, with optional dual logs."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.io.keepalive_release import release_holder


def stop_process(process, grace=20):
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        # The process can finish between poll() and the signal.
        process.wait()
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def launch(command, path):
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name == "posix",
    )

    def tee():
        with path.open("w", encoding="utf-8") as stream:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
        process.stdout.close()

    thread = threading.Thread(target=tee, daemon=True)
    thread.start()
    return process, thread


def supervise(
    command, holder_command, out, stopping, startup_seconds=330, stale_seconds=120
):
    holder = child = None
    threads = []
    code = 70
    try:
        holder, thread = launch(holder_command, out / "keepalive.log")
        threads.append(thread)
        deadline = time.monotonic() + startup_seconds
        while not (out / "keepalive/ready.json").exists():
            if stopping():
                raise InterruptedError("CPU job interrupted before device readiness")
            if holder.poll() is not None:
                raise RuntimeError(f"NPU keepalive startup failed: {holder.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError("NPU keepalive readiness timed out")
            time.sleep(0.2)
        child, thread = launch(command, out / "command.log")
        threads.append(thread)
        atomic_json(
            out / "status.json",
            dict(phase="running", pid=child.pid, unix_time=time.time()),
        )
        while True:
            if stopping():
                raise InterruptedError("CPU job interrupted")
            if holder.poll() is not None:
                raise RuntimeError(
                    f"NPU keepalive exited during CPU work: {holder.returncode}"
                )
            health = json.loads(
                (out / "keepalive/status.json").read_text(encoding="utf-8")
            )
            if (
                health["phase"] != "active"
                or time.time() - health["unix_time"] > stale_seconds
            ):
                raise RuntimeError("NPU keepalive health or heartbeat failed")
            code = child.poll()
            if code is not None:
                code = code if code >= 0 else 128 - code
                break
            time.sleep(0.5)
    finally:
        original_error = sys.exc_info()[0] is not None
        cleanup_errors = []
        try:
            stop_process(child)
        except Exception as error:
            cleanup_errors.append(error)
        try:
            if holder is not None:
                release_holder(holder, out / "keepalive")
        except Exception as error:
            cleanup_errors.append(error)
        for thread in threads:
            thread.join(timeout=5)
        if cleanup_errors:
            for error in cleanup_errors:
                print(f"CPU job cleanup failed: {error}", flush=True)
            if not original_error and code == 0:
                raise cleanup_errors[0]
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--directory", required=True)
    p.add_argument("--root", action="append", default=[])
    p.add_argument("--active-seconds", type=float, default=2.0)
    p.add_argument("--period-seconds", type=float, default=2.0)
    p.add_argument("--matrix-size", type=int, default=4096)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command or (a.root and len(set(a.root)) != 2):
        p.error("Require a command and either zero or exactly two log roots")
    out = Path(a.directory)
    if out.exists() and any(out.iterdir()):
        p.error("Use a fresh CPU-job log directory")
    out.mkdir(parents=True, exist_ok=True)
    stop = False
    parent_pid = os.getppid()

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    publisher = Publisher(out, a.root) if a.root else None
    holder = [
        sys.executable,
        str(Path(__file__).with_name("hold_npu_memory.py")),
        "--devices",
        str(a.devices),
        "--mib",
        str(a.mib),
        "--directory",
        str(out / "keepalive"),
        "--parent-pid",
        str(os.getpid()),
        "--active-seconds",
        str(a.active_seconds),
        "--period-seconds",
        str(a.period_seconds),
        "--matrix-size",
        str(a.matrix_size),
    ]
    code = 70
    atomic_json(out / "status.json", dict(phase="starting", unix_time=time.time()))
    try:
        if publisher:
            publisher.start()
        code = supervise(
            command, holder, out, lambda: stop or os.getppid() != parent_pid
        )
        atomic_json(
            out / "status.json",
            dict(
                phase="complete" if code == 0 else "failed",
                exit_code=code,
                unix_time=time.time(),
            ),
        )
    except Exception as error:
        atomic_json(
            out / "status.json",
            dict(
                phase="failed", error=str(error), exit_code=code, unix_time=time.time()
            ),
        )
        raise
    finally:
        if publisher:
            publisher.close()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
