"""Supervise a CPU command and all-card NPU activity, with optional dual logs."""

import argparse
import json
import math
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


def check_activity(holder, out, stopping, stale_seconds):
    if stopping():
        raise InterruptedError("CPU job interrupted")
    if holder is None:
        return
    if holder.poll() is not None:
        raise RuntimeError(f"NPU keepalive exited during CPU work: {holder.returncode}")
    health = json.loads((out / "keepalive/status.json").read_text(encoding="utf-8"))
    if health["phase"] != "active" or time.time() - health["unix_time"] > stale_seconds:
        raise RuntimeError("NPU keepalive health or heartbeat failed")


def finalize_while_active(finalize, seconds, check):
    """Bound network finalization while continuing all-card health supervision.

    A stuck transport runs only on a daemon thread. On failure the caller must
    release its owned processes and exit, never continue with model startup.
    """
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Publication timeout must be finite and positive")
    deadline = time.monotonic() + seconds
    done = threading.Event()
    errors = []

    def perform():
        try:
            finalize(max(0.001, deadline - time.monotonic()))
        except BaseException as error:  # noqa: BLE001 - transfer thread failures.
            errors.append(error)
        finally:
            done.set()

    check()
    threading.Thread(target=perform, daemon=True).start()
    while True:
        check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("CPU job final publication timed out")
        if done.wait(min(0.2, remaining)):
            check()
            if time.monotonic() > deadline:
                raise TimeoutError("CPU job final publication timed out")
            if errors:
                raise errors[0]
            return


def supervise(
    command,
    holder_command,
    out,
    stopping,
    startup_seconds=330,
    stale_seconds=120,
    *,
    finalize=None,
    publication_seconds=300,
    max_runtime_seconds=0,
):
    if not math.isfinite(max_runtime_seconds) or max_runtime_seconds < 0:
        raise ValueError("CPU runtime limit must be finite and nonnegative")
    if finalize is not None and (
        not math.isfinite(publication_seconds) or publication_seconds <= 0
    ):
        raise ValueError("Publication timeout must be finite and positive")
    holder = child = None
    child_thread = None
    child_started = None
    finalization_attempted = False
    command_label = " ".join(str(part) for part in command[:2])
    threads = []
    code = 70
    try:
        if holder_command is not None:
            holder, thread = launch(holder_command, out / "keepalive.log")
            threads.append(thread)
            deadline = time.monotonic() + startup_seconds
            while not (out / "keepalive/ready.json").exists():
                if stopping():
                    raise InterruptedError(
                        "CPU job interrupted before device readiness"
                    )
                if holder.poll() is not None:
                    raise RuntimeError(
                        f"NPU keepalive startup failed: {holder.returncode}"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError("NPU keepalive readiness timed out")
                time.sleep(0.2)
        child, thread = launch(command, out / "command.log")
        child_thread = thread
        threads.append(thread)
        child_started = time.monotonic()
        last_progress = float("-inf")
        atomic_json(
            out / "status.json",
            dict(phase="running", pid=child.pid, unix_time=time.time()),
        )
        while True:
            check_activity(holder, out, stopping, stale_seconds)
            code = child.poll()
            if code is not None:
                code = code if code >= 0 else 128 - code
                break
            elapsed = time.monotonic() - child_started
            if max_runtime_seconds and elapsed >= max_runtime_seconds:
                raise TimeoutError(
                    f"CPU command timed out after {elapsed:.1f}s "
                    f"(limit {max_runtime_seconds:g}s): {command_label}"
                )
            if elapsed - last_progress >= 30:
                print(
                    f"[cpu stage] elapsed_seconds={elapsed:.1f} "
                    f"command={command_label}",
                    flush=True,
                )
                last_progress = elapsed
            time.sleep(0.5)
        if finalize is not None:
            finalization_attempted = True
            try:
                # Include the child's last stdout bytes before the final copy.
                thread.join(timeout=5)
                if thread.is_alive():
                    raise TimeoutError("CPU command output did not finish draining")
                atomic_json(
                    out / "status.json",
                    dict(
                        phase="publishing",
                        command_phase="complete" if code == 0 else "failed",
                        exit_code=code,
                        unix_time=time.time(),
                    ),
                )
                print(
                    f"[cpu stage] final publication command_exit_code={code} "
                    f"timeout_seconds={publication_seconds:g}",
                    flush=True,
                )
                finalize_while_active(
                    finalize,
                    publication_seconds,
                    lambda: check_activity(holder, out, stopping, stale_seconds),
                )
            except BaseException as error:
                try:
                    atomic_json(
                        out / "finalization_failure.json",
                        dict(
                            error=f"{type(error).__name__}: {error}",
                            child_exit_code=code,
                            unix_time=time.time(),
                        ),
                    )
                except OSError as record_error:
                    print(
                        f"Cannot save CPU finalization failure: {record_error}",
                        flush=True,
                    )
                if code == 0:
                    raise
                print(
                    f"CPU job finalization also failed (child exit {code} preserved): {error}",
                    flush=True,
                )
    except BaseException as error:
        # Finish the owned CPU process before sealing its failure logs. The NPU
        # holder stays active through this one bounded publication attempt.
        try:
            stop_process(child)
            if child_thread is not None:
                child_thread.join(timeout=5)
        except Exception as cleanup_error:
            print(f"CPU failure log drain failed: {cleanup_error}", flush=True)
        try:
            atomic_json(
                out / "status.json",
                dict(
                    phase="failed",
                    error=f"{type(error).__name__}: {error}",
                    exit_code=code if code is not None and code != 0 else 70,
                    command=command_label,
                    elapsed_seconds=(
                        time.monotonic() - child_started
                        if child_started is not None
                        else None
                    ),
                    unix_time=time.time(),
                ),
            )
        except OSError as record_error:
            print(f"Cannot save CPU failure status: {record_error}", flush=True)
        if finalize is not None and not finalization_attempted and holder is not None:
            try:
                check_activity(holder, out, stopping, stale_seconds)
                finalization_attempted = True
                finalize_while_active(
                    finalize,
                    publication_seconds,
                    lambda: check_activity(holder, out, stopping, stale_seconds),
                )
            except BaseException as publication_error:
                print(
                    "CPU failure publication also failed; preserving original error: "
                    f"{publication_error}",
                    flush=True,
                )
        raise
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


def keepalive_enabled(out, *, disabled=False):
    """An explicit allocation policy can disable future waiters without touching inference."""
    if disabled:
        return False
    policy = out.parent / "cpu_wait_policy.json"
    if not policy.is_file():
        return True
    value = json.loads(policy.read_text(encoding="utf-8"))
    if value != {
        "schema": "fvtr-cpu-wait-policy-v1",
        "directory": str(out.parent.resolve()),
        "keepalive": False,
    }:
        raise ValueError("CPU wait policy must explicitly disable this exact directory")
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--directory", required=True)
    p.add_argument("--root", action="append", default=[])
    p.add_argument("--active-seconds", type=float, default=2.0)
    p.add_argument("--period-seconds", type=float, default=2.0)
    p.add_argument("--matrix-size", type=int, default=4096)
    p.add_argument("--publication-timeout-seconds", type=float, default=300)
    p.add_argument("--max-runtime-seconds", type=float, default=0)
    p.add_argument("--no-keepalive", action="store_true")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command or (a.root and len(set(a.root)) != 2):
        p.error("Require a command and either zero or exactly two log roots")
    if (
        not math.isfinite(a.publication_timeout_seconds)
        or a.publication_timeout_seconds <= 0
    ):
        p.error("Publication timeout must be finite and positive")
    if not math.isfinite(a.max_runtime_seconds) or a.max_runtime_seconds < 0:
        p.error("CPU runtime limit must be finite and nonnegative")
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
    if not keepalive_enabled(out, disabled=a.no_keepalive):
        holder = None
        print("CPU-only wait: NPU keepalive explicitly disabled", flush=True)
    code = 70
    atomic_json(out / "status.json", dict(phase="starting", unix_time=time.time()))
    try:
        if publisher:
            publisher.start()
        code = supervise(
            command,
            holder,
            out,
            lambda: stop or os.getppid() != parent_pid,
            finalize=publisher.close if publisher else None,
            publication_seconds=a.publication_timeout_seconds,
            max_runtime_seconds=a.max_runtime_seconds,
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
        try:
            # Keep command/elapsed diagnostics already sealed before release.
            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            if status.get("phase") != "failed":
                atomic_json(
                    out / "status.json",
                    dict(
                        phase="failed",
                        error=str(error),
                        exit_code=code,
                        unix_time=time.time(),
                    ),
                )
        except (OSError, ValueError) as record_error:
            print(f"Cannot save CPU supervisor failure: {record_error}", flush=True)
        raise
    finally:
        if publisher:
            # Final publication was supervised before device release. Never start
            # another unbounded network wait with all NPUs already released.
            publisher.stop_event.set()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
