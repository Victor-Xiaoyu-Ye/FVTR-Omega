"""Keep every allocated NPU active during CPU work; release before training."""

import argparse
import gc
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.keepalive_release import release_workers, stop_requested


def worker(a, stopping):
    if stopping() or os.getppid() != a.parent_pid:
        return
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    device = a.worker_device
    if device >= torch.npu.device_count():
        raise ValueError(f"Requested NPU {device} is not visible")
    torch.npu.set_device(device)
    target = f"npu:{device}"
    reservation = torch.zeros(a.mib * 1024**2, dtype=torch.uint8, device=target)
    left = torch.full(
        (a.matrix_size, a.matrix_size), 0.01, dtype=torch.float16, device=target
    )
    right, result = torch.empty_like(left), torch.empty_like(left)
    right.fill_(0.01)
    iterations, cycles = 0, 0
    out = Path(a.directory)
    try:
        while not stopping() and os.getppid() == a.parent_pid:
            start = time.monotonic()
            # A heartbeat is recorded only after actual kernels synchronize.
            while True:
                torch.mm(left, right, out=result)
                torch.npu.synchronize()
                iterations += 1
                if stopping() or time.monotonic() - start >= a.active_seconds:
                    break
            cycles += 1
            value = dict(
                phase="active",
                device=device,
                pid=os.getpid(),
                iterations=iterations,
                cycles=cycles,
                unix_time=time.time(),
                active_seconds=a.active_seconds,
                period_seconds=a.period_seconds,
                mib_reserved=a.mib,
                matrix_size=a.matrix_size,
            )
            atomic_json(out / "status.json", value)
            if cycles == 1:
                atomic_json(out / "ready.json", value)
            while not stopping() and os.getppid() == a.parent_pid:
                remaining = a.period_seconds - (time.monotonic() - start)
                if remaining <= 0:
                    break
                time.sleep(min(0.2, remaining))
    finally:
        del reservation, left, right, result
        gc.collect()


def check_workers(processes, directory, stale_seconds):
    """Readiness and health require fresh, synchronized work from every NPU."""
    rows = []
    for device, process in enumerate(processes):
        if process.poll() is not None:
            raise RuntimeError(f"NPU {device} worker exited with {process.returncode}")
        path = Path(directory) / f"device{device}/status.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if (
            row["phase"] != "active"
            or row.get("iterations", 0) < 1
            or row.get("device") != device
        ):
            raise RuntimeError(f"NPU {device} did not report completed computation")
        if time.time() - row["unix_time"] > stale_seconds:
            raise TimeoutError(f"NPU {device} compute heartbeat is stale")
        rows.append(row)
    return rows


def supervise(a, stopping):
    out = Path(a.directory)
    if (out / "ready.json").exists() or any(out.glob("device*")):
        raise ValueError(
            "Keepalive directory already used; use a fresh attempt directory"
        )
    processes, logs = [], []
    ready = False
    last_print = 0
    deadline = time.monotonic() + a.startup_seconds
    try:
        for device in range(a.devices):
            log = (out / f"device{device}.log").open("w", encoding="utf-8")
            logs.append(log)
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--devices",
                str(a.devices),
                "--worker-device",
                str(device),
                "--mib",
                str(a.mib),
                "--matrix-size",
                str(a.matrix_size),
                "--active-seconds",
                str(a.active_seconds),
                "--period-seconds",
                str(a.period_seconds),
                "--parent-pid",
                str(os.getpid()),
                "--directory",
                str(out / f"device{device}"),
            ]
            processes.append(
                subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            )
        while not stopping() and os.getppid() == a.parent_pid:
            try:
                rows = check_workers(processes, out, a.stale_seconds)
            except Exception:
                if stopping():
                    break
                raise
            if ready and len(rows) != a.devices:
                raise RuntimeError("An active NPU worker lost its heartbeat file")
            if len(rows) == a.devices:
                value = dict(
                    phase="active",
                    pid=os.getpid(),
                    devices=a.devices,
                    unix_time=time.time(),
                    mode="gemm",
                    workers=rows,
                )
                atomic_json(out / "status.json", value)
                if not ready:
                    atomic_json(out / "ready.json", value)
                    ready = True
                if time.monotonic() - last_print >= 30:
                    age = max(0.0, max(time.time() - row["unix_time"] for row in rows))
                    print(
                        f"NPU keepalive: active={len(rows)}/{a.devices}, "
                        f"heartbeat_age_max={age:.1f}s, mode=gemm",
                        flush=True,
                    )
                    try:
                        smi = subprocess.run(
                            ["npu-smi", "info"],
                            capture_output=True,
                            text=True,
                            timeout=10,
                            check=False,
                        )
                        (out / "npu-smi.txt").write_text(
                            smi.stdout + smi.stderr, encoding="utf-8"
                        )
                        if smi.returncode != 0:
                            print(
                                f"NPU utilization query failed (exit_code={smi.returncode}): "
                                + smi.stdout
                                + smi.stderr,
                                flush=True,
                            )
                    except (OSError, subprocess.TimeoutExpired) as error:
                        print(f"NPU utilization query unavailable: {error}", flush=True)
                    last_print = time.monotonic()
            if not ready and time.monotonic() >= deadline:
                raise TimeoutError("Not all NPU workers completed startup kernels")
            time.sleep(0.5)
    finally:
        original_error = sys.exc_info()[0] is not None
        try:
            release_workers(processes, out)
        except Exception as error:
            if not original_error:
                raise
            print(f"NPU cleanup also failed: {error}", flush=True)
        finally:
            for log in logs:
                log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--directory", required=True)
    p.add_argument("--parent-pid", type=int, required=True)
    p.add_argument("--worker-device", type=int)
    p.add_argument("--matrix-size", type=int, default=4096)
    p.add_argument("--active-seconds", type=float, default=2.0)
    p.add_argument("--period-seconds", type=float, default=2.0)
    p.add_argument("--startup-seconds", type=float, default=300)
    p.add_argument("--stale-seconds", type=float, default=120)
    a = p.parse_args()
    if (
        a.devices < 1
        or not 1 <= a.mib <= 4096
        or not 64 <= a.matrix_size <= 4096
        or not 0 < a.active_seconds <= a.period_seconds <= 30
        or a.stale_seconds <= a.period_seconds
        or a.startup_seconds <= 0
        or (a.worker_device is not None and not 0 <= a.worker_device < a.devices)
    ):
        p.error("Invalid device, memory, matrix or activity/heartbeat limits")
    out = Path(a.directory)
    out.mkdir(parents=True, exist_ok=True)
    stop = False
    last_stop_poll = float("-inf")

    def stopping():
        nonlocal stop, last_stop_poll
        # The GEMM loop calls this for every kernel; poll disk at most 5 Hz.
        now = time.monotonic()
        if not stop and now - last_stop_poll >= 0.2:
            stop = stop_requested(out)
            last_stop_poll = now
        return stop

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    failed = False
    try:
        if a.worker_device is None:
            supervise(a, stopping)
        else:
            worker(a, stopping)
    except Exception as error:
        failed = True
        atomic_json(
            out / "status.json",
            dict(phase="failed", error=str(error), unix_time=time.time()),
        )
        raise
    finally:
        if not failed:
            atomic_json(
                out / "status.json",
                dict(phase="released", pid=os.getpid(), unix_time=time.time()),
            )
            print("NPU keepalive released", flush=True)


if __name__ == "__main__":
    main()
