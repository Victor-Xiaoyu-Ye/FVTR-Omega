"""Reserve bounded NPU buffers during preparation; exit before model loading."""

import argparse
import gc
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--mib", type=int, default=256)
    p.add_argument("--directory", required=True)
    p.add_argument("--parent-pid", type=int, required=True)
    a = p.parse_args()
    if a.devices < 1 or not 1 <= a.mib <= 4096:
        p.error("Require positive device count and 1..4096 MiB per NPU")
    out = Path(a.directory)
    out.mkdir(parents=True, exist_ok=True)
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    def status(phase, **extra):
        value = dict(
            phase=phase,
            pid=os.getpid(),
            devices=a.devices,
            mib_per_device=a.mib,
            unix_time=time.time(),
            **extra,
        )
        atomic_json(out / "status.json", value)
        return value

    buffers = []
    failed = False
    try:
        status("allocating")
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.device_count() < a.devices:
            raise ValueError("Fewer visible NPUs than requested memory reservations")
        for device in range(a.devices):
            if stop or os.getppid() != a.parent_pid:
                return
            torch.npu.set_device(device)
            buffers.append(
                torch.zeros(a.mib * 1024**2, dtype=torch.uint8, device=f"npu:{device}")
            )
            torch.npu.synchronize()
        atomic_json(out / "ready.json", status("holding"))
        print(f"Preparation memory held: {a.devices} NPUs x {a.mib} MiB", flush=True)
        heartbeat = time.monotonic()
        while not stop and os.getppid() == a.parent_pid:
            time.sleep(0.5)
            if time.monotonic() - heartbeat >= 30:
                status("holding")
                heartbeat = time.monotonic()
    except Exception as exc:
        failed = True
        status("failed", error=str(exc))
        raise
    finally:
        buffers.clear()
        gc.collect()
        # Exiting this dedicated process releases all device contexts and buffers.
        if not failed:
            status("released")
            print("Preparation memory released; holder exiting", flush=True)


if __name__ == "__main__":
    main()
