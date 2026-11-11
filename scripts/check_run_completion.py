"""Wait for durable full-run completion on every node before the next model."""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.campaign import exchange_gate
from fvtr.training.completion import read_complete, read_measurement_complete


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--exchange-root", required=True)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--backend", default="auto")
    p.add_argument("--measurement", action="store_true")
    p.add_argument("--allow-capacity-limit", action="store_true")
    a = p.parse_args()
    if not math.isfinite(a.timeout) or a.timeout <= 0:
        p.error("timeout must be positive and finite")
    if not 0 <= a.node_rank < a.nodes or a.world < a.nodes or a.world % a.nodes:
        p.error("invalid completion topology")
    storage = Storage(a.backend)
    deadline = time.monotonic() + a.timeout
    try:
        while True:
            try:
                reader = read_measurement_complete if a.measurement else read_complete
                options = {"allow_capacity_limit": True} if a.measurement and a.allow_capacity_limit else {}
                report = reader(storage, a.root, a.world, a.nodes, **options)
                atomic_json(a.output, dict(report, status="local_passed"))
                break
            except Exception as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Run completion not confirmed: {exc}") from exc
                print(f"Run completion not ready: {exc}", flush=True)
                time.sleep(min(15, remaining))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Completion exchange deadline expired")
        exchange_gate(
            storage,
            a.exchange_root,
            report,
            a.node_rank,
            a.nodes,
            a.output,
            remaining,
        )
    except Exception as exc:
        atomic_json(
            a.output,
            dict(schema="fvtr-run-completion-v1", status="failed", error=str(exc)),
        )
        raise
    atomic_json(a.output, report)
    print(
        f"Run completed on all nodes: step={report['step']}, world={a.world}",
        flush=True,
    )


if __name__ == "__main__":
    main()
