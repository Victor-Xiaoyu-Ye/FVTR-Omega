"""Wait for all nodes' durable pilot outputs before promotion to the next stage."""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.campaign import read_gate, exchange_gate, PromotionRejected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument(
        "--step", type=int, required=True, choices=(64, 200, 1000, 1800, 2000)
    )
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", default="auto")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--exchange-root", required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, required=True)
    a = p.parse_args()
    deadline = time.monotonic() + a.timeout
    storage = Storage(a.backend)
    while True:
        try:
            report = read_gate(
                storage, a.root, a.step, a.world, time.time() - a.started
            )
            atomic_json(a.output, dict(report, status="local_passed"))
            break
        except PromotionRejected as exc:
            atomic_json(a.output, dict(status="failed", step=a.step, error=str(exc)))
            raise
        except Exception as exc:
            if time.monotonic() >= deadline:
                atomic_json(
                    a.output, dict(status="failed", step=a.step, error=str(exc))
                )
                raise
            print(f"Longrun gate not ready: {exc}", flush=True)
            time.sleep(15)
    try:
        exchange_gate(
            storage, a.exchange_root, report, a.node_rank, a.nodes, a.output, a.timeout
        )
    except Exception as exc:
        atomic_json(a.output, dict(status="failed", step=a.step, error=str(exc)))
        raise
    atomic_json(a.output, report)
    print(
        f"Longrun gate passed on all nodes: step={a.step}, world={a.world}", flush=True
    )


if __name__ == "__main__":
    main()
