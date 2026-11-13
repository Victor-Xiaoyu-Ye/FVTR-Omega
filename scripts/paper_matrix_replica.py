"""One GPU/NPU worker. Independent errors cannot deadlock other matrix cells."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "deps", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--da3-bundle")
    p.add_argument("--model", choices=("ours", "omega", "da3"), required=True)
    p.add_argument("--content-hw", type=int, nargs=2, required=True)
    p.add_argument("--views", type=int, choices=(1, 2, 4, 8, 16), required=True)
    p.add_argument("--replica", type=int, required=True)
    p.add_argument("--replicas", type=int, default=8)
    p.add_argument("--device", default="npu", choices=("npu", "cuda", "cpu"))
    p.add_argument("--backend", default="auto")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--cloud-points", type=int, default=50000)
    a = p.parse_args()
    if not 0 <= a.replica < a.replicas or a.replicas > 48:
        p.error("Invalid replica partition")
    from fvtr.paper_eval.runner import run_replica

    run_replica(a)
