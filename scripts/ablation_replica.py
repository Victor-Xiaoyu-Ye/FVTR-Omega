"""Matched native-resolution ablation evaluation, one independent device worker."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training-config", "source-receipt", "cache", "deps", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--content-hw", type=int, nargs=2, default=[1168, 1752])
    parser.add_argument("--views", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--replicas", type=int, default=8)
    parser.add_argument("--device", choices=("npu", "cuda", "cpu"), default="npu")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cloud-points", type=int, default=50000)
    args = parser.parse_args()
    args.model, args.da3_bundle = "ours", None
    from fvtr.paper_eval.ablation import run_ablation_replica

    result = run_ablation_replica(args)
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
