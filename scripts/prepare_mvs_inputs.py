#!/usr/bin/env python3
"""Prepare the fixed native 1080p MVS-Synth experiment; no model weights."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvtr.io.mvs_experiment import SOURCE_ROOT, prepare_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        action="append",
        required=True,
        help="Two independent output roots; repeat twice",
    )
    parser.add_argument("--local", required=True)
    parser.add_argument("--source-root", default=SOURCE_ROOT)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=21600)
    parser.add_argument(
        "--backend", choices=("auto", "local", "mox", "obs"), default="auto"
    )
    args = parser.parse_args()
    ready = prepare_inputs(
        args.root,
        args.local,
        source_root=args.source_root,
        nodes=args.nodes,
        node_rank=args.node_rank,
        attempt_id=args.attempt_id,
        workers=args.workers,
        timeout=args.timeout,
        backend=args.backend,
    )
    print(json.dumps(ready, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
