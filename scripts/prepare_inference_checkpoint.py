"""Download one checksummed own-run checkpoint per node, before model execution."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.inference_checkpoint import prepare_inference_checkpoint
from fvtr.io.storage import Storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--pointer", default="best")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    receipt = prepare_inference_checkpoint(
        Storage(args.backend), args.root, args.pointer, args.cache, args.expected_sha256
    )
    atomic_json(args.receipt, receipt)
    print(
        f"Inference checkpoint staged: step={receipt['pointer']['step']} "
        f"sha256={receipt['pointer']['sha256']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
