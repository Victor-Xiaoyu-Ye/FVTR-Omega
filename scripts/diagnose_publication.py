"""Read publication diagnostics; never copy weights or modify source runs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.run_diagnostics import collect, print_report
from fvtr.io.storage import Storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--backend", default="auto", choices=("auto", "mox", "obs", "local")
    )
    parser.add_argument("--max-log-bytes", type=int, default=16 * 1024**2)
    args = parser.parse_args()
    if "://" in args.output:
        parser.error("--output must be a local path")
    report = collect(
        Storage(args.backend, retries=1), args.root, args.suite_id, args.max_log_bytes
    )
    print_report(report)
    atomic_json(args.output, report)
    print(
        json.dumps(
            dict(event="run_diagnostic_report", path=str(Path(args.output).resolve()))
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
