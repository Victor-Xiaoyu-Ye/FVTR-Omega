"""Build/publish a portable MVS before/after review, including interactive clouds."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher
from fvtr.io.storage import Storage
from fvtr.training.mvs_report import build_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True)
    parser.add_argument("--publish-root", action="append", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    storage = Storage(args.backend)
    result = build_report(storage, args.run_root, args.output)
    if args.publish_root:
        if len(set(args.publish_root)) != 2:
            raise ValueError(
                "MVS reports require two distinct publication destinations"
            )
        publisher = Publisher(args.output, args.publish_root, storage)
        publisher.close(timeout_seconds=1800)
    print(
        f"MVS report: {Path(args.output) / 'report.html'}; step0 → {result['final_step']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
