"""Check both output destinations without loading a model or modifying run files."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fvtr.io.publication_preflight import check_publication_storage
from fvtr.io.storage import Storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument(
        "--backend", choices=("auto", "local", "mox", "obs"), default="auto"
    )
    args = parser.parse_args()
    report = check_publication_storage(Storage(args.backend), args.local, args.root)
    print(
        json.dumps(dict(event="publication_preflight", **report), ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
