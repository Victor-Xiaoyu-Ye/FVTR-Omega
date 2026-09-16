"""Stage only pinned dependency files, with local reuse and primary/mirror reads."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.dependencies import prepare_dependencies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--backend", default="auto")
    p.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch the remote bundle even if all local files pass SHA256 verification",
    )
    a = p.parse_args()
    prepare_dependencies(a.local, a.root, a.backend, a.refresh)


if __name__ == "__main__":
    main()
