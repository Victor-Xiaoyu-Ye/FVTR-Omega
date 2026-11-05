"""Reject a used fresh-run name before staging weights or preparing data."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.storage import Storage


def check_fresh(storage, local, roots):
    # The launcher namespace is disposable evidence, not training progress.
    for root in [str(local), *roots]:
        if not root.startswith("obs://") and not Path(root).exists():
            continue
        existing = [
            row["uri"]
            for row in storage.list(root)
            if row["uri"].rstrip("/").rsplit("/", 1)[-1] != "launcher"
        ]
        if existing:
            raise FileExistsError(
                f"Existing run {root}: {existing[:5]}. Use a new RUN_NAME for a fresh run; "
                "resume requires a verified own-run checkpoint and matching configuration."
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    check_fresh(Storage(args.backend), args.local, args.root)
    print("Fresh-run name checked before dependency and data preparation", flush=True)


if __name__ == "__main__":
    main()
