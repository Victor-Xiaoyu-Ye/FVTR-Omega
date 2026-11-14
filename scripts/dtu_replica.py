"""Independent DTU inference worker; no distributed process group."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from fvtr.dtu_eval.runner import run

    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "output",
        "cache",
        "deps",
        "da3-bundle",
        "manifest",
        "identity",
        "model",
    ):
        p.add_argument("--" + name, required=True)
    for name, default in (
        ("node-rank", 0),
        ("nodes", 3),
        ("replica", 0),
        ("views", 4),
        ("warmup", 3),
        ("iterations", 10),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--device", default="npu")
    result = run(p.parse_args())
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
