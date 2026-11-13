"""Reuse final4096 and sealed validation records; no source audit or training."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.paper_eval.staging import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--deps", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--views", type=int, nargs="+", required=True)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    prepare(a.cache, a.deps, a.owner, a.views, a.backend)
