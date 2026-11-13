"""Finite CPU-only cell publication, called while all-card activity is supervised."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.paper_eval.results import publish_cell

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--identity", required=True)
    p.add_argument("--timing-only", action="store_true")
    a = p.parse_args()
    publish_cell(
        a.directory,
        a.root,
        json.loads(Path(a.identity).read_text()),
        timing_only=a.timing_only,
    )
