"""Export archived 48-window baseline replay metadata, without reading source images."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.paper_eval.extended_data import export_windows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-manifest", required=True)
    parser.add_argument("--archived-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--views",
        nargs="+",
        type=int,
        choices=(1, 2, 4, 8, 16),
        default=[1, 2, 4, 8, 16],
    )
    args = parser.parse_args()
    print(
        json.dumps(
            export_windows(
                args.sealed_manifest, args.archived_run, args.output, args.views
            )
        ),
        flush=True,
    )
