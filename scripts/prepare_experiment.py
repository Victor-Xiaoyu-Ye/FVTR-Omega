"""Stage a pinned experiment's small data protocol and adapter initialization."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.dependencies import prepare_dependencies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    prepare_dependencies(
        a.local,
        a.root,
        a.backend,
        required=(
            "manifests/dl3dv_full.json",
            "manifests/dl3dv_eval_windows.json",
            "initialization/adapter.safetensors",
            "initialization/adapter.json",
        ),
        schema="fvtr-experiment-v1",
        bundle_sha256=a.sha256,
    )


if __name__ == "__main__":
    main()
