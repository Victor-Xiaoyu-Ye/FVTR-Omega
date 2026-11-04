"""Build sealed native four-view windows and materialize their pinned config."""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import sha256
from fvtr.io.scannet_multiframe import MANIFEST, WINDOWS, prepare_inputs, stage_parent


def write_config(template, output, local):
    local = Path(local)
    config = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    if (
        config["data"].get("window_policy") != "covisible4_v1"
        or config["data"]["views"] != 4
    ):
        raise ValueError("Expected the four-view v14 template")
    config["evaluation"]["expected_data"] = {
        "manifest_sha256": sha256(local / MANIFEST),
        "window_sha256": sha256(local / WINDOWS[4]),
        "additional_window_sha256": [sha256(local / WINDOWS[v]) for v in (2, 1)],
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", required=True)
    parser.add_argument("--parent-root", action="append", required=True)
    parser.add_argument("--parent-local", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=21600)
    parser.add_argument(
        "--backend", default="auto", choices=("auto", "local", "mox", "obs")
    )
    parser.add_argument("--config-template", required=True)
    parser.add_argument("--config-output", required=True)
    args = parser.parse_args()
    source = stage_parent(args.parent_local, args.parent_root, args.backend)
    ready = prepare_inputs(
        args.root,
        args.local,
        source,
        nodes=args.nodes,
        node_rank=args.node_rank,
        attempt_id=args.attempt_id,
        workers=args.workers,
        timeout=args.timeout,
        backend=args.backend,
    )
    write_config(args.config_template, args.config_output, args.local)
    print(
        json.dumps(
            {"status": "verified", "ready": ready, "config": args.config_output}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
