"""Build sealed native four-view windows and materialize their pinned config."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import sha256
from fvtr.io.scannet_multiframe import MANIFEST, prepare_inputs, stage_parent


def write_config(template, output, local):
    local = Path(local)
    config = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    views = config["data"]["views"]
    policy = "covisible8_connected_v1" if views == 8 else "covisible4_v1"
    if views not in (4, 8) or config["data"].get("window_policy") != policy:
        raise ValueError("Expected an explicit four/eight-view native template")
    config["evaluation"]["expected_data"] = {
        "manifest_sha256": sha256(local / MANIFEST),
        "window_sha256": sha256(local / f"manifests/scannetpp_eval_{views}v.json"),
        "additional_window_sha256": [
            sha256(local / f"manifests/scannetpp_eval_{x['views']}v.json")
            for x in config["evaluation"]["additional"]
        ],
    }
    extras = config["evaluation"]["additional"]
    if any(x.get("data_override") for x in extras):
        config["evaluation"]["expected_data"].update(
            additional_window_sha256=[
                sha256(os.path.expandvars(x["windows"])) for x in extras
            ],
            additional_manifest_sha256=[
                sha256(
                    os.path.expandvars(
                        x.get("data_override", {}).get(
                            "manifest", str(local / MANIFEST)
                        )
                    )
                )
                for x in extras
            ],
        )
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
    parser.add_argument("--anchor-local")
    parser.add_argument("--anchor-root", action="append")
    args = parser.parse_args()
    source = stage_parent(args.parent_local, args.parent_root, args.backend)
    template = yaml.safe_load(Path(args.config_template).read_text(encoding="utf-8"))
    if any(x.get("data_override") for x in template["evaluation"]["additional"]):
        if not args.anchor_local or not args.anchor_root or len(args.anchor_root) != 2:
            parser.error(
                "Independent fixed anchors require --anchor-local and two --anchor-root values"
            )
        if (
            Path(args.anchor_local).resolve()
            != Path(os.environ["FVTR_FOUR_INPUT"]).resolve()
        ):
            parser.error("Anchor cache differs from FVTR_FOUR_INPUT")
        prepare_inputs(
            args.anchor_root,
            args.anchor_local,
            source,
            nodes=args.nodes,
            node_rank=args.node_rank,
            attempt_id=args.attempt_id + "_anchors",
            workers=args.workers,
            timeout=args.timeout,
            backend=args.backend,
            views=4,
        )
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
        views=template["data"]["views"],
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
