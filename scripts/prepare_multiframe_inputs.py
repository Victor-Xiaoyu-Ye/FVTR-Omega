"""Build sealed native 4/8/16-view windows and materialize their pinned config."""

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.data.scannet_windows import EIGHT_POLICY, POLICY, POLICY_VIEWS, SIXTEEN_POLICY
from fvtr.io.artifacts import sha256
from fvtr.io.scannet_anchor_reuse import stage_anchors
from fvtr.io.scannet_multiframe import MANIFEST, prepare_inputs, stage_parent
from fvtr.io.scannet_sealed_inputs import stage_sealed_inputs


def validate_anchors(config):
    if config["data"].get("window_policy") != SIXTEEN_POLICY:
        return
    extras = config["evaluation"]["additional"]
    if len(extras) != 4 or {x["views"] for x in extras} != {1, 2, 4, 8}:
        raise ValueError("Sixteen-view main requires independent old 1/2/4/8 anchors")
    for extra in extras:
        expected = EIGHT_POLICY if extra["views"] == 8 else POLICY
        override = extra.get("data_override", {})
        if override.get("window_policy") != expected or not override.get("manifest"):
            raise ValueError(
                "Sixteen-view anchors must preserve old manifests/policies"
            )


def write_config(template, output, local):
    local = Path(local)
    config = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    views = config["data"]["views"]
    if POLICY_VIEWS.get(config["data"].get("window_policy")) != views:
        raise ValueError("Expected an explicit four/eight/sixteen-view native template")
    validate_anchors(config)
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
    parser.add_argument("--eight-anchor-local")
    parser.add_argument("--eight-anchor-root", action="append")
    parser.add_argument(
        "--geometry-recovery",
        action="store_true",
        help="Use an explicit v5 snapshot with verified v4 receipt reuse and recorded geometry exclusions",
    )
    parser.add_argument("--reuse-root", action="append")
    parser.add_argument("--reuse-local")
    args = parser.parse_args()
    template = yaml.safe_load(Path(args.config_template).read_text(encoding="utf-8"))
    validate_anchors(template)
    if args.geometry_recovery:
        if template["data"]["views"] != 16 or not args.reuse_root:
            parser.error(
                "Geometry recovery requires native16 and explicit --reuse-root"
            )
        if {r.rstrip("/") for r in args.root} & {
            r.rstrip("/") for r in args.reuse_root
        }:
            parser.error("Recovery must not overwrite its prior input roots")
        if (
            args.reuse_local
            and Path(args.reuse_local).resolve() == Path(args.local).resolve()
        ):
            parser.error("Recovery must not overwrite its prior local cache")
    elif args.reuse_root or args.reuse_local:
        parser.error("--reuse-root/--reuse-local require --geometry-recovery")
    source = stage_parent(args.parent_local, args.parent_root, args.backend)
    prepare_anchor = (
        stage_anchors if template["data"]["views"] == 16 else prepare_inputs
    )
    if any(
        x.get("data_override", {}).get("window_policy") == POLICY
        for x in template["evaluation"]["additional"]
    ):
        if not args.anchor_local or not args.anchor_root or len(args.anchor_root) != 2:
            parser.error(
                "Independent fixed anchors require --anchor-local and two --anchor-root values"
            )
        if (
            Path(args.anchor_local).resolve()
            != Path(os.environ["FVTR_FOUR_INPUT"]).resolve()
        ):
            parser.error("Anchor cache differs from FVTR_FOUR_INPUT")
        prepare_anchor(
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
    if any(
        x.get("data_override", {}).get("window_policy") == EIGHT_POLICY
        for x in template["evaluation"]["additional"]
    ):
        if (
            not args.eight_anchor_local
            or not args.eight_anchor_root
            or len(args.eight_anchor_root) != 2
        ):
            parser.error(
                "Independent 8v anchors require --eight-anchor-local and two --eight-anchor-root values"
            )
        if (
            not os.environ.get("FVTR_EIGHT_INPUT")
            or Path(args.eight_anchor_local).resolve()
            != Path(os.environ["FVTR_EIGHT_INPUT"]).resolve()
        ):
            parser.error("Eight-view anchor cache differs from FVTR_EIGHT_INPUT")
        prepare_anchor(
            args.eight_anchor_root,
            args.eight_anchor_local,
            source,
            nodes=args.nodes,
            node_rank=args.node_rank,
            attempt_id=args.attempt_id + "_eight_anchors",
            workers=args.workers,
            timeout=args.timeout,
            backend=args.backend,
            views=8,
        )
    for extra in template["evaluation"]["additional"]:
        override = extra.get("data_override")
        if not override:
            continue
        anchor = (
            args.eight_anchor_local
            if override.get("window_policy") == EIGHT_POLICY
            else args.anchor_local
        )
        if (
            not anchor
            or Path(os.path.expandvars(override["manifest"])).resolve()
            != (Path(anchor) / MANIFEST).resolve()
            or Path(os.path.expandvars(extra["windows"])).resolve()
            != (
                Path(anchor) / f"manifests/scannetpp_eval_{extra['views']}v.json"
            ).resolve()
        ):
            parser.error("Fixed anchor paths differ from prepared snapshot")
    recovery = (
        {"recovery_roots": args.reuse_root, "recovery_local": args.reuse_local}
        if args.geometry_recovery
        else {}
    )
    options = {
        "nodes": args.nodes,
        "node_rank": args.node_rank,
        "attempt_id": args.attempt_id,
        "workers": args.workers,
        "timeout": args.timeout,
        "backend": args.backend,
        "views": template["data"]["views"],
    }
    ready = None
    if template["data"]["views"] == 16:
        ready = stage_sealed_inputs(
            args.root,
            args.local,
            source,
            geometry_recovery=args.geometry_recovery,
            **options,
        )
    if ready is None:
        ready = prepare_inputs(args.root, args.local, source, **options, **recovery)
    write_config(args.config_template, args.config_output, args.local)
    print(
        json.dumps(
            {"status": "verified", "ready": ready, "config": args.config_output}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
