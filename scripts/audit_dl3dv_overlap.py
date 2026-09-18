"""Compare scene IDs with an upstream allowlist; absence never proves unseen data."""

import argparse
import hashlib
import json
from pathlib import Path
import re


def scene_key(value):
    match = re.fullmatch(r"([1-9][0-9]*K)[/_]([0-9a-f]{64})", value)
    if not match:
        raise ValueError(f"Unrecognized DL3DV scene ID: {value!r}")
    return "/".join(match.groups())


def audit(manifest, lines):
    upstream = [scene_key(line.strip()) for line in lines if line.strip()]
    if not upstream or len(upstream) != len(set(upstream)):
        raise ValueError("Empty or duplicate upstream scene list")
    known = set(upstream)
    scenes = manifest["scenes"]
    ids = [scene_key(scene["id"]) for scene in scenes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate manifest scene ID")
    splits = {}
    for split in sorted({s["split"] for s in scenes}):
        selected = [scene_key(s["id"]) for s in scenes if s["split"] == split]
        listed = sorted(set(selected) & known)
        unlisted = sorted(set(selected) - known)
        splits[split] = dict(
            total=len(selected),
            listed=len(listed),
            not_listed=len(unlisted),
            listed_scene_ids=listed,
            not_listed_scene_ids=unlisted,
        )
    return dict(
        upstream_scenes=len(known),
        splits=splits,
        interpretation="Scene-ID overlap with the published Omega training list; "
        "not a checkpoint-specific exposure log. Not listed does not imply unseen.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--upstream-list", required=True)
    parser.add_argument("--upstream-revision", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = Path(args.manifest).read_bytes()
    upstream = Path(args.upstream_list).read_bytes()
    result = audit(json.loads(manifest), upstream.decode("utf-8").splitlines())
    result.update(
        schema="fvtr-dl3dv-overlap-v1",
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        upstream_list_sha256=hashlib.sha256(upstream).hexdigest(),
        upstream_revision=args.upstream_revision,
        upstream_path="training/valid_seqs/dl3dv.txt",
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "upstream_scenes": result["upstream_scenes"],
                "splits": {
                    k: {m: v[m] for m in ("total", "listed", "not_listed")}
                    for k, v in result["splits"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
