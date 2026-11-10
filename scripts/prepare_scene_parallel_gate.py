"""Stage only the existing trusted 4-view snapshot for the disposable SP gate."""

import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import sha256
from fvtr.io.dependencies import prepare_dependencies, read_bundle, verify_local
from fvtr.io.experiment import validate_ready
from fvtr.io.scannet_multiframe import MANIFEST, PARENT_MANIFEST_SHA, window_files
from fvtr.io.storage import Storage, join


def prepare(local, roots, template, output, backend="auto"):
    local = Path(local)
    required = (
        MANIFEST,
        *window_files(4).values(),
        "audit/multiframe.json",
        "source/recipe.json",
    )
    try:
        verify_local(
            local, read_bundle(local / "bundle.json", required, "fvtr-experiment-v1")
        )
    except (OSError, ValueError):
        storage = Storage(backend)
        ready = json.loads(storage.read_control(join(roots[0], "ready.json")))
        validate_ready(ready, ready["recipe_sha256"])
        prepare_dependencies(
            local,
            [join(root, ready["snapshot"]) for root in roots],
            backend,
            required=required,
            schema="fvtr-experiment-v1",
            bundle_sha256=ready["bundle_sha256"],
        )
    recipe = json.loads((local / "source/recipe.json").read_text(encoding="utf-8"))
    if (
        recipe.get("schema") != "fvtr-scannetpp-multiframe-recipe-v2"
        or recipe.get("window_policy") != "covisible4_v1"
        or recipe.get("parent_manifest_sha256") != PARENT_MANIFEST_SHA
    ):
        raise ValueError(
            "SP gate requires the published trusted visibility-v2 four-view snapshot"
        )
    cfg = yaml.safe_load(Path(template).read_text(encoding="utf-8"))
    cfg["data"].update(
        manifest=str(local / MANIFEST), views=4, window_policy="covisible4_v1"
    )
    cfg["evaluation"]["windows"] = str(local / "manifests/scannetpp_eval_4v.json")
    cfg["evaluation"]["additional"] = []
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            dict(
                status="verified",
                mode="published_snapshot_only_no_audit",
                manifest_sha256=sha256(local / MANIFEST),
                config=str(output),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    parser.add_argument("--root", required=True, action="append")
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    prepare(args.local, args.root, args.template, args.output, args.backend)
