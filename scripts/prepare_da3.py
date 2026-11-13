"""Stage pinned DA3 from repository source and OBS/local weights; no public net."""

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from fvtr.io.artifacts import atomic_json, stage_checked
from fvtr.io.storage import Storage, join
from fvtr.paper_eval.da3_assets import (
    CONFIG_SHA256,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    SOURCE_INVENTORY_SHA256,
    SOURCE_REVISION,
    WEIGHTS_SHA256,
    file_sha256,
    verify_bundle,
)

VENDOR_ROOT = PROJECT / "third_party/da3"


def verify_source(source):
    """Verify the exact versioned inventory and every source byte before import."""
    root = Path(source).resolve()
    path = root / "source_inventory.json"
    if not path.is_file() or file_sha256(path) != SOURCE_INVENTORY_SHA256:
        raise ValueError("DA3 vendor source inventory SHA256 differs")
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if (
        inventory.get("schema") != "fvtr-da3-vendor-source-v1"
        or inventory.get("source_revision") != SOURCE_REVISION
    ):
        raise ValueError("DA3 vendor source revision differs")
    files = inventory["files"]
    actual = {
        p.relative_to(root).as_posix()
        for p in (root / "src").rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml"}
    } | {"LICENSE"}
    if actual != set(files):
        raise ValueError("DA3 vendor runtime source inventory differs")
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or file_sha256(path) != expected
        ):
            raise ValueError(f"DA3 vendor source SHA256 differs: {relative}")
    return inventory


def stage(
    local,
    *,
    source=None,
    weights=None,
    weights_roots=None,
    backend="auto",
    storage=None,
):
    """Copy the small vendored source and stage two SHA-pinned weight files.

    Existing valid cache files are reused without OBS reads. Source and weights
    are always verified; no Git, pip or Hugging Face requests occur here.
    ``weights`` is a local directory convenience; ``weights_roots`` accepts
    explicit OBS roots or local mirrors in priority order.
    """
    source = Path(source or VENDOR_ROOT).resolve()
    inventory = verify_source(source)
    roots = list(
        dict.fromkeys(([str(weights)] if weights else []) + list(weights_roots or []))
    )
    if any("://" in root and not root.startswith("obs://") for root in roots):
        raise ValueError(
            "DA3 weight sources must be OBS or local paths; public network is disabled"
        )
    storage = storage or Storage(backend)
    local = Path(local).resolve()
    local.mkdir(parents=True, exist_ok=True)
    files = {}
    for relative, expected in inventory["files"].items():
        output = "SOURCE_LICENSE" if relative == "LICENSE" else "source/" + relative
        destination = local / output
        if not destination.is_file() or file_sha256(destination) != expected:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, destination)
        files[output] = expected
    for name, expected in (
        ("config.json", CONFIG_SHA256),
        ("model.safetensors", WEIGHTS_SHA256),
    ):
        destination = local / name
        if not destination.is_file() or file_sha256(destination) != expected:
            if not roots:
                raise FileNotFoundError(
                    f"Pinned DA3 {name} absent/corrupt; pass --weights-root obs://.../dependencies/v1/DA3"
                )
            print(f"Staging pinned DA3 {name} from OBS/local source", flush=True)
            stage_checked(
                storage, destination, [join(root, name) for root in roots], expected
            )
        files[name] = expected
    receipt = {
        "schema": "fvtr-da3-geometry-bundle-v1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "files": files,
        "inference_downloads": False,
        "public_network_required": False,
        "weights_roots": roots,
        "use_ray_pose": False,
        "infer_gs": False,
        "ref_view_strategy": "first",
    }
    atomic_json(local / "da3_bundle.json", receipt)
    return verify_bundle(local)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    parser.add_argument(
        "--source",
        help="Optional exact vendor directory including source_inventory.json",
    )
    parser.add_argument(
        "--weights", help="Local directory with config.json and model.safetensors"
    )
    parser.add_argument(
        "--weights-root",
        action="append",
        help="OBS/local model directory; repeat for mirrors",
    )
    parser.add_argument(
        "--backend", choices=("auto", "mox", "obs", "local"), default="auto"
    )
    args = parser.parse_args()
    receipt = stage(
        args.local,
        source=args.source,
        weights=args.weights,
        weights_roots=args.weights_root,
        backend=args.backend,
    )
    print(
        json.dumps(
            {
                "status": "verified",
                "local": args.local,
                "revision": receipt["model_revision"],
                "files": len(receipt["files"]),
                "public_network_required": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
