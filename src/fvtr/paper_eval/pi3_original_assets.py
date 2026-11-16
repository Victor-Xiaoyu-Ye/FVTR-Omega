"""Original Pi3 checkpoint, sharing the reviewed official Pi3/Pi3X source pin."""

import json
from pathlib import Path

from .pi3_assets import SOURCE_INVENTORY_SHA256, SOURCE_REVISION, file_sha256, verify_source

MODEL_REPOSITORY = "yyfz233/Pi3"
MODEL_REVISION = "ae722e7039287d0c8fde9f11f197f804f44b510c"
WEIGHTS_SHA256 = "33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d"
WEIGHTS_BYTES = 3834909248
CONFIG_SHA256 = "afc2626e3e7b25d27d08701ab9ff8a91a98fcd68441a86287803f3a73566c865"


def _identity():
    return {
        "schema": "fvtr-pi3-geometry-bundle-v1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "files": {"model.safetensors": WEIGHTS_SHA256, "config.json": CONFIG_SHA256},
    }


def _verify_files(root):
    verify_source(root / "source")
    for name, expected in _identity()["files"].items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"Original Pi3 asset SHA256 mismatch: {name}")
    if (root / "model.safetensors").stat().st_size != WEIGHTS_BYTES:
        raise ValueError("Original Pi3 checkpoint byte count differs")


def write_bundle(bundle):
    root = Path(bundle).resolve()
    _verify_files(root)
    receipt = _identity()
    path = root / "pi3_bundle.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return receipt


def verify_bundle(bundle):
    root = Path(bundle).resolve()
    receipt = json.loads((root / "pi3_bundle.json").read_text(encoding="utf-8"))
    if receipt != _identity():
        raise ValueError("Original Pi3 bundle identity differs from the pinned baseline")
    _verify_files(root)
    return receipt
