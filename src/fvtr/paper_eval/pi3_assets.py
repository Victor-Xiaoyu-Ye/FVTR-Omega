"""Pinned Pi3X inference assets; safe to import in CPU-only staging jobs."""

import hashlib
import json
from pathlib import Path

SOURCE_REVISION = "9fa3ddb3f8d53041f8b2738df404f62223bbaa7b"
MODEL_REPOSITORY = "yyfz233/Pi3X"
MODEL_REVISION = "bb1deea4d7423de5b30691739cb451a3f57dc1d5"
WEIGHTS_SHA256 = "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a"
WEIGHTS_BYTES = 5440325620
CONFIG_SHA256 = "0e7d23382f8dc98b6eb15c546a5cb6bfe0021e290d43d72adb0842d57b031967"
SOURCE_INVENTORY_SHA256 = "4a5a069d2196d9416a6455d363d7b6ab852a53b17733dc6663235ed6decb14d6"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source(source):
    source = Path(source).resolve()
    inventory = source / "source_inventory.json"
    if file_sha256(inventory) != SOURCE_INVENTORY_SHA256:
        raise ValueError("Pi3X source inventory differs from the reviewed revision")
    receipt = json.loads(inventory.read_text(encoding="utf-8"))
    expected = {
        "schema": "fvtr-pi3x-source-v1",
        "upstream": "https://github.com/yyfz/Pi3",
        "source_revision": SOURCE_REVISION,
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Pi3X source identity differs")
    for name, digest in receipt["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or file_sha256(path) != digest:
            raise ValueError(f"Pi3X source payload differs: {name}")
    actual = {p.relative_to(source).as_posix() for p in (source / "pi3").rglob("*.py")}
    declared = {p for p in receipt["files"] if p.startswith("pi3/")}
    if actual != declared:
        raise ValueError("Pi3X importable source coverage differs")
    return receipt


def _identity():
    return {
        "schema": "fvtr-pi3x-geometry-bundle-v1",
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
            raise ValueError(f"Pi3X asset SHA256 mismatch: {name}")
    if (root / "model.safetensors").stat().st_size != WEIGHTS_BYTES:
        raise ValueError("Pi3X checkpoint byte count differs")


def write_bundle(bundle):
    """Seal downloaded local assets without network or Torch initialization."""
    root = Path(bundle).resolve()
    _verify_files(root)
    receipt = _identity()
    path = root / "pi3x_bundle.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return receipt


def verify_bundle(bundle):
    root = Path(bundle).resolve()
    receipt = json.loads((root / "pi3x_bundle.json").read_text(encoding="utf-8"))
    if receipt != _identity():
        raise ValueError("Pi3X bundle identity differs from the pinned baseline")
    _verify_files(root)
    return receipt
