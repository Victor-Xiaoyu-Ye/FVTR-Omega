"""Pinned original VGGT-1B assets; preparation imports no device runtime."""

import hashlib
import json
from pathlib import Path

SOURCE_REVISION = "a288dd0f14786c93483e45524328726ab7b1b4ce"
MODEL_REPOSITORY = "facebook/VGGT-1B"
MODEL_REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"
WEIGHTS_SHA256 = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
WEIGHTS_BYTES = 5026367224
CONFIG_SHA256 = "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"
SOURCE_INVENTORY_SHA256 = (
    "b9d36a7ff01e2a620347e63db601d42ac001182b195c8edc0be90e72fe44867f"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source(source):
    """Check every pinned Python source, including unexpected importable files."""
    source = Path(source).resolve()
    inventory = source / "source_inventory.json"
    if file_sha256(inventory) != SOURCE_INVENTORY_SHA256:
        raise ValueError("VGGT source inventory differs from the reviewed revision")
    receipt = json.loads(inventory.read_text(encoding="utf-8"))
    expected = {
        "schema": "fvtr-vggt-source-v1",
        "upstream": "https://github.com/facebookresearch/vggt",
        "source_revision": SOURCE_REVISION,
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("VGGT source identity differs")
    for name, digest in receipt["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or file_sha256(path) != digest:
            raise ValueError(f"VGGT source payload differs: {name}")
    actual = {p.relative_to(source).as_posix() for p in (source / "vggt").rglob("*.py")}
    declared = {p for p in receipt["files"] if p.startswith("vggt/")}
    if actual != declared:
        raise ValueError("VGGT importable source coverage differs")
    return receipt


def _identity():
    return {
        "schema": "fvtr-vggt-geometry-bundle-v1",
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
            raise ValueError(f"VGGT asset SHA256 mismatch: {name}")
    if (root / "model.safetensors").stat().st_size != WEIGHTS_BYTES:
        raise ValueError("VGGT checkpoint byte count differs")


def write_bundle(bundle):
    """Seal already downloaded local assets; never download or initialize Torch."""
    root = Path(bundle).resolve()
    _verify_files(root)
    receipt = _identity()
    path = root / "vggt_bundle.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return receipt


def verify_bundle(bundle):
    root = Path(bundle).resolve()
    receipt = json.loads((root / "vggt_bundle.json").read_text(encoding="utf-8"))
    if receipt != _identity():
        raise ValueError("VGGT bundle identity differs from the pinned baseline")
    _verify_files(root)
    return receipt
