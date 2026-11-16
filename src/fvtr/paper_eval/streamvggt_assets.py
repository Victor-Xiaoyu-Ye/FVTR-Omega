"""Pinned StreamVGGT assets; preparation imports no device runtime."""

import hashlib
import json
from pathlib import Path

SOURCE_REVISION = "05682bcb05683c4c71522e9cb618fc8ca349063c"
MODEL_REPOSITORY = "lch01/StreamVGGT"
MODEL_REVISION = "f9ba55b1955bc4f34337c51142158a9aa2862c7f"
WEIGHTS_SHA256 = "0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29"
WEIGHTS_BYTES = 5026367224
CONFIG_SHA256 = "ed92d508040b03d9c0fc104b35ee7af7e9ad43a06d9a48316721eb929a773a27"
SOURCE_INVENTORY_SHA256 = (
    "c594d73967bcc5e118beba004fe4014c5ea7abb7cbbc97b225753640cd520dbc"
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
        raise ValueError(
            "StreamVGGT source inventory differs from the reviewed revision"
        )
    receipt = json.loads(inventory.read_text(encoding="utf-8"))
    expected = {
        "schema": "fvtr-streamvggt-source-v1",
        "upstream": "https://github.com/wzzheng/StreamVGGT",
        "source_revision": SOURCE_REVISION,
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("StreamVGGT source identity differs")
    for name, digest in receipt["files"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source) or file_sha256(path) != digest:
            raise ValueError(f"StreamVGGT source payload differs: {name}")
    actual = {
        p.relative_to(source).as_posix() for p in (source / "streamvggt").rglob("*.py")
    }
    declared = {p for p in receipt["files"] if p.startswith("streamvggt/")}
    if actual != declared:
        raise ValueError("StreamVGGT importable source coverage differs")
    return receipt


def _identity():
    return {
        "schema": "fvtr-streamvggt-geometry-bundle-v1",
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
            raise ValueError(f"StreamVGGT asset SHA256 mismatch: {name}")
    if (root / "model.safetensors").stat().st_size != WEIGHTS_BYTES:
        raise ValueError("StreamVGGT checkpoint byte count differs")


def write_bundle(bundle):
    """Seal already downloaded local assets; never download or initialize Torch."""
    root = Path(bundle).resolve()
    _verify_files(root)
    receipt = _identity()
    path = root / "streamvggt_bundle.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return receipt


def verify_bundle(bundle):
    root = Path(bundle).resolve()
    receipt = json.loads((root / "streamvggt_bundle.json").read_text(encoding="utf-8"))
    if receipt != _identity():
        raise ValueError("StreamVGGT bundle identity differs from the pinned baseline")
    _verify_files(root)
    return receipt
