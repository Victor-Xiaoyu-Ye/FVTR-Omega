"""CPU-only DA3 identities and checksums; safe in OBS preparation processes."""

import hashlib
import json
from pathlib import Path

SOURCE_REVISION = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
MODEL_REPOSITORY = "depth-anything/DA3-GIANT"
MODEL_REVISION = "7cd62ae9315b9dff094d2d300e4ad012640607dd"
WEIGHTS_SHA256 = "1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001"
CONFIG_SHA256 = "74626a50d6dee2a11820291a4305c1a34aa5adc4f7260908bbdbc9a939ba8e93"
SOURCE_INVENTORY_SHA256 = (
    "a87b915fde717912c992354d51488e1198fce3581bd374f5e7eb51ec320157bf"
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(bundle):
    root = Path(bundle).resolve()
    receipt = json.loads((root / "da3_bundle.json").read_text(encoding="utf-8"))
    expected = {
        "schema": "fvtr-da3-geometry-bundle-v1",
        "source_revision": SOURCE_REVISION,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("DA3 bundle identity differs from pinned geometry baseline")
    files = receipt.get("files", {})
    if (
        files.get("model.safetensors") != WEIGHTS_SHA256
        or files.get("config.json") != CONFIG_SHA256
    ):
        raise ValueError("DA3 model pins differ")
    required = "source/src/depth_anything_3/model/da3.py"
    if required not in files:
        raise ValueError("DA3 source code missing from manifest")
    inventory = {
        "schema": "fvtr-da3-vendor-source-v1",
        "upstream": "https://github.com/ByteDance-Seed/Depth-Anything-3",
        "source_revision": SOURCE_REVISION,
        "files": {
            (
                "LICENSE" if name == "SOURCE_LICENSE" else name.removeprefix("source/")
            ): digest
            for name, digest in files.items()
            if name.startswith("source/src/") or name == "SOURCE_LICENSE"
        },
    }
    inventory_bytes = (json.dumps(inventory, sort_keys=True, indent=2) + "\n").encode()
    if (
        receipt.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256
        or hashlib.sha256(inventory_bytes).hexdigest() != SOURCE_INVENTORY_SHA256
    ):
        raise ValueError("DA3 source inventory differs from pinned official source")
    for relative, expected_sha in files.items():
        path = (root / relative).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or file_sha256(path) != expected_sha
        ):
            raise ValueError(f"DA3 bundle verification failed: {relative}")
    actual_sources = {
        p.relative_to(root).as_posix()
        for p in (root / "source/src").rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml"}
    }
    declared_sources = {p for p in files if p.startswith("source/src/")}
    if actual_sources != declared_sources:
        raise ValueError("DA3 source inventory differs from staged manifest")
    return receipt
