"""Verify pinned local dependencies before initializing remote storage clients."""

import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

from .artifacts import atomic_json, sha256, stage_checked
from .storage import Storage, join


REQUIRED = (
    "checkpoints/fastvithd_apple.safetensors",
    "checkpoints/vggt_omega_1b_416_reproduce.pt",
    "manifests/dl3dv_pilot32.json",
)


def read_bundle(path, required=REQUIRED, schema="fvtr-dependencies-v1"):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if bundle.get("schema") != schema:
        raise ValueError("Wrong dependency bundle")
    files = bundle.get("files")
    if not isinstance(files, list):
        raise ValueError("Dependency bundle must contain a files list")
    names = []
    for item in files:
        name = item.get("path")
        if (
            not isinstance(name, str)
            or "\\" in name
            or PureWindowsPath(name).drive
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))
            or name in ("bundle.json", "staging_receipt.json")
        ):
            raise ValueError(f"Invalid dependency path: {name!r}")
        if not re.fullmatch("[0-9a-f]{64}", item.get("sha256", "")):
            raise ValueError(f"Invalid SHA256 entry: {name}")
        names.append(name)
    if len(names) != len(set(names)) or not set(required).issubset(names):
        raise ValueError("Every required dependency must have one checksum entry")
    return bundle


def verify_local(dest, bundle):
    errors = []
    for item in bundle["files"]:
        target = dest / item["path"]
        if not target.is_file():
            errors.append(f"missing: {item['path']}")
        elif sha256(target) != item["sha256"]:
            errors.append(f"SHA256 mismatch: {item['path']}")
    if errors:
        raise ValueError("Incomplete local dependencies: " + "; ".join(errors))


def prepare_dependencies(
    dest,
    roots,
    backend="auto",
    refresh=False,
    *,
    required=REQUIRED,
    schema="fvtr-dependencies-v1",
    bundle_sha256=None,
):
    """A complete local bundle is pinned until explicitly refreshed.

    Never trust an old receipt or mere file presence. The local fast path checks
    every payload SHA256 and does not instantiate/import a remote SDK.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not refresh:
        try:
            if bundle_sha256 and sha256(dest / "bundle.json") != bundle_sha256:
                raise ValueError("Pinned bundle SHA256 differs")
            bundle = read_bundle(dest / "bundle.json", required, schema)
            verify_local(dest, bundle)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"Local dependency verification requires staging: {exc}", flush=True)
        else:
            receipt = dict(
                status="verified",
                mode="local",
                bundle_sha256=sha256(dest / "bundle.json"),
                files=[
                    dict(path=item["path"], source="verified_local")
                    for item in bundle["files"]
                ],
            )
            atomic_json(dest / "staging_receipt.json", receipt)
            print(
                "All local dependencies SHA256 verified; no OBS client initialized",
                flush=True,
            )
            return receipt
    if not roots:
        raise ValueError(
            "No dependency roots available to repair or refresh the local bundle"
        )
    storage = Storage(backend)
    stage_checked(
        storage,
        dest / "bundle.json",
        [join(root, "bundle.json") for root in roots],
        bundle_sha256,
    )
    bundle = read_bundle(dest / "bundle.json", required, schema)
    files = []
    for item in bundle["files"]:
        name, expected = item["path"], item["sha256"]
        target = dest / name
        if target.is_file() and sha256(target) == expected:
            source = "verified_local"
        else:
            source = stage_checked(
                storage, target, [join(root, name) for root in roots], expected
            )
        files.append(dict(path=name, source=source))
    receipt = dict(
        status="verified",
        mode="staged",
        bundle_sha256=sha256(dest / "bundle.json"),
        files=files,
    )
    atomic_json(dest / "staging_receipt.json", receipt)
    print("All dependencies staged and SHA256 verified", flush=True)
    return receipt
