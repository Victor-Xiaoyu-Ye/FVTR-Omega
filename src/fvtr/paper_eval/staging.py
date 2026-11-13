"""Stage sealed evaluation metadata only; never enumerate geometry or training windows."""

import json
from pathlib import Path

from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.dependencies import prepare_dependencies
from fvtr.io.inference_checkpoint import prepare_inference_checkpoint
from fvtr.io.storage import Storage, join

from .study import BASE_HASHES, CHECKPOINT_SHA, SOURCE_RUN, input_spec


def checked_file(storage, local, sources, expected):
    local = Path(local)
    if local.is_file() and sha256(local) == expected:
        return "verified_local"
    return stage_checked(storage, local, sources, expected)


def stage_windows(cache, owner, views, backend="auto"):
    spec = input_spec(views)
    root = join(owner, "fvtr_omega/dependencies/experiments", spec["experiment"])
    local = Path(cache) / spec["experiment"]
    storage = Storage(backend)
    bundle = spec["bundle"]
    # A mutable ready is only a locator. The reviewed manifest/window hashes,
    # then each record hash embedded in that manifest, determine acceptance.
    if bundle is None:
        receipt = local / "locator.json"
        if receipt.is_file():
            bundle = json.loads(receipt.read_text())["bundle_sha256"]
        else:
            ready = json.loads(storage.read_control(join(root, "ready.json")))
            bundle = ready["bundle_sha256"]
            if ready.get("snapshot") != f"snapshots/{bundle}":
                raise ValueError("Invalid sealed snapshot locator")
            atomic_json(receipt, {"bundle_sha256": bundle})
    if len(bundle) != 64 or any(c not in "0123456789abcdef" for c in bundle):
        raise ValueError("Invalid sealed bundle digest")
    source = join(root, "snapshots", bundle)
    for name, expected in spec["files"].items():
        checked_file(storage, local / name, [join(source, name)], expected)
    manifest = json.loads((local / "manifests/scannetpp.json").read_text())
    # Only validation scene records are read. Their complete ordered lists are
    # already materialized; the online reader validates them without beam search.
    scenes = [s for s in manifest["scenes"] if s["split"] == "val"]
    for index, scene in enumerate(scenes):
        name = scene.get("record_path")
        if name:
            if name != f"records/{scene['id']}.json":
                raise ValueError("Invalid evaluation scene record path")
            checked_file(
                storage,
                local / "manifests" / name,
                [join(source, "manifests", name)],
                scene["record_sha256"],
            )
        print(
            f"Evaluation metadata {views}v: {index + 1}/{len(scenes)} scenes; sealed hashes only",
            flush=True,
        )
    return {
        "local": str(local),
        "bundle_sha256": bundle,
        "files": spec["files"],
        "source_audit_rerun": False,
    }


def prepare(cache, deps, owner, views, backend="auto"):
    base = prepare_dependencies(
        deps, [join(owner, "fvtr_omega/dependencies/v1")], backend
    )
    names = {
        "encoder_sha256": "fastvithd_apple.safetensors",
        "omega_sha256": "vggt_omega_1b_416_reproduce.pt",
    }
    for key, name in names.items():
        if sha256(Path(deps) / "checkpoints" / name) != BASE_HASHES[key]:
            raise ValueError(f"Reviewed pretrained base differs: {key}")
    windows = {
        str(v): stage_windows(cache, owner, v, backend) for v in sorted(set(views))
    }
    source = prepare_inference_checkpoint(
        Storage(backend),
        [join(owner, "fvtr_omega/runs", SOURCE_RUN)],
        "final",
        Path(cache) / "checkpoint-cache",
        CHECKPOINT_SHA,
    )
    atomic_json(Path(cache) / "source.json", source)
    atomic_json(
        Path(cache) / "prepared.json",
        {"base": base, "windows": windows, "source": source},
    )
