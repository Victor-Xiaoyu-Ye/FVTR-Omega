"""Published input snapshots: one preparation leader, checksummed node-local reads."""

import hashlib
import json
from pathlib import Path
import re
import time

from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies, read_bundle, verify_local
from .storage import Storage, join

FILES = (
    "manifests/dl3dv_full.json",
    "manifests/dl3dv_eval_windows.json",
    "initialization/adapter.safetensors",
    "initialization/adapter.json",
)


def input_files(recipe):
    if recipe.get("builder_version") == 3:
        from .upsampling_experiment import input_files as upsampling_files

        return upsampling_files(recipe)
    if recipe.get("builder_version") == 2:
        return (
            *FILES[:2],
            "initialization/stage.safetensors",
            "initialization/stage.json",
            "manifests/dl3dv_eval_windows_8v.json",
        )
    return FILES


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_recipe(path):
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    if (recipe.get("schema"), recipe.get("builder_version")) not in (
        ("fvtr-input-recipe-v1", 1),
        ("fvtr-input-recipe-v2", 2),
        ("fvtr-input-recipe-v3", 3),
    ):
        raise ValueError("Unsupported input recipe")
    return recipe, fingerprint(recipe)


def validate_ready(value, recipe_hash):
    digest = value.get("bundle_sha256", "")
    if (
        value.get("schema") != "fvtr-input-ready-v1"
        or value.get("recipe_sha256") != recipe_hash
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
        or value.get("snapshot") != "snapshots/" + digest
    ):
        raise ValueError(
            "Published input recipe/snapshot differs; use a new experiment prefix"
        )
    return value


def read_optional_json(storage, root, name, *, immutable=False):
    # Listing distinguishes a missing marker from permission/network failures.
    if not root.startswith("obs://") and not Path(root).exists():
        return None
    rows = storage.list(root)
    if not any(
        r["uri"].replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] == name for r in rows
    ):
        return None
    # Only callers checking a sealed, recipe-keyed receipt may opt out of fresh
    # mutable-control reads. Ready/status/pointers keep the default fresh path.
    read = storage.read_bytes if immutable else storage.read_control
    return json.loads(read(join(root, name)))


def resolve_ready(storage, roots, recipe_hash):
    found, errors = [], []
    for root in roots:
        try:
            value = read_optional_json(storage, root, "ready.json")
            if value is not None:
                found.append(validate_ready(value, recipe_hash))
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    if found:
        if any(value != found[0] for value in found[1:]):
            raise ValueError(
                "Input mirrors disagree; refusing to select different snapshots"
            )
        return found[0]
    if errors:
        raise IOError(f"Cannot resolve experiment inputs: {errors}")
    return None


def validate_payload(local, recipe):
    if recipe.get("builder_version") == 3:
        from .upsampling_experiment import validate_payload as validate_upsampling

        return validate_upsampling(local, recipe)
    local = Path(local)
    files = input_files(recipe)
    if recipe.get("reuse_snapshot"):
        for name, key in ((FILES[0], "manifest_sha256"), (FILES[1], "window_sha256")):
            if sha256(local / name) != recipe["reuse_snapshot"][key]:
                raise ValueError(f"Pinned data snapshot differs: {key}")
    manifest = json.loads((local / FILES[0]).read_text(encoding="utf-8"))
    rows = [
        {k: scene[k] for k in ("id", "split", "frames")}
        for scene in sorted(manifest["scenes"], key=lambda s: s["id"])
    ]
    if fingerprint(rows) != recipe["catalog_sha256"]:
        raise ValueError("Scene/frame catalog changed from the audited v5 selection")
    if manifest["roots"] != {k: recipe[k] for k in ("rgb_cam_root", "depth_root")}:
        raise ValueError("Input data roots differ from recipe")
    windows = json.loads((local / FILES[1]).read_text(encoding="utf-8"))
    if windows["manifest_sha256"] != sha256(local / FILES[0]):
        raise ValueError("Validation windows refer to different manifest")
    for key in ("resolution", "views", "seed", "max_stride", "windows_per_scene"):
        if windows[key] != recipe[key]:
            raise ValueError(f"Validation protocol changed: {key}")
    if not windows.get("verification", {}).get("all_windows_decoded"):
        raise ValueError("Validation windows were not fully checked")
    metadata = json.loads((local / files[3]).read_text(encoding="utf-8"))
    if (
        "source_consumed_samples" in recipe
        and metadata.get("source_consumed_samples") != recipe["source_consumed_samples"]
    ):
        raise ValueError("Source sample stream offset differs")
    if (
        metadata["source_pointer"]["sha256"] != recipe["source_checkpoint_sha256"]
        or metadata["source_pointer"]["step"] != recipe["source_step"]
        or metadata["sha256"] != sha256(local / files[2])
    ):
        raise ValueError("Adapter initialization source differs")
    for key in ("encoder_sha256", "omega_sha256"):
        if metadata[key] != recipe[key]:
            raise ValueError(f"Pretrained base differs: {key}")
    if recipe.get("builder_version") == 2:
        if metadata.get("schema") != "fvtr-stage-init-v1":
            raise ValueError(
                "Scene training requires full partial-stage initialization"
            )
        extra = json.loads((local / files[4]).read_text(encoding="utf-8"))
        expected = recipe["multiview_evaluation"]
        if (
            extra.get("schema") != "fvtr-eval-windows-v1"
            or extra["manifest_sha256"] != sha256(local / files[0])
            or any(extra.get(k) != v for k, v in expected.items())
            or not extra.get("verification", {}).get("all_windows_decoded")
        ):
            raise ValueError("Multiview evaluation protocol differs or is unverified")
        scenes = {
            s["id"]: set(s["frames"]) for s in manifest["scenes"] if s["split"] == "val"
        }
        seen = {}
        for row in extra["windows"]:
            frames = row["frame_ids"]
            if (
                row["scene_id"] not in scenes
                or len(set(frames)) != expected["views"]
                or len(frames) != expected["views"]
                or not set(frames) <= scenes[row["scene_id"]]
            ):
                raise ValueError("Invalid multiview evaluation window")
            seen.setdefault(row["scene_id"], []).append(tuple(frames))
        if set(seen) != set(scenes) or any(
            len(v) != expected["windows_per_scene"] or len(set(v)) != len(v)
            for v in seen.values()
        ):
            raise ValueError("Multiview evaluation lost or duplicated scenes/windows")


def stage_snapshot(local, roots, ready, recipe, backend="auto"):
    prepare_dependencies(
        local,
        [join(root, ready["snapshot"]) for root in roots],
        backend=backend,
        required=input_files(recipe),
        schema="fvtr-experiment-v1",
        bundle_sha256=ready["bundle_sha256"],
    )
    validate_payload(local, recipe)
    atomic_json(Path(local) / "input_ready.json", ready)


def cached_snapshot(local, recipe):
    local = Path(local)
    marker = local / "input_ready.json"
    if not marker.exists():
        return None
    # A valid local pin is never silently changed to another release.
    ready = validate_ready(
        json.loads(marker.read_text(encoding="utf-8")), fingerprint(recipe)
    )
    return ready


def publish_snapshot(local, roots, recipe, storage=None):
    """Each destination is attempted independently; ready is written last.

    A preparation job has exactly one writer (node 0). Different initial
    preparation jobs must not write the same experiment prefix concurrently.
    """
    local = Path(local)
    storage = storage or Storage()
    bundle = read_bundle(
        local / "bundle.json", input_files(recipe), "fvtr-experiment-v1"
    )
    verify_local(local, bundle)
    validate_payload(local, recipe)
    digest = sha256(local / "bundle.json")
    ready = dict(
        schema="fvtr-input-ready-v1",
        recipe_sha256=fingerprint(recipe),
        bundle_sha256=digest,
        snapshot="snapshots/" + digest,
    )
    marker = local / "input_ready.json"
    atomic_json(marker, ready)
    errors = []
    for root in roots:
        try:
            existing = read_optional_json(storage, root, "ready.json")
            if existing is not None and existing != ready:
                raise ValueError("Published inputs already differ; refusing overwrite")
            entries = bundle["files"] + [dict(path="bundle.json", sha256=digest)]
            snapshot = join(root, ready["snapshot"])
            known = (
                {
                    r["uri"].replace("\\", "/")
                    for r in storage.list(snapshot, delimiter="")
                }
                if (snapshot.startswith("obs://") or Path(snapshot).exists())
                else set()
            )
            for item in entries:
                uri = join(snapshot, item["path"])
                if uri.replace("\\", "/") not in known:
                    storage.copy(str(local / item["path"]), uri)
                if storage.checksum(uri)["sha256"] != item["sha256"]:
                    print(f"Repairing damaged input object: {uri}", flush=True)
                    storage.copy(str(local / item["path"]), uri)
                    if storage.checksum(uri)["sha256"] != item["sha256"]:
                        raise ValueError(f"Remote input checksum differs: {uri}")
            # Never expose a partially uploaded payload via ready.json.
            if existing is None:
                current = read_optional_json(storage, root, "ready.json")
                if current is not None and current != ready:
                    raise ValueError("Another preparation published different inputs")
                # OUTPUT_URL can be an object-store mount that rejects rename.
                # Stage atomically on local scratch, then copy the closed marker
                # just like any OBS object. Readback below gates job release.
                storage.copy(str(marker), join(root, "ready.json"))
            if json.loads(storage.read_control(join(root, "ready.json"))) != ready:
                raise ValueError("Published ready marker changed concurrently")
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    atomic_json(
        local / "input_publication.json",
        dict(status="failed" if errors else "verified", errors=errors, ready=ready),
    )
    if errors:
        raise IOError(f"Input publication failed: {errors}")
    return ready


def wait_ready(
    storage, roots, recipe_hash, timeout=21600, interval=10, status_root=None
):
    deadline = time.monotonic() + timeout
    while True:
        ready = resolve_ready(storage, roots, recipe_hash)
        if ready is not None:
            return ready
        if status_root:
            status = read_optional_json(storage, status_root, "status.json")
            if (
                status
                and status.get("recipe_sha256") == recipe_hash
                and status.get("status") == "failed"
            ):
                raise RuntimeError(
                    f"Node 0 input preparation failed: {status.get('error')}"
                )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Timed out waiting for node 0 to prepare inputs; inspect its launcher log"
            )
        print(
            "Waiting for node 0 input publication (training has not started)",
            flush=True,
        )
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
