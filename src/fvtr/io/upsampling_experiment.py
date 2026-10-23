"""Pinned common-resolution data and paired windows for the v10 experiments.

Preparation is CPU-only and must run under the cluster compute keepalive wrapper.
Every retained frame's RGB/depth headers and calibrated camera are inspected;
pixel geometry is sampled for training and fully decoded for fixed evaluation.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import copy
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from fvtr.data.dl3dv import DL3DVOnline, load_frame, object_uri, resize_frame
from fvtr.data.sampling import InsufficientGeometryError
from fvtr.geometry import normalize_targets
from .artifacts import atomic_json, sha256, stage_checked
from .experiment import (
    cached_snapshot,
    fingerprint,
    publish_snapshot,
    read_optional_json,
    resolve_ready,
    stage_snapshot,
)
from .preparation import PreparationExchange
from .storage import Storage, join


PROTOCOLS = (
    ("lr", 1),
    ("lr", 2),
    ("lr", 4),
    ("lr", 8),
    ("lr", 16),
    ("hr", 1),
    ("hr", 2),
)
MANIFEST = "manifests/dl3dv_full.json"
AUDIT = "audit/resolution_audit.json"
SOURCE_MANIFEST = "source/manifest.json"
SOURCE_WINDOWS = "source/windows.json"
CROP_POLICY = "calibrated_principal_point_center_crop_no_source_upsampling_v1"


def window_file(scale, views):
    return f"manifests/dl3dv_eval_windows_{scale}_{views}v.json"


def input_files(recipe):
    return (
        MANIFEST,
        "initialization/stage.safetensors",
        "initialization/stage.json",
        AUDIT,
        SOURCE_MANIFEST,
        SOURCE_WINDOWS,
        *(window_file(scale, views) for scale, views in PROTOCOLS),
    )


def validate_recipe(recipe):
    if (recipe.get("schema"), recipe.get("builder_version")) != (
        "fvtr-input-recipe-v3",
        3,
    ):
        raise ValueError("Unsupported upsampling input recipe")
    low, high = recipe["low_resolution"], recipe["high_resolution"]
    if (
        len(low) != 2
        or len(high) != 2
        or any(type(n) is not int or n < 1 for n in low + high)
        or high != [2 * n for n in low]
        or recipe.get("frame_audit") != "all_rgb_depth_headers_and_cameras"
        or recipe.get("windows_per_scene", 0) < 1
        or recipe.get("max_stride", 0) < 1
        or not 0 < recipe.get("min_valid_fraction", 0) < 1
        or not 0 < recipe.get("depth_filter_quantile", 0) <= 1
    ):
        raise ValueError(
            "Require same-field-of-view 2x resolution and exhaustive frame metadata audit"
        )


def _catalog(manifest):
    return [
        {k: s[k] for k in ("id", "split", "frames")}
        for s in sorted(manifest["scenes"], key=lambda s: s["id"])
    ]


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _checked_cached(path, identity):
    if not path.exists():
        return None
    row = _read_json(path)
    if row.get("identity") != identity or row.get("content_sha256") != fingerprint(
        {k: v for k, v in row.items() if k != "content_sha256"}
    ):
        raise ValueError(f"Preparation cache identity/checksum differs: {path}")
    return row


def _save_receipt(path, row):
    row["content_sha256"] = fingerprint(
        {k: v for k, v in row.items() if k != "content_sha256"}
    )
    atomic_json(path, row)
    return row


def _validate_receipt(row, identity, kind, scene, recipe):
    if (
        row.get("identity") != identity
        or row.get("scene_id") != scene["id"]
        or row.get("content_sha256")
        != fingerprint({k: v for k, v in row.items() if k != "content_sha256"})
    ):
        raise ValueError("Preparation scene receipt identity/checksum differs")
    frames, high = scene["frames"], recipe["high_resolution"]
    if kind == "windows":
        anchors = row.get("anchors", [])
        starts = []
        if len(anchors) != recipe["windows_per_scene"]:
            raise ValueError("Paired receipt lacks all verified anchors")
        for anchor in anchors:
            ids = anchor.get("frame_ids", [])
            if (
                anchor.get("scene_id") != scene["id"]
                or len(ids) != 16
                or len(set(ids)) != 16
                or not set(ids).issubset(frames)
            ):
                raise ValueError("Paired receipt anchor differs from source frames")
            indices = [frames.index(frame) for frame in ids]
            stride = indices[1] - indices[0]
            if not 1 <= stride <= recipe["max_stride"] or indices != [
                indices[0] + i * stride for i in range(16)
            ]:
                raise ValueError("Paired receipt stride differs")
            starts.append(ids[0])
        if len(set(starts)) != len(starts) or not isinstance(row.get("rejected"), list):
            raise ValueError("Paired receipt duplicates a reference frame")
        return
    if row.get("split") != scene["split"] or row.get("source_frames") != len(frames):
        raise ValueError("HR receipt belongs to different source frames")
    status, evidence = row.get("status"), row.get("evidence", {})
    if status == "accepted":
        crop, shapes = row.get("minimum_crop_hw", []), row.get("shapes", [])
        digest = row.get("all_frame_metadata_sha256", "")
        samples = row.get("geometry_samples", [])
        expected = [
            frames[i]
            for i in sorted(set(np.linspace(0, len(frames) - 1, 3, dtype=int).tolist()))
        ]
        if (
            row.get("verified_frames") != len(frames)
            or len(crop) != 2
            or any(not np.isfinite(a) or a < b for a, b in zip(crop, high))
            or not shapes
            or any(len(s) != 2 or any(a < b for a, b in zip(s, high)) for s in shapes)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
            or [s.get("frame_id") for s in samples] != expected
            or any(
                set(s.get("valid_fraction", {})) != {"lr", "hr"}
                or any(
                    not recipe["min_valid_fraction"] <= f <= 1
                    for f in s["valid_fraction"].values()
                )
                for s in samples
            )
        ):
            raise ValueError(
                "Accepted HR receipt lacks complete calibrated shape/geometry proof"
            )
    elif status == "excluded":
        reason = row.get("reason")
        if reason == "source_dimensions_below_high_resolution":
            sample = {k: v for k, v in evidence.items() if k != "source"}
            valid = (
                evidence.get("source") == "pinned_source_audit"
                and sample in scene.get("audit", [])
                and len(sample.get("shape", [])) == 2
                and any(a < b for a, b in zip(sample["shape"], high))
            )
        elif reason == "calibrated_crop_below_high_resolution":
            crop = evidence.get("crop_hw", [])
            valid = (
                evidence.get("frame_id") in frames
                and len(crop) == 2
                and all(np.isfinite(a) and a > 0 for a in crop)
                and any(a < b for a, b in zip(crop, high))
                and len(evidence.get("shape", [])) == 2
                and len(evidence.get("camera_sha256", "")) == 64
            )
        elif reason == "sampled_geometry_below_threshold":
            fractions = evidence.get("valid_fraction", {})
            valid = (
                evidence.get("frame_id") in frames
                and fractions
                and set(fractions).issubset({"lr", "hr"})
                and all(0 <= f <= 1 for f in fractions.values())
                and any(f < recipe["min_valid_fraction"] for f in fractions.values())
            )
        else:
            valid = False
        if not valid:
            raise ValueError("Excluded HR receipt lacks source/crop/geometry evidence")
    else:
        raise ValueError("Unknown HR receipt status")


def _receipt_uri(root, recipe, kind, identity):
    return join(root, f"preparation-cache/{fingerprint(recipe)}/{kind}/{identity}.json")


def _publish_receipt(storage, roots, path, row, kind, scene, recipe):
    """Scene evidence is immutable by identity; damaged copies can be repaired."""
    _validate_receipt(row, row["identity"], kind, scene, recipe)
    errors = []
    expected = sha256(path)
    for root in roots:
        uri = _receipt_uri(root, recipe, kind, row["identity"])
        try:
            existing = None
            repaired = False
            if storage.object_size(uri) is not None:
                try:
                    existing = json.loads(storage.read_bytes(uri))
                    _validate_receipt(existing, row["identity"], kind, scene, recipe)
                except (ValueError, KeyError, TypeError, AttributeError):
                    print(f"Repairing damaged preparation receipt: {uri}", flush=True)
                    existing = None
                    repaired = True
            if existing is not None and existing != row:
                raise ValueError(
                    "Immutable preparation receipt has conflicting valid evidence"
                )
            if existing is None:
                storage.copy(str(path), uri)
            # Repair is the sole allowed overwrite of this otherwise immutable
            # key. Bypass MoXing's old content cache for that exceptional readback.
            actual = (
                hashlib.sha256(storage.read_control(uri)).hexdigest()
                if repaired
                else storage.checksum(uri)["sha256"]
            )
            if actual != expected:
                raise ValueError("Preparation receipt full SHA256 readback differs")
        except Exception as exc:
            errors.append(dict(root=root, path=uri, error=str(exc)))
    if errors:
        raise IOError(f"Preparation receipt double publication failed: {errors}")


def _restore_receipt(storage, roots, path, identity, kind, scene, recipe):
    try:
        row = _checked_cached(path, identity)
        if row is not None:
            _validate_receipt(row, identity, kind, scene, recipe)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        print(
            f"Discarding invalid local preparation receipt: {path}: {exc}", flush=True
        )
        row = None
    errors = []
    for root in roots:
        uri = _receipt_uri(root, recipe, kind, identity)
        try:
            if storage.object_size(uri) is None:
                continue
            remote = json.loads(storage.read_bytes(uri))
            _validate_receipt(remote, identity, kind, scene, recipe)
        except Exception as exc:
            errors.append(dict(path=uri, error=str(exc)))
            continue
        if row is not None and row != remote:
            raise ValueError(
                "Immutable preparation receipt has conflicting valid evidence"
            )
        row = remote
    if errors:
        print(
            json.dumps(dict(event="preparation_cache_read_errors", errors=errors)),
            flush=True,
        )
    if row is not None:
        atomic_json(path, row)
        _publish_receipt(storage, roots, path, row, kind, scene, recipe)
    return row


def _finish_receipt(storage, roots, path, row, kind, scene, recipe):
    row = _save_receipt(path, row)
    _publish_receipt(storage, roots, path, row, kind, scene, recipe)
    return row


def _shape_header(storage, uri, kind):
    """Bounded header reads; never allocate a full RGB or depth array here."""
    for attempt in range(storage.retries):
        try:
            with storage._open_read(uri) as stream:
                if kind == "png":
                    raw = stream.read(24)
                    if (
                        len(raw) != 24
                        or raw[:8] != b"\x89PNG\r\n\x1a\n"
                        or raw[12:16] != b"IHDR"
                    ):
                        raise ValueError(f"Invalid PNG header: {uri}")
                    width, height = struct.unpack(">II", raw[16:24])
                    shape = (height, width)
                else:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f"Unsupported depth NPY version: {version}")
                    if not np.issubdtype(dtype, np.floating):
                        raise ValueError(f"Non-floating depth: {uri}")
                if len(shape) != 2 or min(shape) <= 0:
                    raise ValueError(f"Invalid image/depth shape: {uri}")
                return tuple(shape)
        except Exception:
            if attempt + 1 == storage.retries:
                raise
            time.sleep(0.25 * 2**attempt)


def _crop_shape(shape, k, resolution):
    h, w = shape
    cx, cy = float(k[0, 2]), float(k[1, 2])
    if not 0 < cx < w or not 0 < cy < h:
        raise ValueError("Calibrated principal point lies outside the source image")
    cw, ch = 2 * min(cx, w - cx), 2 * min(cy, h - cy)
    th, tw = resolution
    if cw / ch > tw / th:
        cw = ch * tw / th
    else:
        ch = cw * th / tw
    return ch, cw


def _frame_metadata(storage, roots, scene_id, frame_id, resolution):
    rgb = _shape_header(storage, object_uri(roots, scene_id, frame_id, "rgb"), "png")
    depth = _shape_header(
        storage, object_uri(roots, scene_id, frame_id, "depth"), "npy"
    )
    if rgb != depth:
        raise ValueError(f"RGB/depth dimensions differ: {scene_id}/{frame_id}")
    raw = storage.read_bytes(
        object_uri(roots, scene_id, frame_id, "camera"), max_bytes=1024**2
    )
    with np.load(io.BytesIO(raw), allow_pickle=False) as camera:
        k, pose = camera["intrinsic"], camera["pose"]
        if (
            k.shape != (3, 3)
            or pose.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(pose).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(pose[:3, :3]) < 0.99
        ):
            raise ValueError(f"Invalid calibrated camera: {scene_id}/{frame_id}")
        crop = _crop_shape(rgb, k, resolution)
    return dict(
        frame_id=frame_id,
        shape=list(rgb),
        crop_hw=list(crop),
        camera_sha256=hashlib.sha256(raw).hexdigest(),
    )


def audit_scene(task):
    scene, roots, recipe, cache, backend, *extra = task
    cache_roots = extra[0] if extra else []
    storage = Storage(backend)
    identity = fingerprint(
        dict(recipe=recipe, scene=_catalog(dict(scenes=[scene]))[0], audit_version=1)
    )
    path = (
        Path(cache)
        / "metadata"
        / (hashlib.sha256(scene["id"].encode()).hexdigest() + ".json")
    )
    cached = _restore_receipt(
        storage, cache_roots, path, identity, "metadata", scene, recipe
    )
    if cached is not None:
        print(f"HR audit cached: {scene['id']} ({cached['status']})", flush=True)
        return cached
    high = recipe["high_resolution"]
    base = dict(
        identity=identity,
        scene_id=scene["id"],
        split=scene["split"],
        source_frames=len(scene["frames"]),
    )

    def exclude(reason, evidence):
        return _finish_receipt(
            storage,
            cache_roots,
            path,
            dict(**base, status="excluded", reason=reason, evidence=evidence),
            "metadata",
            scene,
            recipe,
        )

    for sample in scene.get("audit", []):
        if any(a < b for a, b in zip(sample["shape"], high)):
            return exclude(
                "source_dimensions_below_high_resolution",
                dict(source="pinned_source_audit", **sample),
            )
    summary = hashlib.sha256()
    shapes, crops = set(), []
    for index, frame_id in enumerate(scene["frames"]):
        row = _frame_metadata(storage, roots, scene["id"], frame_id, high)
        if any(a < b for a, b in zip(row["crop_hw"], high)):
            return exclude("calibrated_crop_below_high_resolution", row)
        summary.update(fingerprint(row).encode())
        shapes.add(tuple(row["shape"]))
        crops.append(row["crop_hw"])
        if (index + 1) % 50 == 0 or index + 1 == len(scene["frames"]):
            print(
                f"HR frame audit {scene['id']}: {index + 1}/{len(scene['frames'])}",
                flush=True,
            )
    geometry = []
    for index in sorted(
        set(np.linspace(0, len(scene["frames"]) - 1, 3, dtype=int).tolist())
    ):
        frame_id = scene["frames"][index]
        frame = load_frame(
            storage, roots, scene["id"], frame_id, recipe["depth_filter_quantile"]
        )
        row = dict(frame_id=frame_id, valid_fraction={})
        for scale, resolution in (("lr", recipe["low_resolution"]), ("hr", high)):
            fraction = float(resize_frame(frame, resolution)["valid"].mean())
            row["valid_fraction"][scale] = fraction
            if fraction < recipe["min_valid_fraction"]:
                return exclude("sampled_geometry_below_threshold", row)
        geometry.append(row)
    return _finish_receipt(
        storage,
        cache_roots,
        path,
        dict(
            **base,
            status="accepted",
            verified_frames=len(scene["frames"]),
            all_frame_metadata_sha256=summary.hexdigest(),
            shapes=[list(s) for s in sorted(shapes)],
            minimum_crop_hw=np.min(crops, axis=0).tolist(),
            geometry_samples=geometry,
        ),
        "metadata",
        scene,
        recipe,
    )


def merge_audit(source, shards, recipe):
    expected = sorted(source["scenes"], key=lambda s: s["id"])
    by_id = {scene["id"]: scene for scene in expected}
    rows = []
    for rank, shard in enumerate(shards):
        if (
            shard.get("recipe_sha256") != fingerprint(recipe)
            or shard.get("node_rank") != rank
            or shard.get("nodes") != len(shards)
        ):
            raise ValueError("HR audit shard identity/topology differs")
        if [r["scene_id"] for r in shard["scenes"]] != [
            s["id"] for s in expected[rank :: len(shards)]
        ]:
            raise ValueError("HR audit shard omitted, duplicated or reordered scenes")
        for row in shard["scenes"]:
            if row.get("content_sha256") != fingerprint(
                {k: v for k, v in row.items() if k != "content_sha256"}
            ):
                raise ValueError("HR audit scene receipt checksum differs")
            scene = by_id[row["scene_id"]]
            identity = fingerprint(
                dict(
                    recipe=recipe,
                    scene=_catalog(dict(scenes=[scene]))[0],
                    audit_version=1,
                )
            )
            _validate_receipt(row, identity, "metadata", scene, recipe)
            if (
                row.get("identity") != identity
                or row.get("source_frames") != len(scene["frames"])
                or row.get("split") != scene["split"]
            ):
                raise ValueError("HR audit receipt belongs to different source frames")
            if row["status"] == "accepted" and (
                row.get("verified_frames") != len(scene["frames"])
                or any(
                    a < b
                    for a, b in zip(
                        row.get("minimum_crop_hw", [0, 0]), recipe["high_resolution"]
                    )
                )
            ):
                raise ValueError(
                    "Accepted HR scene lacks complete calibrated frame verification"
                )
            if row["status"] == "excluded" and row.get("reason") not in (
                "source_dimensions_below_high_resolution",
                "calibrated_crop_below_high_resolution",
                "sampled_geometry_below_threshold",
            ):
                raise ValueError(
                    "Cannot classify unexpected/I/O errors as excluded data"
                )
        rows.extend(shard["scenes"])
    rows.sort(key=lambda r: r["scene_id"])
    accepted = {r["scene_id"] for r in rows if r["status"] == "accepted"}
    if any(r["status"] not in ("accepted", "excluded") for r in rows):
        raise ValueError("Unknown HR audit result")
    result = copy.deepcopy(source)
    result["scenes"] = [s for s in expected if s["id"] in accepted]
    excluded = [r for r in rows if r["status"] == "excluded"]
    if not all(
        any(s["split"] == split for s in result["scenes"]) for split in ("train", "val")
    ):
        raise ValueError("Common HR catalog needs both train and val scenes")
    report = dict(
        schema="fvtr-resolution-audit-v1",
        recipe_sha256=fingerprint(recipe),
        source_manifest_sha256=recipe["reuse_snapshot"]["manifest_sha256"],
        source_scene_count=len(expected),
        retained_scene_count=len(accepted),
        retained_scenes={
            split: sum(s["split"] == split for s in result["scenes"])
            for split in ("train", "val")
        },
        source_catalog_sha256=recipe["catalog_sha256"],
        derived_catalog_sha256=fingerprint(_catalog(result)),
        excluded=excluded,
        accepted=[r for r in rows if r["status"] == "accepted"],
        scope="Every retained frame: RGB/depth header and calibrated camera. Training pixels: three frames per scene. All fixed evaluation pixels separately decoded. No source upsampling.",
    )
    result["resolution_selection"] = {
        k: report[k]
        for k in (
            "schema",
            "recipe_sha256",
            "source_manifest_sha256",
            "derived_catalog_sha256",
        )
    }
    result["resolution_selection"].update(
        high_resolution=recipe["high_resolution"], excluded=excluded
    )
    return result, report


def verify_paired_scene(task):
    manifest_path, scene, recipe, cache, backend, *extra = task
    cache_roots = extra[0] if extra else []
    storage = Storage(backend)
    manifest_sha = sha256(manifest_path)
    identity = fingerprint(
        dict(
            manifest_sha256=manifest_sha,
            recipe=recipe,
            scene_id=scene["id"],
            paired_windows_version=1,
        )
    )
    path = (
        Path(cache)
        / "windows"
        / (hashlib.sha256(scene["id"].encode()).hexdigest() + ".json")
    )
    cached = _restore_receipt(
        storage, cache_roots, path, identity, "windows", scene, recipe
    )
    if cached is not None:
        return cached
    datasets = {
        scale: DL3DVOnline(
            manifest_path,
            "val",
            views=16,
            resolution=recipe[f"{'low' if scale == 'lr' else 'high'}_resolution"],
            backend=backend,
            min_valid_fraction=recipe["min_valid_fraction"],
        )
        for scale in ("lr", "hr")
    }
    # A single verified 16-frame anchor supplies all prefixes, preserving reference identity.
    frames = scene["frames"]
    if len(frames) < 16:
        raise ValueError(f"Cannot construct 16-view evaluation for {scene['id']}")
    key = int(hashlib.sha256(scene["id"].encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(np.random.SeedSequence([recipe["seed"], key]))
    count, limit = (
        recipe["windows_per_scene"],
        min(recipe["max_stride"], (len(frames) - 1) // 15),
    )
    selected, starts_used, rejected = [], set(), []
    for window in range(count):
        for attempt in range(64):
            stride = (
                int(np.rint(np.geomspace(1, limit, count)[window]))
                if attempt == 0
                else int(rng.integers(1, limit + 1))
            )
            starts = len(frames) - 15 * stride
            lo, hi = (
                (window * starts // count, (window + 1) * starts // count)
                if attempt == 0
                else (0, starts)
            )
            start = int(rng.integers(lo, max(lo + 1, hi)))
            if start in starts_used:
                continue
            ids = [start + j * stride for j in range(16)]
            try:
                for scale, dataset in datasets.items():
                    sample = dataset._load_window(scene, ids, window)
                    for views in (1, 2, 4, 8, 16) if scale == "lr" else (1, 2):
                        prefix = {
                            k: v[:views]
                            if isinstance(v, torch.Tensor)
                            and v.ndim > 0
                            and v.shape[0] == 16
                            else v
                            for k, v in sample.items()
                        }
                        normalize_targets(torch.utils.data.default_collate([prefix]))
            except InsufficientGeometryError as exc:
                rejected.append(
                    dict(window=window, attempt=attempt, details=exc.details)
                )
                continue
            selected.append(
                dict(scene_id=scene["id"], frame_ids=[frames[i] for i in ids])
            )
            starts_used.add(start)
            break
        else:
            raise ValueError(
                f"No valid unique paired evaluation anchor for {scene['id']}"
            )
    print(f"Paired LR/HR windows verified: {scene['id']}", flush=True)
    return _finish_receipt(
        storage,
        cache_roots,
        path,
        dict(
            identity=identity, scene_id=scene["id"], anchors=selected, rejected=rejected
        ),
        "windows",
        scene,
        recipe,
    )


def merge_windows(manifest, manifest_sha, shards, recipe):
    scenes = sorted(s["id"] for s in manifest["scenes"] if s["split"] == "val")
    by_id = {s["id"]: s for s in manifest["scenes"]}
    rows = []
    for rank, shard in enumerate(shards):
        if (
            shard.get("recipe_sha256") != fingerprint(recipe)
            or shard.get("manifest_sha256") != manifest_sha
            or shard.get("node_rank") != rank
            or shard.get("nodes") != len(shards)
        ):
            raise ValueError("Paired window shard identity differs")
        if [r["scene_id"] for r in shard["scenes"]] != scenes[rank :: len(shards)]:
            raise ValueError("Paired windows omitted or duplicated scenes")
        for row in shard["scenes"]:
            if row.get("content_sha256") != fingerprint(
                {k: v for k, v in row.items() if k != "content_sha256"}
            ):
                raise ValueError("Paired window cache checksum differs")
            identity = fingerprint(
                dict(
                    manifest_sha256=manifest_sha,
                    recipe=recipe,
                    scene_id=row["scene_id"],
                    paired_windows_version=1,
                )
            )
            _validate_receipt(row, identity, "windows", by_id[row["scene_id"]], recipe)
        rows.extend(shard["scenes"])
    rows.sort(key=lambda r: r["scene_id"])
    anchors = [w for r in rows for w in r["anchors"]]
    paired_sha = fingerprint(anchors)
    outputs = {}
    for scale, views in PROTOCOLS:
        outputs[window_file(scale, views)] = dict(
            schema="fvtr-eval-windows-v1",
            manifest_sha256=manifest_sha,
            views=views,
            resolution=recipe["low_resolution" if scale == "lr" else "high_resolution"],
            seed=recipe["seed"],
            max_stride=recipe["max_stride"],
            windows_per_scene=recipe["windows_per_scene"],
            windows=[
                dict(scene_id=w["scene_id"], frame_ids=w["frame_ids"][:views])
                for w in anchors
            ],
            paired_anchor_sha256=paired_sha,
            crop_policy=CROP_POLICY,
            crop_aspect_ratio_hw=recipe["low_resolution"],
            verification=dict(
                all_windows_decoded=True,
                normalized_geometry_checked=True,
                construction_version=1,
                rejected_candidates=[
                    dict(scene_id=r["scene_id"], **x)
                    for r in rows
                    for x in r["rejected"]
                ],
                repair_policy="At most 64 same-scene anchor candidates before publication; only insufficient geometry may be repaired; all protocols share accepted references.",
            ),
        )
    return outputs


def validate_payload(local, recipe):
    validate_recipe(recipe)
    local = Path(local)
    source = _read_json(local / SOURCE_MANIFEST)
    if (
        sha256(local / SOURCE_MANIFEST) != recipe["reuse_snapshot"]["manifest_sha256"]
        or sha256(local / SOURCE_WINDOWS) != recipe["reuse_snapshot"]["window_sha256"]
        or fingerprint(_catalog(source)) != recipe["catalog_sha256"]
    ):
        raise ValueError("Pinned v10 source catalog/windows differ")
    if (
        source["roots"] != {k: recipe[k] for k in ("rgb_cam_root", "depth_root")}
        or source.get("depth_filter_quantile") != recipe["depth_filter_quantile"]
    ):
        raise ValueError("Pinned source data roots differ")
    manifest, report = _read_json(local / MANIFEST), _read_json(local / AUDIT)
    expected, expected_report = merge_audit(
        source,
        [
            dict(
                recipe_sha256=fingerprint(recipe),
                node_rank=0,
                nodes=1,
                scenes=sorted(
                    report["accepted"] + report["excluded"], key=lambda r: r["scene_id"]
                ),
            )
        ],
        recipe,
    )
    if manifest != expected or report != expected_report:
        raise ValueError("Common resolution catalog/audit differs")
    sha = sha256(local / MANIFEST)
    scene_frames = {
        s["id"]: s["frames"] for s in manifest["scenes"] if s["split"] == "val"
    }
    anchors, pair_hash = None, None
    for scale, views in PROTOCOLS:
        protocol = _read_json(local / window_file(scale, views))
        if (
            protocol.get("schema") != "fvtr-eval-windows-v1"
            or protocol.get("manifest_sha256") != sha
            or protocol.get("views") != views
            or protocol.get("resolution")
            != recipe["low_resolution" if scale == "lr" else "high_resolution"]
            or not protocol.get("verification", {}).get("all_windows_decoded")
            or not protocol.get("verification", {}).get("normalized_geometry_checked")
        ):
            raise ValueError("Paired evaluation protocol differs or is unverified")
        for key in ("seed", "max_stride", "windows_per_scene"):
            if protocol.get(key) != recipe[key]:
                raise ValueError("Paired evaluation sampling protocol differs")
        if (
            protocol.get("crop_policy") != CROP_POLICY
            or protocol.get("crop_aspect_ratio_hw") != recipe["low_resolution"]
        ):
            raise ValueError("Paired evaluation crop protocol differs")
        observed = {}
        for row in protocol["windows"]:
            frames = row["frame_ids"]
            if (
                row["scene_id"] not in scene_frames
                or len(frames) != views
                or len(set(frames)) != views
                or not set(frames) <= set(scene_frames[row["scene_id"]])
            ):
                raise ValueError("Invalid paired window identity")
            observed.setdefault(row["scene_id"], []).append(tuple(frames))
        if set(observed) != set(scene_frames) or any(
            len(w) != recipe["windows_per_scene"] or len(set(w)) != len(w)
            for w in observed.values()
        ):
            raise ValueError("Paired evaluation omitted or duplicated windows")
        if anchors is None:
            anchors = [(w["scene_id"], w["frame_ids"][0]) for w in protocol["windows"]]
            pair_hash = protocol["paired_anchor_sha256"]
        elif (
            anchors != [(w["scene_id"], w["frame_ids"][0]) for w in protocol["windows"]]
            or pair_hash != protocol["paired_anchor_sha256"]
        ):
            raise ValueError("Evaluation protocols use different reference anchors")
    longest = _read_json(local / window_file("lr", 16))["windows"]
    if fingerprint(longest) != pair_hash:
        raise ValueError("Paired anchor fingerprint differs")
    for scale, views in PROTOCOLS:
        windows = _read_json(local / window_file(scale, views))["windows"]
        if windows != [
            dict(scene_id=w["scene_id"], frame_ids=w["frame_ids"][:views])
            for w in longest
        ]:
            raise ValueError(
                "Paired protocols are not prefixes of the same frame windows"
            )
    metadata = _read_json(local / "initialization/stage.json")
    if (
        metadata.get("schema") != "fvtr-stage-init-v1"
        or metadata["sha256"] != sha256(local / "initialization/stage.safetensors")
        or metadata["source_pointer"]["sha256"] != recipe["source_checkpoint_sha256"]
        or metadata["source_pointer"]["step"] != recipe["source_step"]
        or metadata.get("source_consumed_samples") != recipe["source_consumed_samples"]
    ):
        raise ValueError("Pinned v10 initializer differs")
    if any(metadata[k] != recipe[k] for k in ("encoder_sha256", "omega_sha256")):
        raise ValueError("Pinned v10 pretrained base differs")


def _worker_init():
    torch.set_num_threads(1)


def _parallel(function, tasks, workers, backend):
    # MoXing's module-level state is isolated per worker, not concurrently mutated
    # by threads. Local tests use threads; no accelerator runtime is imported here.
    pool = (
        ThreadPoolExecutor(max_workers=workers)
        if backend == "local"
        else ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
        )
    )
    try:
        pending = {
            pool.submit(function, task): index for index, task in enumerate(tasks)
        }
        rows = [None] * len(tasks)
        for future in as_completed(pending):
            rows[pending[future]] = future.result()
    except BaseException:
        # Do not finish thousands of queued scenes after an I/O/camera failure.
        # Active bounded scene tasks can finish their current worker operation.
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return rows


def _peer_failure(storage, status_root, recipe, nodes):
    for node in range(nodes):
        status = read_optional_json(
            storage, join(status_root, f"node{node}"), "status.json"
        )
        if (
            status
            and status.get("recipe_sha256") == fingerprint(recipe)
            and status.get("status") == "failed"
        ):
            raise RuntimeError(f"Preparation node {node} failed: {status.get('error')}")


def _wait_dual_ready(
    storage, local, roots, ready, recipe, status_root, nodes, timeout, interval
):
    """Keep followers inside preparation until both immutable copies are verified."""
    entries = _read_json(Path(local) / "bundle.json")["files"] + [
        dict(path="bundle.json", sha256=ready["bundle_sha256"])
    ]
    deadline = time.monotonic() + timeout
    while True:
        _peer_failure(storage, status_root, recipe, nodes)
        errors = []
        for root in roots:
            try:
                marker = read_optional_json(storage, root, "ready.json")
                if marker is None:
                    raise FileNotFoundError("Required input ready marker is missing")
                if marker != ready:
                    raise ValueError(
                        "Required input mirror published a different snapshot"
                    )
                for item in entries:
                    uri = join(root, ready["snapshot"], item["path"])
                    if storage.checksum(uri)["sha256"] != item["sha256"]:
                        raise IOError(f"Required input copy SHA256 differs: {uri}")
            except ValueError:
                raise
            except Exception as exc:
                errors.append(dict(root=root, error=str(exc)))
        if not errors:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Both input copies are not verified: {errors}")
        print(
            f"Preparation: waiting for node 0 to repair input copies: {errors}",
            flush=True,
        )
        time.sleep(min(interval, max(0, deadline - time.monotonic())))


def ensure_upsampling_inputs(
    local,
    roots,
    recipe,
    deps,
    node_rank,
    build=False,
    backend="auto",
    workers=8,
    timeout=86400,
    interval=10,
    status_root=None,
    nodes=1,
):
    try:
        return _ensure_upsampling_inputs(
            local,
            roots,
            recipe,
            deps,
            node_rank,
            build,
            backend,
            workers,
            timeout,
            interval,
            status_root,
            nodes,
        )
    except Exception as exc:
        # Publish promptly before peer exchange waits expire. The job-scoped
        # INPUT_ATTEMPT_ID must change on a retry after preparation failure.
        if status_root:
            path = Path(local).with_name(Path(local).name + ".building") / "failed.json"
            atomic_json(
                path,
                dict(
                    status="failed",
                    recipe_sha256=fingerprint(recipe),
                    node_rank=node_rank,
                    error=str(exc),
                    unix_time=time.time(),
                ),
            )
            try:
                Storage(backend).copy(
                    str(path), join(status_root, f"node{node_rank}/status.json")
                )
            except Exception as publication_error:
                print(
                    f"Preparation failure marker could not be published: {publication_error}",
                    flush=True,
                )
        raise


def _ensure_upsampling_inputs(
    local,
    roots,
    recipe,
    deps,
    node_rank,
    build,
    backend,
    workers,
    timeout,
    interval,
    status_root,
    nodes,
):
    validate_recipe(recipe)
    if not status_root:
        raise ValueError(
            "Upsampling preparation requires a job-scoped shared status root"
        )
    local = Path(local)
    work = local.with_name(local.name + ".building")
    work.mkdir(parents=True, exist_ok=True)
    tag = work / "recipe.json"
    if tag.exists() and _read_json(tag) != recipe:
        raise ValueError("Build directory belongs to another upsampling recipe")
    atomic_json(tag, recipe)
    storage = Storage(backend)
    ready = cached_snapshot(local, recipe) or resolve_ready(
        storage, roots, fingerprint(recipe)
    )
    if ready is not None:
        stage_snapshot(local, roots, ready, recipe, backend)
        if node_rank == 0:
            publish_snapshot(local, roots, recipe, storage)
        else:
            _wait_dual_ready(
                storage,
                local,
                roots,
                ready,
                recipe,
                status_root,
                nodes,
                timeout,
                interval,
            )
        return ready
    exchange = PreparationExchange(
        storage, status_root, work / "exchange", recipe, nodes, timeout, interval
    )
    if node_rank == 0:
        if not build:
            raise FileNotFoundError("Upsampling experiment inputs are not prepared")
        exchange.publish("plan", dict(mode="build"))
    if exchange.wait("plan")["payload"].get("mode") != "build" or not build:
        raise ValueError("Upsampling preparation mode differs")
    reuse = recipe["reuse_snapshot"]
    for target, name, key in (
        (SOURCE_MANIFEST, MANIFEST, "manifest_sha256"),
        (SOURCE_WINDOWS, "manifests/dl3dv_eval_windows.json", "window_sha256"),
    ):
        path = work / target
        if not path.exists() or sha256(path) != reuse[key]:
            stage_checked(
                storage, path, [join(root, name) for root in reuse["roots"]], reuse[key]
            )
    source = _read_json(work / SOURCE_MANIFEST)
    if fingerprint(_catalog(source)) != recipe["catalog_sha256"] or source["roots"] != {
        k: recipe[k] for k in ("rgb_cam_root", "depth_root")
    }:
        raise ValueError("Pinned input catalog differs")
    assigned = sorted(source["scenes"], key=lambda s: s["id"])[node_rank::nodes]
    print(
        f"HR audit node {node_rank}/{nodes}: {len(assigned)} scenes, {sum(len(s['frames']) for s in assigned)} frames; bounded RGB/depth headers plus camera; cached scene receipts reused",
        flush=True,
    )
    rows = _parallel(
        audit_scene,
        [
            (s, source["roots"], recipe, str(work / "audit-cache"), backend, roots)
            for s in assigned
        ],
        workers,
        backend,
    )
    shard = work / "shards" / f"audit-{nodes}-{node_rank}.json"
    atomic_json(
        shard,
        dict(
            recipe_sha256=fingerprint(recipe),
            node_rank=node_rank,
            nodes=nodes,
            scenes=rows,
        ),
    )
    exchange.publish(f"audit-node{node_rank}", files={"audit.json": shard})
    if node_rank == 0:
        shards = [
            _read_json(
                exchange.fetch(f"audit-node{i}", work / "received" / f"node{i}")[
                    "audit.json"
                ]
            )
            for i in range(nodes)
        ]
        manifest, report = merge_audit(source, shards, recipe)
        atomic_json(work / MANIFEST, manifest)
        atomic_json(work / AUDIT, report)
        print(
            f"Common LR/HR catalog: {report['retained_scenes']}, excluded {len(report['excluded'])} scenes",
            flush=True,
        )
        exchange.publish(
            "catalog",
            files={"manifest.json": work / MANIFEST, "audit.json": work / AUDIT},
        )
    catalog = exchange.fetch("catalog", work / "verified-catalog")
    manifest = _read_json(catalog["manifest.json"])
    assigned = sorted(
        (s for s in manifest["scenes"] if s["split"] == "val"), key=lambda s: s["id"]
    )[node_rank::nodes]
    rows = _parallel(
        verify_paired_scene,
        [
            (
                str(catalog["manifest.json"]),
                s,
                recipe,
                str(work / "window-cache"),
                backend,
                roots,
            )
            for s in assigned
        ],
        workers,
        backend,
    )
    shard = work / "shards" / f"windows-{nodes}-{node_rank}.json"
    atomic_json(
        shard,
        dict(
            recipe_sha256=fingerprint(recipe),
            manifest_sha256=sha256(catalog["manifest.json"]),
            node_rank=node_rank,
            nodes=nodes,
            scenes=rows,
        ),
    )
    exchange.publish(f"windows-node{node_rank}", files={"windows.json": shard})
    if node_rank == 0:
        shards = [
            _read_json(
                exchange.fetch(f"windows-node{i}", work / "received" / f"node{i}")[
                    "windows.json"
                ]
            )
            for i in range(nodes)
        ]
        for name, protocol in merge_windows(
            manifest, sha256(work / MANIFEST), shards, recipe
        ).items():
            atomic_json(work / name, protocol)
        project = Path(__file__).resolve().parents[3]

        def run(script, *args):
            subprocess.run(
                [sys.executable, str(project / "scripts" / script), *map(str, args)],
                check=True,
                cwd=project,
            )

        initialization = work / "initialization"
        metadata, weights = (
            initialization / "stage.json",
            initialization / "stage.safetensors",
        )
        old = _read_json(metadata) if metadata.exists() else {}
        if (
            not weights.exists()
            or old.get("sha256") != sha256(weights)
            or old.get("source_pointer", {}).get("sha256")
            != recipe["source_checkpoint_sha256"]
        ):
            temporary = work / ("stage-export-" + uuid.uuid4().hex)
            run(
                "export_stage.py",
                "--run-root",
                recipe["source_run"],
                "--pointer",
                "best",
                "--expected-sha256",
                recipe["source_checkpoint_sha256"],
                "--cache",
                work / "checkpoint-cache",
                "--output",
                temporary,
                "--backend",
                backend,
            )
            initialization.mkdir(exist_ok=True)
            for name in ("stage.safetensors", "stage.json"):
                os.replace(temporary / name, initialization / name)
            temporary.rmdir()
        validate_payload(work, recipe)
        run(
            "package_experiment.py",
            "--local",
            work,
            "--name",
            recipe["name"],
            "--recipe",
            tag,
        )
        ready = publish_snapshot(work, roots, recipe, storage)
        exchange.publish("release", dict(ready=ready))
    ready = exchange.wait("release")["payload"]["ready"]
    stage_snapshot(local, roots, ready, recipe, backend)
    print("Upsampling experiment inputs verified:", ready["bundle_sha256"], flush=True)
    return ready
