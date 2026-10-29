"""Read-only WAI MVS-Synth RGB, metric z-depth and OpenCV camera adapter.

``fvtr-mvs-synth-v1`` pins ``roots.source_root`` and scene rows containing
``id``, ``split``, ordered ``frames``, ``metadata_sha256`` and ``frame_entries``.
The latter maps each frame ID to its original WAI frame record (image/depth
relative paths, h/w, fl_x/fl_y/cx/cy, and camera-to-world transform_matrix).
Manifest camera_model/convention/pose_type/depth_type/scale_type are explicit.
No source object is rewritten and no DL3DV depth quantile filter is applied.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import PurePosixPath

import numpy as np
import torch
from PIL import Image

from fvtr.io.storage import join

from .dl3dv import SceneWindowDataset, resize_frame

SCHEMA = "fvtr-mvs-synth-v1"
SUPERVISION = (
    "MVS-Synth synthetic GT z-depth; metric source; normalized scene evaluation"
)


def _shape(value, name):
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(type(v) is not int or v <= 0 for v in value)
    ):
        raise ValueError(f"{name} must contain two positive integer dimensions")
    return tuple(value)


def data_transform_spec(resolution=(1088, 1920), content_resolution=(1080, 1920)):
    """Canonical geometry identity shared by preparation, windows and training."""
    h, w = _shape(resolution, "resolution")
    ch, cw = _shape(content_resolution, "content_resolution")
    if h < ch or w < cw or (h - ch) % 2 or (w - cw) % 2:
        raise ValueError("Network resolution must allow symmetric integer padding")
    return {
        "version": 1,
        "dataset": "mvs_synth",
        "content_resolution": [ch, cw],
        "resolution": [h, w],
        "crop_policy": "calibrated_principal_point_center_no_upsampling",
        "rgb_resampling": "bilinear",
        "depth_resampling": "nearest",
        "padding_tblr": [(h - ch) // 2, (h - ch) // 2, (w - cw) // 2, (w - cw) // 2],
        "padding_rgb": 0,
        "padding_depth": 0,
        "padding_valid": False,
        "depth_validity": "finite_and_positive_no_quantile_clip",
        "supervision_source": "mvs_synth_source_gt",
        "depth_type": "z",
        "scale_type": "metric",
        "camera_convention": "opencv",
        "pose_type": "camera_to_world",
    }


def data_transform_sha256(spec):
    return hashlib.sha256(
        json.dumps(
            spec, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def camera_from_entry(entry):
    """Validate rather than repair the original pinhole camera and SE(3) pose."""
    k = np.array(
        [[entry["fl_x"], 0, entry["cx"]], [0, entry["fl_y"], entry["cy"]], [0, 0, 1]],
        dtype=np.float64,
    )
    pose = np.asarray(entry["transform_matrix"], dtype=np.float64)
    h, w = _shape([entry["h"], entry["w"]], "Source shape")
    if (
        not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not 0 < k[0, 2] < w
        or not 0 < k[1, 2] < h
    ):
        raise ValueError("Invalid MVS-Synth pinhole intrinsics")
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4, rtol=0)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=1e-4, rtol=0)
    ):
        raise ValueError("MVS-Synth camera is not SE(3)")
    return k.astype(np.float32), pose.astype(np.float32)


def _identity(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _relative_path(value, frame_id, modality):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError(f"Invalid MVS-Synth {modality} path")
    path = PurePosixPath(value)
    suffix = ".png" if modality == "image" else ".exr"
    folder = "images" if modality == "image" else "depth"
    if (
        value != f"{folder}/{frame_id}{suffix}"
        or path.is_absolute()
        or ".." in path.parts
    ):
        raise ValueError(f"MVS-Synth {modality} path does not match frame identity")
    return value


def validate_frame_entry(entry, frame_id):
    _identity(frame_id, "frame ID")
    if entry.get("frame_name") != frame_id:
        raise ValueError("MVS-Synth frame_name does not match pinned frame ID")
    _relative_path(entry["image"], frame_id, "image")
    _relative_path(entry["depth"], frame_id, "depth")
    if "file_path" in entry and entry["file_path"] != entry["image"]:
        raise ValueError("MVS-Synth image/file_path disagree")
    return camera_from_entry(entry)


def validate_scene_metadata(meta, scene_id):
    """Return original, identity-checked frame records for a preparation manifest."""
    _identity(scene_id, "scene ID")
    expected = {
        "dataset_name": "mvs_synth",
        "scene_name": scene_id,
        "camera_model": "PINHOLE",
        "camera_convention": "opencv",
        "scale_type": "metric",
        "shared_intrinsics": False,
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unsupported MVS-Synth scene metadata: {scene_id}")
    entries = {}
    for entry in meta["frames"]:
        name = entry["frame_name"]
        validate_frame_entry(entry, name)
        if name in entries:
            raise ValueError(f"Duplicate MVS-Synth frame ID: {scene_id}/{name}")
        entries[name] = entry
    if not entries:
        raise ValueError(f"Empty MVS-Synth scene: {scene_id}")
    return entries


def decode_depth(blob, expected_shape=None):
    """Decode EXR Y HALF/FLOAT directly from bytes; never create a temporary file.

    Check the header before allocating pixels. Source MVS-Synth uses one full
    resolution Y HALF channel. FLOAT is accepted without changing depth units.
    """
    import Imath
    import OpenEXR

    exr = OpenEXR.InputFile(io.BytesIO(blob))
    try:
        header = exr.header()
        window = header["dataWindow"]
        h = window.max.y - window.min.y + 1
        w = window.max.x - window.min.x + 1
        if (
            window.min.x != 0
            or window.min.y != 0
            or h <= 0
            or w <= 0
            or h * w > 64 * 1024**2
            or (expected_shape is not None and (h, w) != tuple(expected_shape))
        ):
            raise ValueError("MVS-Synth EXR data window differs from source image")
        display = header["displayWindow"]
        if (
            display.min.x != 0
            or display.min.y != 0
            or display.max.x != w - 1
            or display.max.y != h - 1
        ):
            raise ValueError("MVS-Synth EXR display/data windows differ")
        channels = header["channels"]
        if set(channels) != {"Y"}:
            raise ValueError("MVS-Synth EXR must contain exactly one Y depth channel")
        channel = channels["Y"]
        if (
            channel.xSampling != 1
            or channel.ySampling != 1
            or channel.type.v not in (Imath.PixelType.HALF, Imath.PixelType.FLOAT)
        ):
            raise ValueError("MVS-Synth EXR depth must be unsampled HALF or FLOAT")
        pixels = exr.channel("Y", Imath.PixelType(Imath.PixelType.FLOAT))
        if len(pixels) != h * w * 4:
            raise ValueError("MVS-Synth EXR decoded pixel count mismatch")
        return np.frombuffer(pixels, dtype=np.float32).reshape(h, w).copy()
    finally:
        exr.close()


def load_frame(storage, roots, scene_id, entry, expected_sha256=None):
    k, pose = validate_frame_entry(entry, entry["frame_name"])
    _identity(scene_id, "scene ID")
    blobs = {
        modality: storage.read_bytes(
            join(roots["source_root"], scene_id, entry[modality])
        )
        for modality in ("image", "depth")
    }
    if expected_sha256 is not None:
        for modality, blob in blobs.items():
            if hashlib.sha256(blob).hexdigest() != expected_sha256[modality]:
                raise ValueError(
                    f"MVS-Synth payload SHA256 differs: {scene_id}/{entry['frame_name']}/{modality}"
                )
    with Image.open(io.BytesIO(blobs["image"])) as image:
        if image.size != (entry["w"], entry["h"]):
            raise ValueError(
                f"MVS-Synth RGB dimensions differ: {scene_id}/{entry['frame_name']}"
            )
        rgb = np.array(image.convert("RGB"))
    depth = decode_depth(blobs["depth"], rgb.shape[:2])
    valid = np.isfinite(depth) & (depth > 0)
    return dict(
        rgb=rgb,
        depth=np.where(valid, depth, 0).astype(np.float32),
        valid=valid,
        intrinsics=k,
        camera_to_world=pose,
        bytes_read=sum(map(len, blobs.values())),
    )


def transform_frame(frame, resolution=(1088, 1920), content_resolution=(1080, 1920)):
    spec = data_transform_spec(resolution, content_resolution)
    h, w = content_resolution
    # The native centered case is exactly identity before padding: retain every
    # original RGB/depth sample. Off-center full-size source fails in resize_frame.
    k = frame["intrinsics"]
    if frame["depth"].shape == (h, w) and k[0, 2] == w / 2 and k[1, 2] == h / 2:
        resized = dict(frame, intrinsics=k.copy())
    else:
        resized = resize_frame(frame, content_resolution)
    top, bottom, left, right = spec["padding_tblr"]
    resized["intrinsics"][0, 2] += left
    resized["intrinsics"][1, 2] += top
    padding = ((top, bottom), (left, right))
    return dict(
        resized,
        rgb=np.pad(resized["rgb"], (*padding, (0, 0)), constant_values=0),
        depth=np.pad(resized["depth"], padding, constant_values=0),
        valid=np.pad(resized["valid"], padding, constant_values=False).astype(np.bool_),
    )


class MVSSynthOnline(SceneWindowDataset):
    """MVS-Synth format adapter sharing only deterministic scene/window sampling."""

    def __init__(
        self,
        manifest,
        split,
        views=2,
        resolution=(1088, 1920),
        content_resolution=(1080, 1920),
        **kwargs,
    ):
        self.data_transform = data_transform_spec(resolution, content_resolution)
        self.data_transform_fingerprint = data_transform_sha256(self.data_transform)
        self.content_resolution = tuple(content_resolution)
        super().__init__(manifest, split, views=views, resolution=resolution, **kwargs)

    def _validate_manifest(self):
        expected = {
            "schema": SCHEMA,
            "camera_model": "PINHOLE",
            "camera_convention": "opencv",
            "pose_type": "camera_to_world",
            "depth_type": "z",
            "scale_type": "metric",
        }
        if any(self.manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Unsupported MVS-Synth manifest or geometry convention")
        root = self.manifest.get("roots", {}).get("source_root")
        if not isinstance(root, str) or not root:
            raise ValueError("MVS-Synth manifest needs roots.source_root")
        identities = set()
        for scene in self.manifest["scenes"]:
            name = _identity(scene["id"], "scene ID")
            frames, entries = scene["frames"], scene["frame_entries"]
            if (
                name in identities
                or scene["split"] not in ("train", "val")
                or not frames
                or len(set(frames)) != len(frames)
                or set(frames) != set(entries)
                or not re.fullmatch(r"[0-9a-f]{64}", scene.get("metadata_sha256", ""))
            ):
                raise ValueError(f"Invalid MVS-Synth scene manifest: {name}")
            identities.add(name)
            if "payload_sha256" in scene:
                checksums = scene["payload_sha256"]
                if set(checksums) != set(frames) or any(
                    set(checksums[f]) != {"image", "depth"}
                    or any(
                        not re.fullmatch(r"[0-9a-f]{64}", value)
                        for value in checksums[f].values()
                    )
                    for f in frames
                ):
                    raise ValueError(f"Invalid MVS-Synth payload hashes: {name}")
            for frame_id in frames:
                validate_frame_entry(entries[frame_id], frame_id)

    def _validate_window_manifest(self, window_data):
        if (
            window_data.get("dataset") != "mvs_synth"
            or window_data.get("data_transform") != self.data_transform
            or window_data.get("data_transform_sha256")
            != self.data_transform_fingerprint
        ):
            raise ValueError("Evaluation windows differ from MVS-Synth data transform")

    def _load_frame(self, scene, frame):
        return transform_frame(
            load_frame(
                self.storage,
                self.roots,
                scene["id"],
                scene["frame_entries"][frame],
                scene.get("payload_sha256", {}).get(frame),
            ),
            self.resolution,
            self.content_resolution,
        )

    def _load_window(self, scene, ids, index):
        sample = super()._load_window(scene, ids, index)
        top, _, left, _ = self.data_transform["padding_tblr"]
        sample["content_rect"] = torch.tensor([top, left, *self.content_resolution])
        sample["supervision"] = SUPERVISION
        return sample


MVSOnline = MVSSynthOnline
