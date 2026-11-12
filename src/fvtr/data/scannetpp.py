"""Read-only ScanNet++ v2 WAI RGB/rendered GT adapter with audited pairs.

Native pixels and OpenCV camera-to-world poses are preserved. The source has
already applied its recorded OpenGL conversion; never apply it a second time.
Anonymization convention: official ScanNet++ documentation specifies 0 invalid,
255 valid (https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation). WAI stores
these binary masks as JPEG, so this version pins luminance >= 128 as valid.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image

from fvtr.io.storage import join

from .dl3dv import SceneWindowDataset
from .mvs_synth import (
    _identity,
    _shape,
    camera_from_entry,
    data_transform_sha256,
    decode_depth,
)
from .sampling import InsufficientGeometryError, geometry_sampling_policy
from .scannet_windows import POLICY_VIEWS
from .materialized_windows import validate_materialized_windows

SCHEMA = "fvtr-scannetpp-v1"
SUPERVISION = "ScanNet++ v2 rendered mesh GT z-depth; anonymous regions invalid; metric source; normalized scene evaluation"
MODALITIES = ("image", "anon_mask", "rendered_depth")
CAMERA_FIELDS = ("h", "w", "fl_x", "fl_y", "cx", "cy")


def data_transform_spec(resolution=(1216, 1792), content_resolution=(1168, 1752)):
    h, w = _shape(resolution, "resolution")
    ch, cw = _shape(content_resolution, "content_resolution")
    if h < ch or w < cw or (h - ch) % 2 or (w - cw) % 2:
        raise ValueError("Network resolution must allow symmetric integer padding")
    return dict(
        version=1,
        dataset="scannetpp",
        content_resolution=[ch, cw],
        resolution=[h, w],
        crop_policy="native_identity_no_crop_no_resize",
        rgb_resampling="none",
        depth_resampling="none",
        padding_tblr=[(h - ch) // 2, (h - ch) // 2, (w - cw) // 2, (w - cw) // 2],
        padding_rgb=0,
        padding_depth=0,
        padding_valid=False,
        anon_mask_policy="jpeg_luminance_ge_128_valid_0_invalid_255_valid",
        depth_validity="finite_positive_and_anon_valid_no_quantile_clip",
        min_native_valid_fraction=0.1,
        frame_policy="exclude_is_bad_or_is_interpolated_preserve_original_ordinals",
        pair_policy="original_ordinal_gap_1_to_8_bidirectional_diagonal_normalized_covisibility_ge_0.25",
        supervision_source="scannetpp_rendered_scan_gt",
        depth_type="z",
        scale_type="metric",
        camera_convention="opencv",
        pose_type="camera_to_world",
    )


def validate_frame_entry(entry, frame_id):
    _identity(frame_id, "frame ID")
    if entry.get("frame_name") != frame_id:
        raise ValueError("ScanNet++ frame_name differs from pinned frame ID")
    paths = dict(
        image=f"images/{frame_id}.jpg",
        anon_mask=f"anon_masks/{frame_id}.jpg",
        rendered_depth=f"rendered_depth/{frame_id}.exr",
    )
    if any(entry.get(key) != value for key, value in paths.items()):
        raise ValueError("ScanNet++ source paths differ from frame identity")
    if entry.get("file_path", entry["image"]) != entry["image"]:
        raise ValueError("ScanNet++ image/file_path disagree")
    if any(type(entry.get(key)) is not bool for key in ("is_bad", "_is_interpolated")):
        raise ValueError("ScanNet++ frame flags must be explicit booleans")
    if type(entry.get("source_index")) is not int or entry["source_index"] < 0:
        raise ValueError(
            "ScanNet++ source_index must be an original nonnegative ordinal"
        )
    return camera_from_entry(entry)


def validate_scene_metadata(meta, scene_id):
    """Expand shared intrinsics without changing source ordering or flags."""
    _identity(scene_id, "scene ID")
    expected = dict(
        dataset_name="scannetppv2",
        scene_name=scene_id,
        camera_model="PINHOLE",
        camera_convention="opencv",
        scale_type="metric",
        shared_intrinsics=True,
    )
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unsupported ScanNet++ scene metadata: {scene_id}")
    entries = {}
    for ordinal, source in enumerate(meta["frames"]):
        name = source["frame_name"]
        if name in entries:
            raise ValueError(f"Duplicate ScanNet++ frame ID: {scene_id}/{name}")
        if any(key in source and source[key] != meta[key] for key in CAMERA_FIELDS):
            raise ValueError("ScanNet++ shared/per-frame intrinsics disagree")
        entry = dict(source, **{key: meta[key] for key in CAMERA_FIELDS})
        entry["source_index"] = ordinal
        validate_frame_entry(entry, name)
        entries[name] = entry
    if not entries:
        raise ValueError(f"Empty ScanNet++ scene: {scene_id}")
    return entries


def _depth_statistics(depth):
    finite = np.isfinite(depth)
    valid = finite & (depth > 0)
    return dict(
        pixel_counts=dict(
            total=int(depth.size),
            valid=int(valid.sum()),
            nan=int(np.isnan(depth).sum()),
            positive_inf=int(np.isposinf(depth).sum()),
            negative_inf=int(np.isneginf(depth).sum()),
            finite_nonpositive=int((finite & (depth <= 0)).sum()),
        ),
        finite_fraction=float(finite.mean()),
        valid_fraction=float(valid.mean()),
        positive_depth_min=float(depth[valid].min()) if valid.any() else None,
        positive_depth_max=float(depth[valid].max()) if valid.any() else None,
    )


def load_frame(storage, roots, scene_id, entry, expected_sha256=None):
    """Read all three native payloads; corrupt/missing objects are never excluded."""
    return _load_frame(storage, roots, scene_id, entry, expected_sha256)


def load_geometry_frame(storage, roots, scene_id, entry, expected_sha256):
    """Reuse the sealed RGB/frame audit; SHA-check native depth/mask for new edges."""
    return _load_frame(
        storage, roots, scene_id, entry, expected_sha256, geometry_only=True
    )


def _load_frame(
    storage, roots, scene_id, entry, expected_sha256, *, geometry_only=False
):
    k, pose = validate_frame_entry(entry, entry["frame_name"])
    _identity(scene_id, "scene ID")
    identity = f"{scene_id}/{entry['frame_name']}"
    blobs = {
        key: storage.read_bytes(join(roots["source_root"], scene_id, entry[key]))
        for key in MODALITIES
        if not geometry_only or key != "image"
    }
    hashes = {key: hashlib.sha256(blob).hexdigest() for key, blob in blobs.items()}
    expected = (
        {key: expected_sha256[key] for key in blobs}
        if geometry_only and expected_sha256 is not None
        else expected_sha256
    )
    if expected is not None and hashes != expected:
        raise ValueError(f"ScanNet++ payload SHA256 differs: {identity}")
    arrays = {}
    for key, mode in (("image", "RGB"), ("anon_mask", "L")):
        if key not in blobs:
            continue
        try:
            with Image.open(io.BytesIO(blobs[key])) as image:
                if image.format != "JPEG" or image.size != (entry["w"], entry["h"]):
                    raise ValueError("native JPEG shape/format differs")
                arrays[key] = np.array(image.convert(mode))
        except Exception as exc:
            raise ValueError(
                f"ScanNet++ {key} decode failed: {identity}: {exc}"
            ) from exc
    try:
        depth = decode_depth(blobs["rendered_depth"], (entry["h"], entry["w"]))
    except Exception as exc:
        raise ValueError(
            f"ScanNet++ rendered_depth decode failed: {identity}: {exc}"
        ) from exc
    anon_valid = arrays["anon_mask"] >= 128
    valid = np.isfinite(depth) & (depth > 0) & anon_valid
    return dict(
        **({"rgb": arrays["image"]} if not geometry_only else {}),
        depth=np.where(valid, depth, 0).astype(np.float32),
        valid=valid.astype(np.bool_),
        intrinsics=k,
        camera_to_world=pose,
        bytes_read=sum(map(len, blobs.values())),
        payload_sha256=hashes,
        raw_depth_statistics=_depth_statistics(depth),
        anon_valid_fraction=float(anon_valid.mean()),
        native_valid_fraction=float(valid.mean()),
    )


def transform_frame(frame, resolution=(1216, 1792), content_resolution=(1168, 1752)):
    """Keep every source pixel, adding only invalid symmetric padding."""
    spec = data_transform_spec(resolution, content_resolution)
    shape = tuple(content_resolution)
    if any(frame[key].shape[:2] != shape for key in ("rgb", "depth", "valid")):
        raise ValueError(
            "ScanNet++ native content shape differs; crop/resize is forbidden"
        )
    top, bottom, left, right = spec["padding_tblr"]
    k = frame["intrinsics"].copy()
    k[0, 2] += left
    k[1, 2] += top
    padding = ((top, bottom), (left, right))
    return dict(
        frame,
        intrinsics=k,
        rgb=np.pad(frame["rgb"], (*padding, (0, 0)), constant_values=0),
        depth=np.pad(frame["depth"], padding, constant_values=0),
        valid=np.pad(frame["valid"], padding, constant_values=False).astype(np.bool_),
    )


def _checksum(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


class ScanNetPPOnline(SceneWindowDataset):
    """Index-deterministic original-ID pairs or explicitly opted-in four-view cliques."""

    def __init__(
        self,
        manifest,
        split,
        views=2,
        resolution=(1216, 1792),
        content_resolution=(1168, 1752),
        min_valid_fraction=0.1,
        window_policy=None,
        **kwargs,
    ):
        if window_policy is not None and window_policy not in POLICY_VIEWS:
            raise ValueError("Unsupported ScanNet++ window policy")
        self.window_policy = window_policy
        self.frame_partition = None
        train_views = POLICY_VIEWS.get(window_policy, 2)
        allowed = tuple(v for v in (1, 2, 4, 8, 16) if v <= train_views)
        if (
            split not in ("train", "val")
            or views not in allowed
            or (split == "train" and views != train_views)
        ):
            raise ValueError(
                "ScanNet++ requires two-view training (four-view with covisible4_v1) and supported evaluation views"
            )
        if min_valid_fraction != 0.1:
            raise ValueError(
                "ScanNet++ requires the pinned 10% native coverage threshold"
            )
        if kwargs.get("view_counts") or kwargs.get("max_stride", 8) != 8:
            raise ValueError(
                "ScanNet++ uses audited two-view pairs with original stride <= 8"
            )
        if (
            geometry_sampling_policy(kwargs.get("invalid_geometry"))["policy"]
            != "error"
        ):
            raise ValueError(
                "ScanNet++ forbids geometry resampling or sample replacement"
            )
        self.data_transform = data_transform_spec(resolution, content_resolution)
        self.data_transform_fingerprint = data_transform_sha256(self.data_transform)
        self.content_resolution = tuple(content_resolution)
        normalized_path = str(manifest).replace("\\", "/")
        self.manifest_root = (
            normalized_path.rsplit("/", 1)[0] if "/" in normalized_path else "."
        )
        self._records = OrderedDict()
        super().__init__(
            manifest,
            split,
            views=views,
            resolution=resolution,
            min_valid_fraction=min_valid_fraction,
            **kwargs,
        )

    def _validate_manifest(self):
        expected = dict(
            schema=SCHEMA,
            camera_model="PINHOLE",
            camera_convention="opencv",
            pose_type="camera_to_world",
            depth_type="z",
            scale_type="metric",
        )
        if any(self.manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("Unsupported ScanNet++ manifest or geometry convention")
        if self.manifest.get("window_policy") != self.window_policy:
            raise ValueError("ScanNet++ manifest window policy differs")
        if (
            self.manifest.get("data_transform") != self.data_transform
            or self.manifest.get("data_transform_sha256")
            != self.data_transform_fingerprint
        ):
            raise ValueError("ScanNet++ manifest data transform differs")
        root = self.manifest.get("roots", {}).get("source_root")
        if not isinstance(root, str) or not root:
            raise ValueError("ScanNet++ manifest needs roots.source_root")
        identities = set()
        for scene in self.manifest["scenes"]:
            name = _identity(scene["id"], "scene ID")
            frames, indices = scene["frames"], scene["source_indices"]
            if (
                name in identities
                or scene["split"] not in ("train", "val")
                or len(frames) < 2
                or len(set(frames)) != len(frames)
                or set(indices) != set(frames)
                or not _checksum(scene.get("metadata_sha256"))
            ):
                raise ValueError(f"Invalid ScanNet++ scene manifest: {name}")
            identities.add(name)
            previous = -1
            for frame_id in frames:
                _identity(frame_id, "frame ID")
                if type(indices[frame_id]) is not int or indices[frame_id] <= previous:
                    raise ValueError(
                        f"ScanNet++ original ordinal invalid: {name}/{frame_id}"
                    )
                previous = indices[frame_id]
            if "record_path" in scene:
                if (
                    scene["record_path"] != f"records/{name}.json"
                    or not _checksum(scene.get("record_sha256"))
                    or type(scene.get("record_bytes")) is not int
                    or not 0 < scene["record_bytes"] <= 8 * 1024**2
                    or type(scene.get("pair_count")) is not int
                    or scene["pair_count"] < 1
                ):
                    raise ValueError(f"Invalid ScanNet++ record descriptor: {name}")
            else:
                self._validate_record(scene)

    def _validate_record(self, scene):
        name = scene["id"]
        frames, entries = scene["frames"], scene["frame_entries"]
        indices, checksums = scene["source_indices"], scene["payload_sha256"]
        if any(set(mapping) != set(frames) for mapping in (entries, checksums)):
            raise ValueError(f"ScanNet++ record frame identities differ: {name}")
        for frame_id in frames:
            entry = entries[frame_id]
            validate_frame_entry(entry, frame_id)
            if (
                entry["is_bad"]
                or entry["_is_interpolated"]
                or indices[frame_id] != entry["source_index"]
                or (entry["h"], entry["w"]) != self.content_resolution
            ):
                raise ValueError(
                    f"ScanNet++ retained frame/ordinal invalid: {name}/{frame_id}"
                )
            if set(checksums[frame_id]) != set(MODALITIES) or not all(
                _checksum(value) for value in checksums[frame_id].values()
            ):
                raise ValueError(f"Invalid ScanNet++ payload hashes: {name}/{frame_id}")
        seen = set()
        for pair in scene["training_pairs"]:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(f not in entries for f in pair)
                or tuple(pair) in seen
                or not 1 <= indices[pair[1]] - indices[pair[0]] <= 8
            ):
                raise ValueError(
                    f"Invalid ScanNet++ original-ordinal training pair: {name}"
                )
            seen.add(tuple(pair))
        if not seen or scene.get("pair_count", len(seen)) != len(seen):
            raise ValueError(f"Invalid ScanNet++ audited training pair count: {name}")
        if self.window_policy:
            # The immutable manifest pins this exact record (and ordered window
            # list). Canonical search belongs to input preparation, not every
            # rank/worker/record-cache miss during training and evaluation.
            windows = validate_materialized_windows(scene, self.window_policy)
            if not windows:
                raise ValueError(f"Invalid ScanNet++ four-view cliques: {name}")

    def _scene_record(self, scene):
        if "record_path" not in scene:
            return scene
        name = scene["id"]
        if name in self._records:
            self._records.move_to_end(name)
            return self._records[name]
        raw = self.storage.read_bytes(
            join(self.manifest_root, scene["record_path"]), max_bytes=8 * 1024**2
        )
        if (
            len(raw) != scene["record_bytes"]
            or hashlib.sha256(raw).hexdigest() != scene["record_sha256"]
        ):
            raise ValueError(f"ScanNet++ scene record SHA256/size differs: {name}")
        record = json.loads(raw)
        for key in (
            "id",
            "split",
            "frames",
            "source_indices",
            "metadata_sha256",
            "pair_count",
        ):
            if record.get(key) != scene[key]:
                raise ValueError(
                    f"ScanNet++ scene record descriptor differs: {name}/{key}"
                )
        self._validate_record(record)
        self._records[name] = record
        while len(self._records) > 2:
            self._records.popitem(last=False)
        return record

    def _validate_window_manifest(self, window_data):
        if (
            window_data.get("dataset") != "scannetpp"
            or window_data.get("window_policy") != self.window_policy
            or window_data.get("data_transform") != self.data_transform
            or window_data.get("data_transform_sha256")
            != self.data_transform_fingerprint
        ):
            raise ValueError("Evaluation windows differ from ScanNet++ data transform")

    def __getitem__(self, index):
        if isinstance(index, tuple):
            raise ValueError("ScanNet++ does not support mixed-view sample keys")
        if self.windows is not None:
            return super().__getitem__(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        scene = self._scene_record(self.scenes[int(rng.integers(len(self.scenes)))])
        candidates = scene[
            "training_windows" if self.window_policy else "training_pairs"
        ]
        pair = candidates[int(rng.integers(len(candidates)))]
        return self._load_window(
            scene, [scene["frames"].index(f) for f in pair[: self.views]], index
        )

    def _load_frame(self, scene, frame):
        return load_frame(
            self.storage,
            self.roots,
            scene["id"],
            scene["frame_entries"][frame],
            scene["payload_sha256"][frame],
        )

    def _load_window(self, scene, ids, index):
        scene = self._scene_record(scene)
        chosen = [scene["frames"][i] for i in ids]
        if self.window_policy and chosen not in [
            window[: len(chosen)] for window in scene["training_windows"]
        ]:
            raise ValueError(
                "ScanNet++ window is not a nested audited four-view clique"
            )
        if len(chosen) == 2 and chosen not in scene["training_pairs"]:
            raise ValueError("ScanNet++ evaluation pair was not audited")
        global_chosen = chosen
        partition = self.frame_partition
        if partition is not None:
            rank, size = partition
            if len(chosen) % size or not 0 <= rank < size:
                raise ValueError("Invalid reader frame partition")
            count = len(chosen) // size
            chosen = chosen[rank * count : (rank + 1) * count]
        loaded = [self._load_frame(scene, frame) for frame in chosen]
        source_indices = [scene["source_indices"][frame] for frame in chosen]
        if any(frame["valid"].mean() < self.min_valid_fraction for frame in loaded):
            raise InsufficientGeometryError(
                f"Insufficient native ScanNet++ geometry: {scene['id']}/{chosen}",
                details=dict(
                    frame_ids=chosen,
                    frame_indices=source_indices,
                    valid_per_frame=[int(f["valid"].sum()) for f in loaded],
                    resolution=list(self.content_resolution),
                    min_valid_fraction=self.min_valid_fraction,
                    bytes_read=sum(f["bytes_read"] for f in loaded),
                ),
            )
        loaded = [
            transform_frame(f, self.resolution, self.content_resolution) for f in loaded
        ]
        top, _, left, _ = self.data_transform["padding_tblr"]
        result = dict(
            images=torch.from_numpy(np.stack([f["rgb"] for f in loaded]))
            .permute(0, 3, 1, 2)
            .float()
            / 255,
            depth=torch.from_numpy(np.stack([f["depth"] for f in loaded])),
            valid=torch.from_numpy(np.stack([f["valid"] for f in loaded])),
            intrinsics=torch.from_numpy(np.stack([f["intrinsics"] for f in loaded])),
            camera_to_world=torch.from_numpy(
                np.stack([f["camera_to_world"] for f in loaded])
            ),
            scene_id=scene["id"],
            frame_ids=chosen,
            frame_indices=torch.tensor(source_indices),
            reference_index=0,
            sample_index=int(index),
            bytes_read=sum(f["bytes_read"] for f in loaded),
            content_rect=torch.tensor([top, left, *self.content_resolution]),
            supervision=SUPERVISION,
        )
        if partition is not None:
            result.update(
                global_frame_ids=global_chosen,
                global_frame_indices=torch.tensor(
                    [scene["source_indices"][f] for f in global_chosen]
                ),
                reader_frame_partition=torch.tensor(partition),
            )
        return result
