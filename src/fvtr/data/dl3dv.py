"""Online adapter for the audited, split-root CUT3R-style DL3DV export."""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from fvtr.io.storage import Storage, join
from .sampling import InsufficientGeometryError, geometry_sampling_policy
from .view_schedule import validate_view_counts, build_scene_pools


MODALITIES = {
    "rgb": ("rgb_cam_root", "rgb", ".png"),
    "camera": ("rgb_cam_root", "cam", ".npz"),
    "depth": ("depth_root", "depth", ".npy"),
    "sky": ("depth_root", "sky_mask", ".png"),
    "outlier": ("depth_root", "outlier_mask", ".png"),
}


def object_uri(roots, scene, frame, modality):
    root, folder, ext = MODALITIES[modality]
    return join(roots[root], scene, "dense", folder, frame + ext)


def clean_depth(depth, sky, outlier, quantile=0.98):
    """CUT3R mask semantics: >=127 marks invalid sky/outlier pixels."""
    if depth.ndim != 2 or sky.shape != depth.shape or outlier.shape != depth.shape:
        raise ValueError("Depth and masks must have exactly the same H,W")
    valid = np.isfinite(depth) & (depth > 0) & (sky < 127) & (outlier < 127)
    if valid.any():
        valid &= depth <= np.quantile(depth[valid], quantile)
    return np.where(valid, depth, 0).astype(np.float32), valid


def load_frame(storage, roots, scene, frame, quantile=0.98):
    blobs = {
        m: storage.read_bytes(object_uri(roots, scene, frame, m)) for m in MODALITIES
    }
    rgb = np.array(Image.open(io.BytesIO(blobs["rgb"])).convert("RGB"))
    depth = np.load(io.BytesIO(blobs["depth"]), allow_pickle=False)
    sky = np.array(Image.open(io.BytesIO(blobs["sky"])))
    outlier = np.array(Image.open(io.BytesIO(blobs["outlier"])))
    with np.load(io.BytesIO(blobs["camera"]), allow_pickle=False) as camera:
        k, c2w = camera["intrinsic"].copy(), camera["pose"].copy()
    if (
        k.shape != (3, 3)
        or c2w.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(c2w).all()
    ):
        raise ValueError(f"Invalid camera: {scene}/{frame}")
    if (
        not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(c2w[:3, :3]) < 0.99
    ):
        raise ValueError(f"Camera is not SE(3): {scene}/{frame}")
    if rgb.shape[:2] != depth.shape or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f"Image/depth/intrinsic mismatch: {scene}/{frame}")
    depth, valid = clean_depth(depth, sky, outlier, quantile)
    return dict(
        rgb=rgb,
        depth=depth,
        valid=valid,
        intrinsics=k.astype(np.float32),
        camera_to_world=c2w.astype(np.float32),
        bytes_read=sum(map(len, blobs.values())),
    )


def resize_frame(frame, resolution):
    """Center crop around the calibrated principal point, then resize consistently."""
    th, tw = resolution
    rgb, depth, valid = frame["rgb"], frame["depth"], frame["valid"]
    h, w = depth.shape
    k = frame["intrinsics"].copy()
    # Omega's camera encoding assumes the principal point is at the image center.
    # Choose a crop centered on that point; keep the crop inside the source image.
    cx, cy = map(float, (k[0, 2], k[1, 2]))
    cw, ch = 2 * min(cx, w - cx), 2 * min(cy, h - cy)
    if cw / ch > tw / th:
        cw = ch * tw / th
    else:
        ch = cw * th / tw
    if cw < tw or ch < th:
        raise ValueError("This baseline disallows upsampling low-resolution data")
    # PIL floating crop coordinates implement the same affine map used for K.
    box = (cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)
    rgb = np.array(
        Image.fromarray(rgb).resize((tw, th), Image.Resampling.BILINEAR, box=box)
    )
    depth = np.array(
        Image.fromarray(depth).resize((tw, th), Image.Resampling.NEAREST, box=box)
    )
    # PIL mode "1" exports True with byte value 255. Keep the resize in mode
    # "L" (0/1) and explicitly convert back to canonical bool bytes before
    # torch.from_numpy / worker collation / accelerator transfer.
    valid = np.array(
        Image.fromarray(valid.astype(np.uint8)).resize(
            (tw, th), Image.Resampling.NEAREST, box=box
        )
    ).astype(np.bool_)
    k[0] *= tw / cw
    k[1] *= th / ch
    k[0, 2] = tw / 2
    k[1, 2] = th / 2
    return dict(frame, rgb=rgb, depth=depth, valid=valid, intrinsics=k)


class SceneWindowDataset(Dataset):
    """Stateless sampling keyed by global sample index supports exact resume.

    Manifests contain only checked frame intersections. Read failures are fatal;
    samples are never silently replaced with unrelated scenes.
    """

    def __init__(
        self,
        manifest,
        split,
        views=2,
        resolution=(256, 448),
        seed=3407,
        max_stride=8,
        backend="auto",
        min_valid_fraction=0.01,
        window_manifest=None,
        invalid_geometry=None,
        view_counts=None,
        view_scene_policy="require_all",
        io_retries=3,
    ):
        if type(io_retries) is not int or not 1 <= io_retries <= 8:
            raise ValueError("io_retries must be an integer from 1 to 8")
        self.storage = Storage(backend, retries=io_retries)
        payload = self.storage.read_bytes(str(manifest), max_bytes=128 * 1024**2)
        self.fingerprint = hashlib.sha256(payload).hexdigest()
        self.manifest = json.loads(payload)
        self._validate_manifest()
        self.roots = self.manifest["roots"]
        self.scenes = [
            s
            for s in self.manifest["scenes"]
            if s["split"] == split and len(s["frames"]) >= views
        ]
        if not self.scenes:
            raise ValueError(f"No scenes for split={split}, views={views}")
        self.views, self.resolution, self.seed, self.max_stride = (
            views,
            tuple(resolution),
            seed,
            max_stride,
        )
        self.view_counts = validate_view_counts(view_counts)
        if view_scene_policy not in ("require_all", "eligible_by_views"):
            raise ValueError("Unknown view_scene_policy")
        if not self.view_counts and view_scene_policy != "require_all":
            raise ValueError("view_scene_policy requires mixed view_counts")
        self.scene_pools, self.view_sampling_report = {}, None
        if self.view_counts:
            if split != "train" or window_manifest:
                raise ValueError("Mixed view counts are training-only")
            if view_scene_policy == "eligible_by_views":
                if views != self.view_counts[0]:
                    raise ValueError(
                        "Base views must equal the minimum mixed view count"
                    )
                # Retain the full split, rejecting rather than dropping a scene
                # that cannot participate even at the minimum view count.
                self.scenes = [
                    s for s in self.manifest["scenes"] if s["split"] == split
                ]
            self.scene_pools, self.view_sampling_report = build_scene_pools(
                self.scenes, self.view_counts, view_scene_policy
            )
        self.min_valid_fraction = min_valid_fraction
        self.geometry_sampling = geometry_sampling_policy(invalid_geometry)
        # Validation always uses the original window and fails on invalid geometry.
        self.resample_geometry = (
            split == "train"
            and self.geometry_sampling["policy"] == "resample_same_scene"
        )
        self.windows = None
        self.window_fingerprint = None
        self.window_metadata = {}
        if window_manifest:
            if split != "val":
                raise ValueError("Fixed evaluation windows may only use the val split")
            raw = self.storage.read_bytes(str(window_manifest))
            self.window_fingerprint = hashlib.sha256(raw).hexdigest()
            window_data = json.loads(raw)
            self._validate_window_manifest(window_data)
            self.window_metadata = {
                key: window_data[key]
                for key in (
                    "paired_anchor_sha256",
                    "crop_policy",
                    "crop_aspect_ratio_hw",
                    "dataset",
                    "data_transform",
                    "data_transform_sha256",
                )
                if key in window_data
            }
            if (
                window_data.get("schema") != "fvtr-eval-windows-v1"
                or window_data.get("manifest_sha256") != self.fingerprint
            ):
                raise ValueError(
                    "Evaluation windows refer to a different data manifest"
                )
            if window_data.get("views") != views or window_data.get(
                "resolution"
            ) != list(resolution):
                raise ValueError(
                    "Evaluation views/resolution differ from pinned protocol"
                )
            self.windows = window_data["windows"]
            self.by_scene = {s["id"]: s for s in self.scenes}
            identities = set()
            for window in self.windows:
                scene = self.by_scene.get(window["scene_id"])
                chosen = window["frame_ids"]
                identity = (window["scene_id"], tuple(chosen))
                if (
                    scene is None
                    or len(chosen) != views
                    or len(set(chosen)) != views
                    or any(f not in scene["frames"] for f in chosen)
                    or identity in identities
                ):
                    raise ValueError(
                        f"Invalid or duplicate evaluation window: {window}"
                    )
                identities.add(identity)
            if not self.windows:
                raise ValueError("Empty evaluation window protocol")

    def _validate_manifest(self):
        raise NotImplementedError

    def _validate_window_manifest(self, window_data):
        pass

    def _load_frame(self, scene, frame):
        raise NotImplementedError

    def __len__(self):
        return len(self.windows) if self.windows is not None else 2**31 - 1

    def __getitem__(self, index):
        views = self.views
        if isinstance(index, tuple):
            if (
                len(index) != 2
                or not self.view_counts
                or index[1] not in self.view_counts
            ):
                raise ValueError("Invalid mixed-view sample key")
            index, views = index
        elif self.view_counts:
            raise ValueError("Mixed-view training requires (sample_index, views) keys")
        if self.windows is not None:
            window = self.windows[index]
            scene = self.by_scene[window["scene_id"]]
            ids = [scene["frames"].index(f) for f in window["frame_ids"]]
            return self._load_window(scene, ids, index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        pool = self.scene_pools[views] if self.view_counts else self.scenes
        scene = pool[int(rng.integers(len(pool)))]
        frames = scene["frames"]
        limit = max(1, min(self.max_stride, (len(frames) - 1) // max(1, views - 1)))
        rejected = []
        attempts = (
            self.geometry_sampling["max_attempts"] if self.resample_geometry else 1
        )
        for attempt in range(attempts):
            # Fixed-view first draws remain identical to v5. Retries use the index's
            # private RNG, so workers, prefetch and restart cannot change selection.
            stride = int(rng.integers(1, limit + 1))
            start = int(rng.integers(len(frames) - (views - 1) * stride))
            ids = [start + j * stride for j in range(views)]
            try:
                sample = self._load_window(scene, ids, index)
            except InsufficientGeometryError as exc:
                if not self.resample_geometry:
                    raise
                rejected.append(dict(attempt=attempt + 1, **exc.details))
                continue
            if self.resample_geometry:
                sample["geometry_sampling"] = (
                    json.dumps(
                        dict(
                            scene_id=scene["id"],
                            sample_index=int(index),
                            policy=self.geometry_sampling,
                            rejected=rejected,
                            selected_frame_ids=sample["frame_ids"],
                            selected_frame_indices=ids,
                            reference_index=0,
                        )
                    )
                    if rejected
                    else ""
                )
                sample["bytes_read"] += sum(row["bytes_read"] for row in rejected)
            return sample
        raise InsufficientGeometryError(
            "Geometry resampling exhausted: "
            + json.dumps(
                dict(
                    scene_id=scene["id"],
                    sample_index=int(index),
                    policy=self.geometry_sampling,
                    rejected=rejected,
                )
            )
        )

    def _load_window(self, scene, ids, index):
        frames = scene["frames"]
        chosen = [frames[i] for i in ids]
        loaded = [self._load_frame(scene, f) for f in chosen]
        if any(f["valid"].mean() < self.min_valid_fraction for f in loaded):
            valid_counts = [int(f["valid"].sum()) for f in loaded]
            raise InsufficientGeometryError(
                f"Insufficient valid geometry: scene={scene['id']}, "
                f"frames={chosen}, sample_index={index}, "
                f"valid_per_frame={valid_counts}, resolution={self.resolution}",
                details=dict(
                    frame_ids=chosen,
                    frame_indices=ids,
                    valid_per_frame=valid_counts,
                    resolution=list(self.resolution),
                    min_valid_fraction=self.min_valid_fraction,
                    bytes_read=sum(f["bytes_read"] for f in loaded),
                ),
            )
        return dict(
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
            frame_indices=torch.tensor(ids),
            reference_index=0,
            sample_index=int(index),
            bytes_read=sum(f["bytes_read"] for f in loaded),
        )


class DL3DVOnline(SceneWindowDataset):
    """Original CUT3R-style DL3DV reader with unchanged sampling and transforms."""

    def _validate_manifest(self):
        if self.manifest.get("schema") != "fvtr-dl3dv-v1":
            raise ValueError("Unsupported manifest")

    def _load_frame(self, scene, frame):
        return resize_frame(
            load_frame(
                self.storage,
                self.roots,
                scene["id"],
                frame,
                self.manifest["depth_filter_quantile"],
            ),
            self.resolution,
        )
