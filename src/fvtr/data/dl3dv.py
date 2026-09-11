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
    valid = np.array(
        Image.fromarray(valid).resize((tw, th), Image.Resampling.NEAREST, box=box)
    )
    k[0] *= tw / cw
    k[1] *= th / ch
    k[0, 2] = tw / 2
    k[1, 2] = th / 2
    return dict(frame, rgb=rgb, depth=depth, valid=valid, intrinsics=k)


class DL3DVOnline(Dataset):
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
    ):
        self.storage = Storage(backend)
        payload = self.storage.read_bytes(str(manifest), max_bytes=128 * 1024**2)
        self.fingerprint = hashlib.sha256(payload).hexdigest()
        self.manifest = json.loads(payload)
        if self.manifest.get("schema") != "fvtr-dl3dv-v1":
            raise ValueError("Unsupported manifest")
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
        self.min_valid_fraction = min_valid_fraction

    def __len__(self):
        return 2**31 - 1

    def __getitem__(self, index):
        return self.get_sample(index)

    def get_sample(self, index, sequence_indices=None):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(index)]))
        scene = self.scenes[int(rng.integers(len(self.scenes)))]
        frames = scene["frames"]
        limit = max(
            1, min(self.max_stride, (len(frames) - 1) // max(1, self.views - 1))
        )
        stride = int(rng.integers(1, limit + 1))
        start = int(rng.integers(len(frames) - (self.views - 1) * stride))
        ids = [start + j * stride for j in range(self.views)]
        if sequence_indices is not None:
            if not sequence_indices or len(set(sequence_indices)) != len(
                sequence_indices
            ):
                raise ValueError("Empty or duplicated dataset shard")
            if min(sequence_indices) < 0 or max(sequence_indices) >= self.views:
                raise ValueError("Shard index outside sampled scene")
            ids = [ids[i] for i in sequence_indices]
        chosen = [frames[i] for i in ids]
        loaded = [
            resize_frame(
                load_frame(
                    self.storage,
                    self.roots,
                    scene["id"],
                    f,
                    self.manifest["depth_filter_quantile"],
                ),
                self.resolution,
            )
            for f in chosen
        ]
        if any(f["valid"].mean() < self.min_valid_fraction for f in loaded):
            raise ValueError(f"Insufficient valid geometry: {scene['id']}, {chosen}")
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
