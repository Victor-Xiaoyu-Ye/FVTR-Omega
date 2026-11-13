"""Matched-scale depth montage and sampled visible cloud previews (CPU)."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .metrics import _array, _poses, _sample_cloud


def _json_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _depth_rgb(depth, valid, limits):
    stops = np.array(
        [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]
    )
    x = np.clip((depth - limits[0]) / (limits[1] - limits[0]), 0, 1) * 4
    low = np.minimum(x.astype(np.int64), 3)
    fraction = x - low
    color = (
        stops[low] * (1 - fraction[..., None]) + stops[low + 1] * fraction[..., None]
    )
    color[~valid] = 0
    return color.astype(np.uint8)


def _write_ply(path, points, colors):
    records = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    for index, key in enumerate(("x", "y", "z")):
        records[key] = points[:, index]
    for index, key in enumerate(("red", "green", "blue")):
        records[key] = colors[:, index]
    with path.open("wb") as stream:
        stream.write(
            (
                "ply\nformat binary_little_endian 1.0\n"
                + f"element vertex {len(points)}\n"
                + "property float x\nproperty float y\nproperty float z\n"
                + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        stream.write(records.tobytes())


def write_preview(directory, prediction, target, metrics, *, max_points=50000):
    """Metrics must be evaluate_geometry's same-window output, not another fit."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    scale = metrics["prediction_to_metric_scale"]
    depth = _array(prediction["depth"])[0] * scale
    gt = _array(target["depth"])[0]
    valid = _array(target["valid"])[0].astype(bool)
    rgb = np.clip(
        _array(target["images"])[0].transpose(0, 2, 3, 1) * 255, 0, 255
    ).astype(np.uint8)
    limits = np.quantile(gt[valid], [0.02, 0.98]).tolist()
    if limits[1] <= limits[0]:
        limits[1] = limits[0] + 1e-6
    error = np.abs(depth[0] - gt[0]) / np.maximum(gt[0], 1e-8)
    error_color = np.zeros((*error.shape, 3), dtype=np.uint8)
    error_color[..., 0] = (np.clip(error / 0.5, 0, 1) * 255).astype(np.uint8)
    error_color[~valid[0]] = 0
    panels = [
        rgb[0],
        _depth_rgb(gt[0], valid[0], limits),
        # Never paint the GT validity silhouette onto the predicted depth.
        _depth_rgb(depth[0], np.ones_like(valid[0]), limits),
        error_color,
    ]
    titles = [
        "RGB: first reference frame",
        "Rendered GT: metres",
        "Prediction: shared window scale",
        "Absolute relative error: red=0.5+",
    ]
    h, w = gt.shape[-2:]
    montage = Image.new("RGB", (w * 4, h + 32), "white")
    draw = ImageDraw.Draw(montage)
    for i, (title, panel) in enumerate(zip(titles, panels)):
        draw.text((i * w + 6, 8), title, fill="black")
        montage.paste(Image.fromarray(panel), (i * w, 32))
    montage.thumbnail((2400, 900))
    montage.save(root / "depth_comparison.png")
    indices = np.flatnonzero(valid)
    indices = indices[
        np.linspace(0, len(indices) - 1, min(max_points, len(indices)), dtype=np.int64)
    ]
    pc = np.linalg.inv(_poses(_array(prediction["extrinsics"])[0]))
    gc = _poses(_array(target["camera_to_world"])[0])
    pc = np.linalg.inv(pc[:1]) @ pc
    gc = np.linalg.inv(gc[:1]) @ gc
    pc[:, :3, 3] *= scale
    colors = rgb.reshape(-1, 3)[indices]
    _write_ply(
        root / "prediction.ply",
        _sample_cloud(depth, _array(prediction["intrinsics"])[0], pc, indices),
        colors,
    )
    _write_ply(
        root / "reference.ply",
        _sample_cloud(gt, _array(target["intrinsics"])[0], gc, indices),
        colors,
    )
    metadata = {
        "scale": scale,
        "depth_color_range_m": limits,
        "reference_frame": 0,
        "points": len(indices),
        "metric_protocol": metrics["schema"],
        "cloud_reference": metrics["cloud_reference"],
        "montage": "depth_comparison.png",
        "prediction": "prediction.ply",
        "reference": "reference.ply",
        "prediction_depth_mask": "none; full predicted content",
        "reference_error_cloud_mask": "GT valid pixels only",
        **{
            key: _json_value(target[key])
            for key in ("scene_id", "frame_ids", "sample_index", "content_rect")
            if key in target
        },
    }
    (root / "preview.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
