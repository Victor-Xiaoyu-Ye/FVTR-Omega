"""Small auditable previews; GT PLY is never presented as dense depth ground truth."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fvtr.io.artifacts import atomic_json


def ply(path, points, limit=50_000):
    if len(points) > limit:
        points = points[
            np.random.default_rng(42).choice(len(points), limit, replace=False)
        ]
    points = np.asarray(points, dtype="<f4")
    header = (
        "ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    ).encode()
    Path(path).write_bytes(header + points.tobytes())


def reference_range(points, frame, hw):
    """One per-scan color range from positive, in-image GT STL camera Z."""
    k, ext = np.asarray(frame["intrinsics"]), np.asarray(frame["extrinsics"])
    camera = points @ ext[:3, :3].T + ext[:3, 3]
    camera = camera[camera[:, 2] > 0]
    projected = camera @ k.T
    xy = projected[:, :2] / projected[:, 2:3]
    valid = (xy[:, 0] >= 0) & (xy[:, 0] < hw[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < hw[0])
    if not valid.any():
        raise ValueError(
            "No GT STL point projects into reference RGB; inspect native camera/source correspondence"
        )
    low, high = np.quantile(camera[valid, 2], [0.02, 0.98])
    if high <= low:
        high = low + 1.0
    return [float(low), float(high)]


def write(
    directory,
    rgb_path,
    depth_mm,
    foreground,
    predicted,
    reference,
    alignment,
    color_range,
):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rgb_path, directory / "reference_rgb.png")
    low, high = color_range
    value = np.clip((depth_mm - low) / max(high - low, 1e-9), 0, 1)
    # A fixed blue -> cyan -> yellow map, shared across all models of this scan.
    anchors = np.array([[26, 49, 107], [26, 174, 186], [249, 224, 116]], float)
    color = np.stack(
        [np.interp(value, [0, 0.5, 1], anchors[:, i]) for i in range(3)], -1
    ).astype(np.uint8)
    color[~foreground] = 0
    Image.fromarray(color).save(directory / "predicted_depth_masked.png")
    Image.fromarray(foreground.astype(np.uint8) * 255).save(
        directory / "gt_foreground_mask.png"
    )
    panels = []
    for label, path in (
        ("RGB", "reference_rgb.png"),
        ("Predicted depth (mm; shared scan colors)", "predicted_depth_masked.png"),
        ("GT foreground mask (not GT depth)", "gt_foreground_mask.png"),
    ):
        im = Image.open(directory / path).convert("RGB")
        im.thumbnail((480, 360))
        panel = Image.new("RGB", (480, 390), "white")
        panel.paste(im, (0, 30))
        ImageDraw.Draw(panel).text((5, 5), label, fill="black")
        panels.append(panel)
    contact = Image.new("RGB", (1440, 390), "white")
    for i, panel in enumerate(panels):
        contact.paste(panel, (480 * i, 0))
    contact.save(directory / "preview.png")
    ply(directory / "prediction_mm.ply", predicted)
    ply(directory / "reference_mm.ply", reference)
    atomic_json(
        directory / "preview.json",
        {
            "schema": "fvtr-dtu-preview-v1",
            "units": "mm",
            "max_points_per_cloud": 50_000,
            "alignment": alignment,
            "depth_color_range_mm": [float(low), float(high)],
            "colors_comparable_across_models": True,
            "color_range_source": "GT STL positive Z inside reference RGB; percentiles 2/98",
            "dense_depth_GT_available": False,
            "GT_source": "DTU stl point cloud; scene-coordinate camera Sim3 only, no ICP",
            "depth_mask": "GT foreground; evaluation only",
            "sampling_seed": 42,
        },
    )
