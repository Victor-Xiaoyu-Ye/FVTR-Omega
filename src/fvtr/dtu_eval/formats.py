"""Strict decoders for the consumed DTU source assets (no Open3D)."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from fvtr.paper_eval.metrics import _poses


def camera(path, hw=None):
    lines = Path(path).read_text().splitlines()
    if (
        len(lines) < 10
        or lines[0].strip() != "extrinsic"
        or lines[6].strip() != "intrinsic"
    ):
        raise ValueError(f"Unknown DTU camera layout: {path}")
    ext = np.fromstring(" ".join(lines[1:5]), sep=" ").reshape(4, 4)
    k = np.fromstring(" ".join(lines[7:10]), sep=" ").reshape(3, 3)
    _poses(ext[None])
    if not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Invalid DTU intrinsic matrix")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose([k[0, 1], k[1, 0]], 0):
        raise ValueError("Unsupported/nonpositive DTU focal calibration")
    if hw and not (0 < k[0, 2] < hw[1] and 0 < k[1, 2] < hw[0]):
        raise ValueError("DTU principal point outside actual RGB; no guessed rescaling")
    return k, ext


def rgb(path):
    with Image.open(path) as image:
        image.load()
        if image.mode != "RGB":
            raise ValueError(f"Expected native RGB, got {image.mode}: {path}")
        return np.asarray(image).copy()


def foreground(path, hw=None):
    with Image.open(path) as image:
        image.load()
        values = np.asarray(image)
        if values.ndim != 2 or values.dtype != np.uint8:
            raise ValueError(f"Unknown depth_visual mask encoding: {path}")
        if hw and values.shape != tuple(hw):
            if values.shape[0] * hw[1] != values.shape[1] * hw[0]:
                raise ValueError(
                    "DTU foreground/RGB aspect ratio differs; no guessed crop or stretch"
                )
            values = np.asarray(image.resize((hw[1], hw[0]), Image.Resampling.NEAREST))
    mask = values > 10
    if not mask.any():
        raise ValueError(f"Empty foreground mask: {path}")
    return mask


def observation(path, plane_path):
    data, plane = loadmat(path), loadmat(plane_path)
    obs, bb, res = (np.asarray(data[key]) for key in ("ObsMask", "BB", "Res"))
    p = np.asarray(plane["P"]).reshape(-1)
    if obs.ndim != 3 or not obs.size or not np.isin(obs, [0, 1]).all() or not obs.any():
        raise ValueError("Invalid/empty DTU ObsMask")
    if bb.shape != (2, 3) or not np.isfinite(bb).all() or not (bb[1] > bb[0]).all():
        raise ValueError("Invalid DTU bounding box")
    if res.size not in (1, 3) or not np.isfinite(res).all() or not (res > 0).all():
        raise ValueError("Invalid DTU voxel resolution")
    if p.shape != (4,) or not np.isfinite(p).all() or np.linalg.norm(p[:3]) == 0:
        raise ValueError("Invalid DTU ground plane")
    return obs.astype(bool), bb.astype(np.float32), res.reshape(-1), p


_PLY_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "i2",
    "ushort": "u2",
    "int16": "i2",
    "uint16": "u2",
    "int": "i4",
    "uint": "u4",
    "int32": "i4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def ply_points(path):
    """Read first vertex element; reject unknown layouts rather than corrupt XYZ."""
    with Path(path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("Missing PLY magic")
        properties, count, encoding, element = [], None, None, None
        for _ in range(1024):
            parts = stream.readline().decode("ascii").strip().split()
            if not parts:
                raise ValueError("Truncated PLY header")
            if parts[0] == "end_header":
                break
            if parts[0] == "format":
                encoding = parts[1]
            elif parts[0] == "element":
                element = parts[1]
                if count is None:
                    if element != "vertex":
                        raise ValueError("Unsupported PLY element before vertices")
                    count = int(parts[2])
            elif parts[0] == "property" and element == "vertex":
                if len(parts) != 3 or parts[1] not in _PLY_TYPES:
                    raise ValueError("Unsupported PLY vertex property")
                properties.append((parts[2], _PLY_TYPES[parts[1]]))
        else:
            raise ValueError("Oversized PLY header")
        if count is None or not 0 < count <= 50_000_000:
            raise ValueError("Invalid PLY vertex count")
        names = [x[0] for x in properties]
        if not all(x in names for x in ("x", "y", "z")) or len(set(names)) != len(
            names
        ):
            raise ValueError("Missing/duplicated PLY coordinates")
        if encoding == "ascii":
            values = np.loadtxt(stream, max_rows=count, ndmin=2)
            if values.shape != (count, len(properties)):
                raise ValueError("Truncated PLY vertices")
            points = values[:, [names.index(x) for x in ("x", "y", "z")]]
        elif encoding in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if encoding == "binary_little_endian" else ">"
            dtype = np.dtype([(name, endian + kind) for name, kind in properties])
            values = np.fromfile(stream, dtype=dtype, count=count)
            if len(values) != count:
                raise ValueError("Truncated PLY vertices")
            points = np.column_stack([values[x] for x in ("x", "y", "z")])
        else:
            raise ValueError(f"Unsupported PLY encoding: {encoding}")
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite GT point cloud")
    return points
