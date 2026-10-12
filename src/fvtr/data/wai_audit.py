"""Decode WAI labels for diagnostics; do not infer their spatial alignment."""

import hashlib
import io

import numpy as np
from PIL import Image

from fvtr.io.storage import join
from fvtr.io.wai_repair import REQUIRED, safe_relative

POLICY = {
    "version": "wai-content-v1",
    "min_positive_depth_pixels": 1,
    "rotation_atol": 0.01,
    "payload_max_bytes": 128 * 1024**2,
    "alignment": "unverified",
    "mask_semantics": "reference_nonzero_keep",
    "confidence_range": "statistics_only",
    "reference_confidence_threshold": 0.25,
    "reference_resize": "nearest_floor_same_full_fov_assumed",
    "suspicious_scene_median_ratio": [0.0001, 10000.0],
}


def decoder_versions():
    """Preflight once: missing EXR support is a job error, not rejected data."""
    import OpenEXR
    import PIL

    if not hasattr(OpenEXR, "File"):
        raise RuntimeError("WAI audit requires OpenEXR with the File API")
    return dict(
        numpy=np.__version__, pillow=PIL.__version__, openexr=OpenEXR.__version__
    )


def decode_exr(raw):
    import OpenEXR

    with OpenEXR.File(io.BytesIO(raw), separate_channels=True, num_threads=1) as exr:
        if len(exr.parts) != 1:
            raise ValueError("Expected a single-part EXR")
        channels = exr.channels()
        if len(channels) != 1:
            raise ValueError("Expected one EXR channel")
        name, channel = next(iter(channels.items()))
        array = np.asarray(channel.pixels, dtype=np.float32).copy()
    if array.ndim != 2 or not array.size:
        raise ValueError("Expected a nonempty two-dimensional EXR channel")
    return array, dict(channel=name, shape=list(array.shape), dtype=str(array.dtype))


def array_statistics(array):
    array = np.asarray(array)
    finite = np.isfinite(array)
    values = array[finite]
    positive = values[values > 0]
    return dict(
        pixels=int(array.size),
        finite=int(finite.sum()),
        finite_fraction=float(finite.mean()),
        nan=int(np.isnan(array).sum()),
        positive_infinity=int(np.isposinf(array).sum()),
        negative_infinity=int(np.isneginf(array).sum()),
        zero=int((finite & (array == 0)).sum()),
        negative_finite=int((finite & (array < 0)).sum()),
        positive_finite=int((finite & (array > 0)).sum()),
        minimum=float(values.min()) if values.size else None,
        maximum=float(values.max()) if values.size else None,
        mean=float(values.mean(dtype=np.float64)) if values.size else None,
        positive_quantiles=dict(
            zip(
                ("p01", "p50", "p99"), np.quantile(positive, [0.01, 0.5, 0.99]).tolist()
            )
        )
        if positive.size
        else None,
    )


def check_camera(meta, frame, policy):
    """Check inherited PINHOLE K and rigid pose, without assigning depth rays."""
    source = dict(meta, **frame)
    result, reasons = {}, []
    try:
        fx, fy, cx, cy, width, height = [
            float(source[key]) for key in ("fl_x", "fl_y", "cx", "cy", "w", "h")
        ]
        values = np.array([fx, fy, cx, cy, width, height])
        if (
            not np.isfinite(values).all()
            or min(fx, fy, width, height) <= 0
            or int(width) != width
            or int(height) != height
        ):
            raise ValueError("Nonfinite or invalid focal length/image dimensions")
        result.update(
            K=[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            declared_hw=[int(height), int(width)],
            principal_point_inside_image=bool(0 <= cx < width and 0 <= cy < height),
        )
    except (KeyError, TypeError, ValueError) as error:
        reasons.append(dict(category="invalid_camera", detail=str(error)))
    try:
        pose = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Pose must be a finite 4x4 matrix")
        rotation = pose[:3, :3]
        determinant = float(np.linalg.det(rotation))
        orthogonal_error = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
        result.update(rotation_determinant=determinant, rotation_error=orthogonal_error)
        tol = policy["rotation_atol"]
        if (
            abs(determinant - 1.0) > tol
            or orthogonal_error > tol
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        ):
            raise ValueError("Pose is not a proper rigid transform")
    except (KeyError, TypeError, ValueError) as error:
        reasons.append(dict(category="invalid_camera", detail=str(error)))
    result.update(
        convention=source.get("camera_convention"),
        model=source.get("camera_model"),
        scale_type=source.get("scale_type"),
    )
    if result["convention"] != "opencv" or result["model"] != "PINHOLE":
        reasons.append(
            dict(category="camera_schema", detail="Unverified camera convention/model")
        )
    return result, reasons


def nearest_mask(mask, shape):
    """Explicit diagnostic assumption matching INTER_NEAREST floor indices."""
    y = np.arange(shape[0], dtype=np.int64) * mask.shape[0] // shape[0]
    x = np.arange(shape[1], dtype=np.int64) * mask.shape[1] // shape[1]
    return mask[y[:, None], x[None, :]]


def audit_frame(
    storage, scene_root, scene_id, frame, frame_index, *, scene_meta=None, policy=None
):
    """Return terminal content diagnostics or retryable input I/O errors.

    A candidate means only that decoded labels pass this diagnostic policy.
    RGB/depth/K alignment is not established by this checker.
    """
    policy = dict(POLICY if policy is None else policy)
    row = dict(
        scene_id=scene_id,
        frame_name=frame.get("frame_name"),
        frame_index=frame_index,
        status="content_candidate",
        terminal=True,
        alignment_verified=False,
        training_ready=False,
        modalities={},
        reasons=[],
    )
    camera, reasons = check_camera(scene_meta or {}, frame, policy)
    row["camera"] = camera
    row["reasons"].extend(reasons)
    missing = [key for key in REQUIRED if not frame.get(key)]
    if missing:
        row["reasons"].append(dict(category="missing_labels", fields=missing))
        row["status"] = "rejected"
        return row
    arrays = {}
    for key in REQUIRED:
        try:
            relative = safe_relative(frame[key])
        except ValueError as error:
            row["reasons"].append(
                dict(category="invalid_schema", modality=key, detail=str(error))
            )
            continue
        try:
            raw = storage.read_bytes(
                join(scene_root, relative), policy["payload_max_bytes"]
            )
        except Exception as error:
            row["terminal"] = False
            row["reasons"].append(
                dict(category="io_error", modality=key, detail=str(error))
            )
            break
        item = dict(
            path=relative, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
        row["modalities"][key] = item
        try:
            if key in ("mvsanywhere_depth", "mvsanywhere_depth_confidence"):
                array, info = decode_exr(raw)
                item.update(info, statistics=array_statistics(array))
                arrays[key] = array
            else:
                with Image.open(io.BytesIO(raw)) as image:
                    image.load()
                    item.update(mode=image.mode, shape=[image.height, image.width])
                    if key == "image":
                        if image.mode not in ("RGB", "RGBA", "L"):
                            raise ValueError(
                                f"Unsupported RGB source mode: {image.mode}"
                            )
                        image.convert("RGB").load()
                    else:
                        array = np.asarray(image).copy()
                        if array.ndim != 2:
                            raise ValueError("Expected a one-channel mask")
                        arrays[key] = array
                        values, counts = np.unique(array, return_counts=True)
                        item.update(
                            values=values[:256].tolist(),
                            counts=counts[:256].tolist(),
                            unique_values=int(values.size),
                            zero=int((array == 0).sum()),
                            nonzero=int((array != 0).sum()),
                            polarity="reference_nonzero_keep",
                            conventional_binary_values=bool(
                                np.isin(values, [0, 1, 255]).all()
                            ),
                        )
                        if not item["conventional_binary_values"]:
                            row["reasons"].append(
                                dict(
                                    category="mask_schema",
                                    detail="Non-binary mask values",
                                )
                            )
        except ImportError:
            raise
        except Exception as error:
            row["reasons"].append(
                dict(category="decode_error", modality=key, detail=str(error))
            )
    depth = arrays.get("mvsanywhere_depth")
    confidence = arrays.get("mvsanywhere_depth_confidence")
    mask = arrays.get("moge2_mask")
    if depth is not None:
        positive = np.isfinite(depth) & (depth > 0)
        row["candidate_positive_depth_pixels"] = int(positive.sum())
        row["candidate_positive_depth_fraction"] = float(positive.mean())
        if positive.sum() < policy["min_positive_depth_pixels"]:
            row["reasons"].append(
                dict(
                    category="invalid_depth",
                    detail="No sufficient positive finite depth",
                )
            )
        if mask is not None and mask.shape == depth.shape:
            row["mask_hypotheses"] = dict(
                alignment_verified=False,
                positive_depth_and_mask_zero=int((positive & (mask == 0)).sum()),
                positive_depth_and_mask_nonzero=int((positive & (mask != 0)).sum()),
            )
    if confidence is not None:
        finite = np.isfinite(confidence)
        row["modalities"]["mvsanywhere_depth_confidence"].update(
            below_zero=int((finite & (confidence < 0)).sum()),
            above_one=int((finite & (confidence > 1)).sum()),
        )
        if not finite.any():
            row["reasons"].append(
                dict(category="invalid_confidence", detail="No finite confidence")
            )
    if depth is not None and confidence is not None and mask is not None:
        reference_conf = np.isfinite(confidence) & (
            confidence > policy["reference_confidence_threshold"]
        )
        candidate = (
            np.isfinite(depth)
            & (depth > 0)
            & nearest_mask(reference_conf, depth.shape)
            & nearest_mask(mask != 0, depth.shape)
        )
        row["reference_assumption"] = dict(
            valid_count=int(candidate.sum()),
            valid_fraction=float(candidate.mean()),
            same_full_fov_assumed=True,
            alignment_verified=False,
            confidence_threshold=policy["reference_confidence_threshold"],
            threshold_before_resize=True,
            resize="nearest_floor",
            mask_nonzero_keep=True,
        )
        if not candidate.any():
            row["reasons"].append(
                dict(
                    category="reference_no_usable_label",
                    detail="No labels under the explicit reference resize assumption",
                )
            )
    shapes = {key: item.get("shape") for key, item in row["modalities"].items()}
    row["shape_diagnostics"] = dict(
        shapes=shapes,
        all_shapes_equal=len(shapes) == len(REQUIRED)
        and len({tuple(s or []) for s in shapes.values()}) == 1,
        rgb_matches_declared_camera=shapes.get("image") == camera.get("declared_hw"),
        alignment="unverified_even_when_shapes_match",
    )
    if not row["terminal"]:
        row["status"] = "io_error"
    elif row["reasons"]:
        row["status"] = "rejected"
    return row
