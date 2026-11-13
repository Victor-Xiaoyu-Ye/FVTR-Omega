"""Explicit content resize and model padding for matched inference studies."""

import math

import torch
import torch.nn.functional as F


def prepare_batch(batch, content_hw, patch_multiple):
    """Transform a collated native ScanNet++ batch, without changing frame order.

    RGB uses antialiased bilinear/half-pixel sampling. Depth and validity use the
    same nearest-exact indices, so invalid values never bleed into valid depth.
    Returned network padding is explicit and removed before quality scoring.
    """
    images = batch["images"]
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError("Expected B,V,3,H,W images")
    if type(patch_multiple) is not int or patch_multiple < 1:
        raise ValueError("patch_multiple must be a positive integer")
    if len(content_hw) != 2 or any(type(x) is not int or x < 1 for x in content_hw):
        raise ValueError("content_hw must be positive integer H,W")
    b, v = images.shape[:2]
    rects = torch.as_tensor(batch["content_rect"]).reshape(-1, 4)
    if len(rects) != b or not bool((rects == rects[:1]).all()):
        raise ValueError("Batch must have identical recorded native content rectangles")
    top, left, source_h, source_w = map(int, rects[0])
    if (
        min(top, left) < 0
        or top + source_h > images.shape[-2]
        or left + source_w > images.shape[-1]
    ):
        raise ValueError("Native content rectangle is outside input")
    h, w = content_hw
    nh = math.ceil(h / patch_multiple) * patch_multiple
    nw = math.ceil(w / patch_multiple) * patch_multiple
    pt, pl = (nh - h) // 2, (nw - w) // 2
    pad = (pl, nw - w - pl, pt, nh - h - pt)
    result = dict(batch)
    crop = (..., slice(top, top + source_h), slice(left, left + source_w))
    rgb = images[crop].reshape(b * v, 3, source_h, source_w)
    if (h, w) != (source_h, source_w):
        rgb = F.interpolate(
            rgb, (h, w), mode="bilinear", align_corners=False, antialias=True
        )
    result["images"] = F.pad(rgb, pad).reshape(b, v, 3, nh, nw)
    for name in ("depth", "valid"):
        value = batch[name][crop].reshape(b * v, 1, source_h, source_w).float()
        if (h, w) != (source_h, source_w):
            value = F.interpolate(value, (h, w), mode="nearest-exact")
        value = F.pad(value, pad).reshape(b, v, nh, nw)
        result[name] = value.bool() if name == "valid" else value
    result["depth"] = result["depth"].masked_fill(~result["valid"], 0)
    k = batch["intrinsics"].clone().float()
    sx, sy = w / source_w, h / source_h
    k[..., 0, 0] *= sx
    k[..., 1, 1] *= sy
    k[..., 0, 2] = (k[..., 0, 2] - left + 0.5) * sx - 0.5 + pl
    k[..., 1, 2] = (k[..., 1, 2] - top + 0.5) * sy - 0.5 + pt
    result["intrinsics"] = k
    result["content_rect"] = torch.tensor([pt, pl, h, w]).expand(b, 4).clone()
    spec = {
        "schema": "fvtr-paper-content-transform-v1",
        "source_content_hw": [source_h, source_w],
        "content_hw": [h, w],
        "network_hw": [nh, nw],
        "padding_tblr": [pt, nh - h - pt, pl, nw - w - pl],
        "patch_multiple": patch_multiple,
        "rgb_resize": "antialiased_bilinear_align_corners_false",
        "geometry_resize": "nearest_exact",
        "intrinsics_resize": "half_pixel",
        "padding_rgb": 0,
        "padding_valid": False,
        "frame_order": "unchanged",
    }
    return result, spec


def crop_prediction(prediction, spec):
    """Remove only recorded padding. No prediction resize, scale or pose fitting."""
    top, _, left, _ = spec["padding_tblr"]
    h, w = spec["content_hw"]
    result = dict(prediction)
    for key in ("depth", "valid", "images", "confidence"):
        value = prediction.get(key)
        if not isinstance(value, torch.Tensor):
            continue
        if tuple(value.shape[-2:]) == tuple(spec["network_hw"]):
            result[key] = value[..., top : top + h, left : left + w]
        elif key in ("depth", "valid", "images"):
            raise ValueError(f"Unexpected padded {key} shape: {tuple(value.shape)}")
    if "intrinsics" in result:
        k = result["intrinsics"].clone()
        k[..., 0, 2] -= left
        k[..., 1, 2] -= top
        result["intrinsics"] = k
    if "content_rect" in result:
        rect = result["content_rect"].clone()
        rect[..., 0:2] = 0
        rect[..., 2] = h
        rect[..., 3] = w
        result["content_rect"] = rect
    return result


def content_target(network_batch, spec):
    return crop_prediction(network_batch, spec)
