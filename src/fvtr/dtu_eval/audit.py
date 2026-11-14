"""Audit only assets consumed by fixed windows; no full-corpus geometry search."""

import json
import time
from pathlib import Path

import numpy as np

from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.storage import join
from fvtr.paper_eval.study import digest

from . import formats
from .protocol import SCENES, protocol


class Assets:
    def __init__(self, storage, cache):
        self.storage, self.cache = storage, Path(cache)

    def fetch(self, uri, expected=None):
        key = digest(uri)
        path = self.cache / "assets" / key
        receipt = path.with_suffix(".json")
        old = json.loads(receipt.read_text()) if receipt.exists() else None
        if old and (
            old.get("uri") != uri or old.get("cache_relative") != f"assets/{key}"
        ):
            raise ValueError("DTU asset cache locator identity differs")
        if old and path.is_file() and sha256(path) == old["sha256"]:
            if expected and old["sha256"] != expected:
                raise ValueError(f"Pinned source asset changed: {uri}")
            return path, old
        stage_checked(self.storage, path, [uri], expected)
        value = {
            "uri": uri,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "cache_relative": f"assets/{key}",
        }
        atomic_json(receipt, value)
        return path, value

    def pinned(self, value):
        path, actual = self.fetch(value["uri"], value["sha256"])
        if actual["bytes"] != value["bytes"]:
            raise ValueError("Pinned DTU source size changed")
        return path


def _one_file(storage, candidates, label):
    for uri in candidates:
        size = storage.object_size(uri)
        if size is not None and size > 0:
            return uri
    raise FileNotFoundError(f"Unknown/missing DTU {label} layout; tried {candidates}")


def audit_scene(storage, cache, root, scene, mask_root=None, obs_root=None, views=16):
    if scene not in SCENES:
        raise ValueError("Unknown DTU evaluation scan")
    assets = Assets(storage, cache)
    spec = protocol(views)
    sid = int(scene[4:])
    record = {
        "scene": scene,
        "protocol_sha256": digest(spec),
        "audit_views": views,
        "source": root,
        "mask_root_override": mask_root,
        "obs_root_override": obs_root,
        "frames": [],
        "status": "failed",
    }
    rgb_folder = join(root, "dtu-test-1200/Rectified", scene)
    names = {
        x["uri"].rsplit("/", 1)[-1]: x["uri"]
        for x in storage.list(rgb_folder)
        if not x["directory"]
    }
    masks = (
        [mask_root]
        if mask_root
        else [join(root, "depth_raw/Depths"), join(root, "Depths")]
    )
    obs_dirs = (
        [obs_root]
        if obs_root
        else [
            join(root, "SampleSet/mvs_data/ObsMask"),
            join(root, "SampleSet/MVS Data/ObsMask"),
            join(root, "SampleSet/ObsMask"),
        ]
    )
    dimensions = None
    for index in spec["camera_indices"]:
        name = f"rect_{index + 1:03d}_3_r5000.png"
        if name not in names:
            raise FileNotFoundError(
                f"Missing fixed lighting-3 native RGB: {rgb_folder}/{name}"
            )
        image_path, image = assets.fetch(names[name])
        hw = formats.rgb(image_path).shape[:2]
        if dimensions is not None and tuple(dimensions) != hw:
            raise ValueError("Mixed native RGB dimensions within DTU scan")
        dimensions = list(hw)
        cam_uri = join(root, "dtu-test-1200/Cameras", f"{index:08d}_cam.txt")
        cam_path, cam = assets.fetch(cam_uri)
        k, ext = formats.camera(cam_path, hw)
        mask_uri = _one_file(
            storage,
            [join(r, scene, f"depth_visual_{index:04d}.png") for r in masks],
            "foreground mask",
        )
        mask_path, mask = assets.fetch(mask_uri)
        native_mask = formats.foreground(mask_path)
        valid = formats.foreground(mask_path, hw)
        record["frames"].append(
            {
                "camera_index": index,
                "rgb": image,
                "camera": cam,
                "mask": mask,
                "native_hw": list(hw),
                "mask_hw": list(native_mask.shape),
                "mask_fraction": float(valid.mean()),
                "intrinsics": k.tolist(),
                "extrinsics": ext.tolist(),
            }
        )
        print(
            f"DTU audit {scene}: {len(record['frames'])}/{views} fixed frames decoded",
            flush=True,
        )
    gt_path, gt = assets.fetch(join(root, "Points/stl", f"stl{sid:03d}_total.ply"))
    points = formats.ply_points(gt_path)
    obs_uri = _one_file(
        storage, [join(r, f"ObsMask{sid}_10.mat") for r in obs_dirs], "ObsMask"
    )
    plane_uri = join(obs_uri.rsplit("/", 1)[0], f"Plane{sid}.mat")
    obs_path, obs_asset = assets.fetch(obs_uri)
    plane_path, plane_asset = assets.fetch(plane_uri)
    obs, bb, res, plane = formats.observation(obs_path, plane_path)
    if not np.any(points @ plane[:3] + plane[3] > 0):
        raise ValueError("No GT points above supplied plane")
    from .previews import reference_range

    color_range = reference_range(points, record["frames"][0], dimensions)
    record.update(
        status="complete",
        native_hw=dimensions,
        gt=gt,
        observation=obs_asset,
        plane=plane_asset,
        gt_points=len(points),
        obs_shape=list(obs.shape),
        bounds_mm=bb.tolist(),
        voxel_mm=res.tolist(),
        preview_depth_range_mm=color_range,
        audit_scope="actual_decode_and_calibration_sanity_not_dense_correspondence_proof",
    )
    return record


def restore_record(storage, cache, record):
    """Reuse immutable source pins; every consumed local file is SHA verified."""
    if record.get("status") != "complete" or record.get("protocol_sha256") != digest(
        protocol(record.get("audit_views", 16))
    ):
        raise ValueError("Invalid DTU audit record")
    expected = protocol(record.get("audit_views", 16))["camera_indices"]
    if [frame.get("camera_index") for frame in record.get("frames", [])] != expected:
        raise ValueError("DTU audit fixed frame order/coverage differs")
    if record.get("scene") not in SCENES or len(record.get("native_hw", [])) != 2:
        raise ValueError("Invalid DTU audit scene/dimensions")
    assets = Assets(storage, cache)
    for frame in record["frames"]:
        for kind in ("rgb", "camera", "mask"):
            assets.pinned(frame[kind])
    for kind in ("gt", "observation", "plane"):
        assets.pinned(record[kind])
    return record


def shard(
    storage, cache, root, node, nodes, publish, mask_root=None, obs_root=None, views=16
):
    rows = []
    for scene in SCENES[node::nodes]:
        path = Path(cache) / f"audits_{views}v" / f"{scene}.json"
        started = time.monotonic()
        try:
            if path.exists():
                record = json.loads(path.read_text())
                if (
                    record.get("source") != root
                    or record.get("mask_root_override") != mask_root
                    or record.get("obs_root_override") != obs_root
                ):
                    raise ValueError("DTU cache source root/layout overrides differ")
                record = restore_record(storage, cache, record)
            else:
                record = audit_scene(
                    storage, cache, root, scene, mask_root, obs_root, views
                )
                atomic_json(path, record)
            rows.append(record)
        except Exception as exc:  # noqa: BLE001 -- preserve all per-scan audit failures.
            rows.append(
                {
                    "scene": scene,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        publish({"status": "running", "node": node, "nodes": nodes, "rows": rows})
        print(
            f"DTU audit node {node}: {len(rows)}/{len(SCENES[node::nodes])}; "
            f"{scene} {rows[-1]['status']} {time.monotonic() - started:.1f}s",
            flush=True,
        )
    report = {
        "status": "complete"
        if all(r["status"] == "complete" for r in rows)
        else "failed",
        "node": node,
        "nodes": nodes,
        "rows": rows,
    }
    publish(report)
    return report
