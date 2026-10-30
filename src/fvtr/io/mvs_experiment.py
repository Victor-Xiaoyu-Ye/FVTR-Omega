"""Exhaustive, resumable native MVS-Synth input preparation (no model weights).

Run cluster preparation inside run_cpu_job.sh on every node/card. Source RGB and
EXR are read in bounded per-frame memory; only checksummed receipts are retained.
The scene split is an internal experiment split, never an official benchmark.
"""

import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies, read_bundle, verify_local
from .experiment import fingerprint, read_optional_json, resolve_ready, validate_ready
from .storage import Storage, join
from .wai_repair import DataOnlyUnpickler

SOURCE_ROOT = (
    "obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/"
    "dataset/wai_dataset/mvs_synth"
)
SCENE_IDS = tuple(f"{i:04d}" for i in range(120))
INDEX_SHA256 = "abfa1565aaf4dc2b38caf482b134493ed1ea429acfaba8cf1eddde5beeee2379"
CONTENT_RESOLUTION = (1080, 1920)
RESOLUTION = (1088, 1920)
FILES = (
    "manifests/mvs_synth.json",
    "manifests/mvs_eval_2v.json",
    "manifests/mvs_eval_1v.json",
    "audit/mvs_audit.json",
    "source/sequence_list.json",
    "source/split.json",
    "source/recipe.json",
)


def make_recipe(source_root=SOURCE_ROOT):
    """The canonical 120-scene index was verified against the saved source audit."""
    return dict(
        schema="fvtr-mvs-input-recipe-v1",
        builder_version=2,
        source_root=str(source_root).rstrip("/"),
        scene_ids=list(SCENE_IDS),
        source_index_sha256=INDEX_SHA256,
        frames_per_scene=100,
        content_resolution=list(CONTENT_RESOLUTION),
        resolution=list(RESOLUTION),
        validation_scenes=12,
        windows_per_scene=4,
        max_stride=8,
        seed=20261029,
        min_valid_fraction=0.1,
        depth_validity="finite_and_positive_no_quantile_clip",
        split_policy="sha256_mvs_synth_1080p_v1_first12_validation",
        frame_audit="every_rgb_full_decode_exr_full_decode_camera_and_payload_sha256",
        source_policy="pinned_metadata_and_per_frame_payload_sha256",
        pair_geometry=dict(
            sample_stride=16, min_overlap_fraction=0.05, max_median_relative_z_error=0.1
        ),
        camera_convention="opencv",
        camera_model="PINHOLE",
        pose_type="camera_to_world",
        depth_type="z",
        scale_type="metric",
    )


def fixed_split(recipe):
    ordered = sorted(
        recipe["scene_ids"],
        key=lambda name: hashlib.sha256(
            ("mvs_synth_1080p_v1/" + name).encode()
        ).hexdigest(),
    )
    validation = set(ordered[: recipe["validation_scenes"]])
    return {
        name: "val" if name in validation else "train" for name in recipe["scene_ids"]
    }


def read_source_index(storage, recipe):
    # No executable pickle globals or external references can be loaded.
    raw = storage.read_control(
        join(recipe["source_root"], "sequence_list.pkl"), 4 * 1024**2
    )
    names = DataOnlyUnpickler(io.BytesIO(raw)).load()
    if (
        names != recipe["scene_ids"]
        or fingerprint(names) != recipe["source_index_sha256"]
    ):
        raise ValueError(
            "MVS-Synth source sequence index differs from the pinned 120-scene catalog"
        )
    return dict(
        scenes=names,
        canonical_sha256=fingerprint(names),
        source_pickle_sha256=hashlib.sha256(raw).hexdigest(),
        source=join(recipe["source_root"], "sequence_list.pkl"),
    )


def _seal(row):
    value = {key: item for key, item in row.items() if key != "content_sha256"}
    return dict(value, content_sha256=fingerprint(value))


def _checked(row, identity):
    if row.get("identity") != identity or row != _seal(row):
        raise ValueError("MVS preparation receipt identity/checksum differs")
    return row


def _write_dual(storage, roots, local, relative, row):
    """Attempt both destinations even after the first fails; verify fresh reads."""
    local = Path(local)
    atomic_json(local, row)
    errors = []
    for root in roots:
        uri = join(root, relative)
        try:
            storage.copy(str(local), uri)
            if json.loads(storage.read_control(uri)) != row:
                raise ValueError("Published preparation receipt readback differs")
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    if errors:
        raise IOError(f"MVS preparation dual publication failed: {errors}")


def _read_mirrors(
    storage, roots, relative, identity, local=None, repair=False, require_dual=False
):
    found, errors, remote_found = [], [], 0
    if local is not None and Path(local).exists():
        try:
            found.append(
                _checked(json.loads(Path(local).read_text(encoding="utf-8")), identity)
            )
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    for root in roots:
        folder, name = relative.rsplit("/", 1)
        try:
            row = read_optional_json(storage, join(root, folder), name)
            if row is not None:
                found.append(_checked(row, identity))
                remote_found += 1
        except Exception as exc:
            errors.append(str(exc))
    if found:
        if any(row != found[0] for row in found[1:]):
            raise ValueError("Valid MVS preparation mirrors disagree")
        if repair:
            _write_dual(storage, roots, local, relative, found[0])
        if require_dual and remote_found != len(roots):
            if errors:
                raise IOError(f"MVS exchange mirror is invalid: {errors}")
            return None
        return found[0]
    if errors:
        raise IOError(f"No intact MVS preparation receipt: {errors}")
    return None


def paired_anchors(entries, recipe):
    """Same four distinct reference anchors for 1v and 2v; reject identical poses."""
    from fvtr.data.mvs_synth import camera_from_entry

    names = list(entries)
    count = recipe["windows_per_scene"]
    if len(names) < count + 1:
        raise ValueError("Scene lacks enough distinct evaluation anchors")
    chosen, rejected = [], []
    for window in range(count):
        stride = min(2**window, recipe["max_stride"], len(names) - 1)
        starts = len(names) - stride
        start = window * starts // count
        for candidate in list(range(start, starts)) + list(range(start)):
            pair = [names[candidate], names[candidate + stride]]
            if pair[0] in [row[0] for row in chosen]:
                continue
            _, a = camera_from_entry(entries[pair[0]])
            _, b = camera_from_entry(entries[pair[1]])
            if np.allclose(a, b, rtol=0, atol=1e-5):
                rejected.append(dict(frame_ids=pair, reason="identical_camera_pair"))
                continue
            chosen.append(pair)
            break
        else:
            raise ValueError(
                "No distinct-camera fixed evaluation pair; scene cannot be omitted"
            )
    return chosen, rejected


def _verify_pair_geometry(first, second, protocol):
    """Sparse cross-view diagnostic, using metric OpenCV c2w and z depth."""
    depth, valid = first["depth"], first["valid"]
    k1, k2 = first["intrinsics"], second["intrinsics"]
    stride = protocol["sample_stride"]
    ys, xs = np.meshgrid(
        np.arange(0, depth.shape[0], stride),
        np.arange(0, depth.shape[1], stride),
        indexing="ij",
    )
    ys, xs = ys.ravel(), xs.ravel()
    keep = valid[ys, xs]
    ys, xs = ys[keep], xs[keep]
    z = depth[ys, xs]
    points = np.stack(
        ((xs - k1[0, 2]) * z / k1[0, 0], (ys - k1[1, 2]) * z / k1[1, 1], z)
    )
    relative = (
        np.linalg.inv(second["camera_to_world"].astype(np.float64))
        @ first["camera_to_world"]
    )
    points = relative[:3, :3] @ points + relative[:3, 3:4]
    positive = points[2] > 0
    px = np.rint(k2[0, 0] * points[0] / np.maximum(points[2], 1e-8) + k2[0, 2]).astype(
        np.int64
    )
    py = np.rint(k2[1, 1] * points[1] / np.maximum(points[2], 1e-8) + k2[1, 2]).astype(
        np.int64
    )
    h, w = second["depth"].shape
    inside = positive & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px, py, projected = px[inside], py[inside], points[2, inside]
    use = second["valid"][py, px]
    target = second["depth"][py[use], px[use]]
    errors = np.abs(projected[use] - target) / np.maximum(target, 1e-8)
    result = dict(
        sampled_source_points=int(len(z)),
        overlapping_valid_points=int(len(errors)),
        median_relative_z_error=float(np.median(errors)) if len(errors) else None,
        fraction_below_5_percent=float(np.mean(errors < 0.05)) if len(errors) else None,
        overlap_fraction=float(len(errors) / max(1, len(z))),
    )
    if (
        not len(errors)
        or result["overlap_fraction"] < protocol["min_overlap_fraction"]
        or result["median_relative_z_error"] > protocol["max_median_relative_z_error"]
    ):
        raise ValueError(
            f"Fixed-window RGB/depth/camera correspondence failed: {result}"
        )
    return result


class DepthAuditError(ValueError):
    """Retain every insufficient-depth frame while keeping stderr bounded."""

    def __init__(self, scene_id, failures):
        self.failures = failures
        preview = [
            {key: frame[key] for key in ("frame_id", "valid_fraction", "pixel_counts")}
            for frame in failures[:8]
        ]
        super().__init__(
            f"Insufficient native depth geometry: scene={scene_id}, "
            f"failed_frames={len(failures)}, "
            f"min_valid_fraction={failures[0]['min_valid_fraction']}, "
            f"first_failures={json.dumps(preview, allow_nan=False)}"
        )


def depth_statistics(depth):
    """Classify source pixels using exactly the online reader's validity rule."""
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


def _validate_depth_statistics(frame, recipe):
    counts = frame["pixel_counts"]
    names = {
        "total",
        "valid",
        "nan",
        "positive_inf",
        "negative_inf",
        "finite_nonpositive",
    }
    total = int(np.prod(recipe["content_resolution"]))
    if (
        set(counts) != names
        or any(type(value) is not int or value < 0 for value in counts.values())
        or counts["total"] != total
        or sum(counts[key] for key in names - {"total"}) != total
        or frame["valid_fraction"] != counts["valid"] / total
        or frame["finite_fraction"]
        != (counts["valid"] + counts["finite_nonpositive"]) / total
        or not recipe["min_valid_fraction"] <= frame["valid_fraction"] <= 1
        or not np.isfinite(
            [frame["positive_depth_min"], frame["positive_depth_max"]]
        ).all()
        or not 0 < frame["positive_depth_min"] <= frame["positive_depth_max"]
    ):
        raise ValueError("MVS depth pixel statistics are inconsistent or insufficient")


def _migrate_finite_v1(cached, recipe, identity):
    """Reuse only successful, strictly stronger legacy audits, with provenance."""
    scene = cached["scene"]
    frames = cached["frame_audit"]
    if (
        cached.get("status") != "verified"
        or scene["metadata_sha256"] != identity["metadata_sha256"]
        or scene["id"] != identity["scene_id"]
        or scene["split"] != fixed_split(recipe)[scene["id"]]
        or len(frames) != recipe["frames_per_scene"]
        or [frame["frame_id"] for frame in frames] != scene["frames"]
        or list(scene["frame_entries"]) != scene["frames"]
    ):
        raise ValueError("Legacy MVS cache is not a complete verified scene")
    migrated = []
    total = int(np.prod(recipe["content_resolution"]))
    for frame in frames:
        valid = round(frame["valid_fraction"] * total)
        if (
            frame["finite_fraction"] != 1
            or frame["rgb_hw"] != recipe["content_resolution"]
            or frame["depth_hw"] != recipe["content_resolution"]
            or not np.isclose(
                valid / total, frame["valid_fraction"], rtol=0, atol=1e-15
            )
            or frame["payload_sha256"] != scene["payload_sha256"][frame["frame_id"]]
            or frame["camera_sha256"]
            != fingerprint(scene["frame_entries"][frame["frame_id"]])
        ):
            raise ValueError(
                "Legacy MVS cache lacks fully finite native-depth evidence"
            )
        counts = dict(
            total=total,
            valid=valid,
            nan=0,
            positive_inf=0,
            negative_inf=0,
            finite_nonpositive=total - valid,
        )
        item = dict(frame, pixel_counts=counts)
        _validate_depth_statistics(item, recipe)
        migrated.append(item)
    return _seal(
        dict(
            cached,
            identity=identity,
            frame_audit=migrated,
            audit_migration=dict(
                source_recipe_sha256=cached["identity"]["recipe_sha256"],
                source_content_sha256=cached["content_sha256"],
                policy="reuse_stricter_fully_finite_v1_evidence",
            ),
        )
    )


def _audit_scene(storage, recipe, scene_id, metadata_raw, split):
    import torch

    from fvtr.data.mvs_synth import (
        camera_from_entry,
        decode_depth,
        load_frame,
        transform_frame,
        validate_scene_metadata,
    )
    from fvtr.geometry import normalize_targets

    meta = json.loads(metadata_raw)
    entries = validate_scene_metadata(meta, scene_id)
    if len(entries) != recipe["frames_per_scene"]:
        raise ValueError(f"Declared frame count differs for {scene_id}")
    shapes = tuple(recipe["content_resolution"])
    frames, depth_failures = [], []
    payload = {}
    for frame_id, entry in entries.items():
        k, _ = camera_from_entry(entry)
        rgb_raw = storage.read_bytes(
            join(recipe["source_root"], scene_id, entry["image"])
        )
        depth_raw = storage.read_bytes(
            join(recipe["source_root"], scene_id, entry["depth"])
        )
        with Image.open(io.BytesIO(rgb_raw)) as image:
            rgb_hw = (image.height, image.width)
            if rgb_hw != shapes:
                raise ValueError(
                    f"Native RGB resolution differs: {scene_id}/{frame_id}"
                )
            image.load()  # headers alone cannot detect corrupt/truncated RGB
        depth = decode_depth(depth_raw, expected_shape=shapes)
        if (
            rgb_hw != shapes
            or tuple(depth.shape) != shapes
            or (entry["h"], entry["w"]) != shapes
        ):
            raise ValueError(
                f"Native RGB/depth resolution differs: {scene_id}/{frame_id}"
            )
        if not np.allclose(
            [k[0, 2], k[1, 2]], [shapes[1] / 2, shapes[0] / 2], rtol=0, atol=1e-4
        ):
            raise ValueError(
                f"Native principal point is not centered: {scene_id}/{frame_id}"
            )
        stats = depth_statistics(depth)
        hashes = dict(
            image=hashlib.sha256(rgb_raw).hexdigest(),
            depth=hashlib.sha256(depth_raw).hexdigest(),
        )
        payload[frame_id] = hashes
        frame_audit = dict(
            frame_id=frame_id,
            rgb_hw=list(rgb_hw),
            depth_hw=list(depth.shape),
            camera_sha256=fingerprint(entry),
            payload_sha256=hashes,
            **stats,
        )
        frames.append(frame_audit)
        if stats["valid_fraction"] < recipe["min_valid_fraction"]:
            depth_failures.append(
                dict(
                    frame_audit,
                    scene_id=scene_id,
                    min_valid_fraction=recipe["min_valid_fraction"],
                    source=join(recipe["source_root"], scene_id, entry["depth"]),
                )
            )
    if depth_failures:
        raise DepthAuditError(scene_id, depth_failures)
    scene = dict(
        id=scene_id,
        split=split,
        frames=list(entries),
        frame_entries=entries,
        metadata_sha256=hashlib.sha256(metadata_raw).hexdigest(),
        payload_sha256=payload,
    )
    anchors, rejected, geometry = [], [], []
    if split == "val":
        anchors, rejected = paired_anchors(entries, recipe)
        for pair in anchors:
            first, second = [
                load_frame(
                    storage,
                    {"source_root": recipe["source_root"]},
                    scene_id,
                    entries[name],
                    payload[name],
                )
                for name in pair
            ]
            diagnostic = _verify_pair_geometry(first, second, recipe["pair_geometry"])
            transformed = [
                transform_frame(
                    frame, recipe["resolution"], recipe["content_resolution"]
                )
                for frame in (first, second)
            ]
            scales = {}
            for views in (1, 2):
                batch = {
                    key: torch.from_numpy(
                        np.stack([frame[key] for frame in transformed[:views]])
                    )[None]
                    for key in ("depth", "valid", "intrinsics", "camera_to_world")
                }
                normalized = normalize_targets(batch)
                if not all(
                    torch.isfinite(normalized[key]).all()
                    for key in ("depth", "points", "extrinsics", "scale")
                ):
                    raise ValueError(
                        "MVS normalized fixed-window geometry is nonfinite"
                    )
                scales[str(views)] = float(normalized["scale"].item())
            geometry.append(
                dict(frame_ids=pair, normalized_scales=scales, **diagnostic)
            )
    return dict(
        scene=scene,
        frame_audit=frames,
        anchors=anchors,
        rejected_candidates=rejected,
        pair_geometry=geometry,
        source_declared_split=meta.get("split"),
        status="verified",
    )


def audit_shard(storage, roots, local, recipe, node_rank, nodes, workers=4):
    """Resume complete per-scene receipts; a failed frame always fails its node."""
    local = Path(local)
    split = fixed_split(recipe)
    recipe_hash = fingerprint(recipe)
    assigned = recipe["scene_ids"][node_rank::nodes]

    def check(scene_id):
        raw = storage.read_control(
            join(recipe["source_root"], scene_id, "scene_meta.json"), 4 * 1024**2
        )
        metadata_sha = hashlib.sha256(raw).hexdigest()
        identity = dict(
            recipe_sha256=recipe_hash, scene_id=scene_id, metadata_sha256=metadata_sha
        )
        relative = f"preparation-cache/{recipe_hash}/{scene_id}/{metadata_sha}.json"
        path = local / relative
        cached = _read_mirrors(storage, roots, relative, identity, path, repair=True)
        if cached is not None:
            return cached
        if (
            recipe.get("builder_version") == 2
            and recipe.get("depth_validity") == "finite_and_positive_no_quantile_clip"
        ):
            legacy = dict(recipe, builder_version=1)
            legacy.pop("depth_validity")
            legacy_hash = fingerprint(legacy)
            legacy_identity = dict(identity, recipe_sha256=legacy_hash)
            legacy_relative = (
                f"preparation-cache/{legacy_hash}/{scene_id}/{metadata_sha}.json"
            )
            old = _read_mirrors(
                storage,
                roots,
                legacy_relative,
                legacy_identity,
                local / legacy_relative,
            )
            if old is not None:
                result = _migrate_finite_v1(old, recipe, identity)
                _write_dual(storage, roots, path, relative, result)
                print(
                    f"MVS audit: scene {scene_id} reused verified fully-finite v1 evidence",
                    flush=True,
                )
                return result
        result = _seal(
            dict(
                identity=identity,
                **_audit_scene(storage, recipe, scene_id, raw, split[scene_id]),
            )
        )
        _write_dual(storage, roots, path, relative, result)
        return result

    completed, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check, name): name for name in assigned}
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                completed.append(result)
                nonfinite_frames = sum(
                    frame["finite_fraction"] < 1 for frame in result["frame_audit"]
                )
                minimum = min(
                    frame["valid_fraction"] for frame in result["frame_audit"]
                )
                print(
                    f"MVS audit node {node_rank}: {len(completed)}/{len(assigned)} scenes; latest {name}; "
                    f"nonfinite_frames={nonfinite_frames}; min_valid_fraction={minimum:.6f}",
                    flush=True,
                )
            except Exception as exc:
                failure = dict(scene_id=name, error=str(exc), kind="fatal_no_exclusion")
                if isinstance(exc, DepthAuditError):
                    failure["depth_failures"] = exc.failures
                failures.append(failure)
                print(
                    f"MVS audit node {node_rank}: scene {name} FAILED: {exc}",
                    flush=True,
                )
    completed.sort(key=lambda item: item["scene"]["id"])
    report = dict(
        recipe_sha256=recipe_hash,
        node_rank=node_rank,
        nodes=nodes,
        assigned=assigned,
        scenes=completed,
        failures=failures,
        status="failed" if failures else "verified",
    )
    atomic_json(local / "audit" / f"node{node_rank}.json", report)
    return report


def merge_shards(recipe, reports):
    scenes = []
    for rank, report in enumerate(reports):
        expected = recipe["scene_ids"][rank :: len(reports)]
        if (
            report.get("recipe_sha256") != fingerprint(recipe)
            or report.get("node_rank") != rank
            or report.get("nodes") != len(reports)
            or report.get("assigned") != expected
            or report.get("failures")
            or report.get("status") != "verified"
            or [row["scene"]["id"] for row in report.get("scenes", [])] != expected
        ):
            raise ValueError(
                "MVS preparation omitted, duplicated, failed or reassigned scenes"
            )
        for row in report["scenes"]:
            identity = dict(
                recipe_sha256=fingerprint(recipe),
                scene_id=row["scene"]["id"],
                metadata_sha256=row["scene"]["metadata_sha256"],
            )
            _checked(row, identity)
            scenes.append(row)
    scenes.sort(key=lambda item: item["scene"]["id"])
    if [row["scene"]["id"] for row in scenes] != recipe["scene_ids"]:
        raise ValueError("MVS aggregate catalog is incomplete")
    return scenes


def write_payload(local, recipe, index, scenes):
    from fvtr.data.mvs_synth import data_transform_sha256, data_transform_spec

    local = Path(local)
    split = fixed_split(recipe)
    common = {
        key: recipe[key]
        for key in (
            "camera_convention",
            "camera_model",
            "pose_type",
            "depth_type",
            "scale_type",
        )
    }
    manifest = dict(
        schema="fvtr-mvs-synth-v1",
        roots={"source_root": recipe["source_root"]},
        **common,
        scenes=[row["scene"] for row in scenes],
        split_provenance="Internal deterministic scene split; not an official benchmark",
    )
    atomic_json(local / FILES[0], manifest)
    transform = data_transform_spec(recipe["resolution"], recipe["content_resolution"])
    for views, filename in ((2, FILES[1]), (1, FILES[2])):
        windows = [
            dict(scene_id=row["scene"]["id"], frame_ids=pair[:views])
            for row in scenes
            for pair in row["anchors"]
        ]
        atomic_json(
            local / filename,
            dict(
                schema="fvtr-eval-windows-v1",
                dataset="mvs_synth",
                manifest_sha256=sha256(local / FILES[0]),
                resolution=recipe["resolution"],
                content_resolution=recipe["content_resolution"],
                views=views,
                windows_per_scene=recipe["windows_per_scene"],
                max_stride=recipe["max_stride"],
                seed=recipe["seed"],
                data_transform=transform,
                data_transform_sha256=data_transform_sha256(transform),
                windows=windows,
                verification=dict(
                    all_windows_decoded=True,
                    normalized_geometry_checked=True,
                    cross_view_geometry_checked=True,
                    every_source_frame_decoded=True,
                    identical_camera_pairs_excluded=True,
                    reference_first=True,
                    repair_policy="Only identical camera pairs replaced deterministically before fixing windows; no scene exclusion",
                ),
            ),
        )
    atomic_json(
        local / FILES[3],
        dict(
            schema="fvtr-mvs-audit-v1",
            recipe_sha256=fingerprint(recipe),
            source_index=index,
            verified_scenes=len(scenes),
            verified_frames=sum(len(row["frame_audit"]) for row in scenes),
            source_content_resolution=recipe["content_resolution"],
            network_resolution=recipe["resolution"],
            depth_validity=recipe.get("depth_validity", "legacy_all_finite"),
            frames_with_nonfinite=sum(
                frame["finite_fraction"] < 1
                for row in scenes
                for frame in row["frame_audit"]
            ),
            exclusions=[],
            scenes=scenes,
        ),
    )
    atomic_json(local / FILES[4], index)
    atomic_json(
        local / FILES[5],
        dict(
            policy=recipe["split_policy"],
            official_benchmark=False,
            train=[name for name, part in split.items() if part == "train"],
            val=[name for name, part in split.items() if part == "val"],
        ),
    )
    atomic_json(local / FILES[6], recipe)
    atomic_json(
        local / "bundle.json",
        dict(
            schema="fvtr-experiment-v1",
            files=[dict(path=name, sha256=sha256(local / name)) for name in FILES],
        ),
    )
    validate_payload(local, recipe)


def validate_payload(local, recipe):
    from fvtr.data.mvs_synth import data_transform_sha256, data_transform_spec

    local = Path(local)
    read = lambda name: json.loads((local / name).read_text(encoding="utf-8"))
    if read(FILES[6]) != recipe:
        raise ValueError("MVS input recipe differs")
    manifest, audit = read(FILES[0]), read(FILES[3])
    if (
        manifest.get("schema") != "fvtr-mvs-synth-v1"
        or manifest.get("roots") != {"source_root": recipe["source_root"]}
        or [row["id"] for row in manifest["scenes"]] != recipe["scene_ids"]
        or {row["id"]: row["split"] for row in manifest["scenes"]}
        != fixed_split(recipe)
        or audit.get("recipe_sha256") != fingerprint(recipe)
        or audit.get("exclusions") != []
        or audit.get("verified_frames")
        != len(recipe["scene_ids"]) * recipe["frames_per_scene"]
    ):
        raise ValueError("MVS manifest/audit coverage differs")
    if [row["scene"] for row in audit["scenes"]] != manifest["scenes"]:
        raise ValueError("MVS manifest is not backed by audit evidence")
    index = read(FILES[4])
    if (
        index != audit["source_index"]
        or index.get("scenes") != recipe["scene_ids"]
        or index.get("canonical_sha256") != recipe["source_index_sha256"]
    ):
        raise ValueError("MVS audited source index differs")
    split = read(FILES[5])
    expected_split = fixed_split(recipe)
    if (
        split.get("official_benchmark") is not False
        or split.get("policy") != recipe["split_policy"]
        or split.get("train")
        != [name for name, part in expected_split.items() if part == "train"]
        or split.get("val")
        != [name for name, part in expected_split.items() if part == "val"]
    ):
        raise ValueError("MVS internal experiment split differs")
    for row in audit["scenes"]:
        scene = row["scene"]
        identity = dict(
            recipe_sha256=fingerprint(recipe),
            scene_id=scene["id"],
            metadata_sha256=scene["metadata_sha256"],
        )
        _checked(row, identity)
        if [f["frame_id"] for f in row["frame_audit"]] != scene["frames"] or len(
            scene["frames"]
        ) != recipe["frames_per_scene"]:
            raise ValueError("MVS per-frame audit coverage differs")
        for frame in row["frame_audit"]:
            _validate_depth_statistics(frame, recipe)
            if (
                frame["rgb_hw"] != recipe["content_resolution"]
                or frame["depth_hw"] != recipe["content_resolution"]
                or not 0 <= frame["valid_fraction"] <= frame["finite_fraction"] <= 1
                or not recipe["min_valid_fraction"] <= frame["valid_fraction"] <= 1
                or frame["payload_sha256"] != scene["payload_sha256"][frame["frame_id"]]
            ):
                raise ValueError(
                    "MVS source native geometry or payload hash audit differs"
                )
        count = recipe["windows_per_scene"] if scene["split"] == "val" else 0
        if (
            len(row["anchors"]) != count
            or len(row["pair_geometry"]) != count
            or len({pair[0] for pair in row["anchors"]}) != count
        ):
            raise ValueError("MVS fixed anchors lack complete geometry evidence")
    expected = [
        dict(scene_id=row["scene"]["id"], frame_ids=pair)
        for row in audit["scenes"]
        for pair in row["anchors"]
    ]
    transform = data_transform_spec(recipe["resolution"], recipe["content_resolution"])
    for views, filename in ((2, FILES[1]), (1, FILES[2])):
        windows = read(filename)
        projected = [
            dict(scene_id=row["scene_id"], frame_ids=row["frame_ids"][:views])
            for row in expected
        ]
        if (
            windows.get("manifest_sha256") != sha256(local / FILES[0])
            or windows.get("windows") != projected
            or windows.get("views") != views
            or windows.get("dataset") != "mvs_synth"
            or windows.get("resolution") != recipe["resolution"]
            or windows.get("data_transform") != transform
            or windows.get("data_transform_sha256") != data_transform_sha256(transform)
            or not windows.get("verification", {}).get("normalized_geometry_checked")
            or len(projected)
            != recipe["validation_scenes"] * recipe["windows_per_scene"]
        ):
            raise ValueError("MVS paired evaluation windows differ")


def publish_snapshot(storage, roots, local, recipe):
    local = Path(local)
    bundle = read_bundle(local / "bundle.json", FILES, "fvtr-experiment-v1")
    verify_local(local, bundle)
    validate_payload(local, recipe)
    digest = sha256(local / "bundle.json")
    ready = dict(
        schema="fvtr-input-ready-v1",
        recipe_sha256=fingerprint(recipe),
        bundle_sha256=digest,
        snapshot="snapshots/" + digest,
    )
    errors = []
    for root in roots:
        try:
            previous = read_optional_json(storage, root, "ready.json")
            if previous is not None and previous != ready:
                raise ValueError("Published MVS inputs differ; use a new prefix")
            for item in bundle["files"] + [dict(path="bundle.json", sha256=digest)]:
                uri = join(root, ready["snapshot"], item["path"])
                storage.copy(str(local / item["path"]), uri)
                if storage.checksum(uri)["sha256"] != item["sha256"]:
                    raise ValueError(
                        f"MVS immutable snapshot checksum differs: {item['path']}"
                    )
            marker = local / "input_ready.json"
            atomic_json(marker, ready)
            current = read_optional_json(storage, root, "ready.json")
            if current is not None and current != ready:
                raise ValueError("Another preparation published different MVS inputs")
            storage.copy(str(marker), join(root, "ready.json"))
            if json.loads(storage.read_control(join(root, "ready.json"))) != ready:
                raise ValueError("MVS ready readback differs")
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    atomic_json(
        local / "input_publication.json",
        dict(status="failed" if errors else "verified", ready=ready, errors=errors),
    )
    if errors:
        raise IOError(f"MVS input publication failed: {errors}")
    return ready


def stage_snapshot(storage, roots, local, recipe, ready, backend="auto"):
    validate_ready(ready, fingerprint(recipe))
    prepare_dependencies(
        local,
        [join(root, ready["snapshot"]) for root in roots],
        backend=backend,
        required=FILES,
        schema="fvtr-experiment-v1",
        bundle_sha256=ready["bundle_sha256"],
    )
    bundle = read_bundle(Path(local) / "bundle.json", FILES, "fvtr-experiment-v1")
    # Both destinations are mandatory; every node verifies both complete copies.
    for root in roots:
        marker = read_optional_json(storage, root, "ready.json")
        if marker != ready:
            raise IOError("MVS ready is not present and identical at both destinations")
        remote_bundle = storage.read_control(
            join(root, ready["snapshot"], "bundle.json")
        )
        if hashlib.sha256(remote_bundle).hexdigest() != ready["bundle_sha256"]:
            raise ValueError("MVS remote bundle checksum differs")
        for item in bundle["files"]:
            if (
                storage.checksum(join(root, ready["snapshot"], item["path"]))["sha256"]
                != item["sha256"]
            ):
                raise ValueError("MVS remote snapshot payload checksum differs")
    validate_payload(local, recipe)
    atomic_json(Path(local) / "input_ready.json", ready)
    return ready


def prepare_inputs(
    roots,
    local,
    source_root=SOURCE_ROOT,
    nodes=1,
    node_rank=0,
    attempt_id="",
    workers=4,
    timeout=21600,
    backend="auto",
    interval=10,
    recipe=None,
    storage=None,
):
    """Every node audits modulo scenes, dual-publishes, then verifies ready."""
    import torch

    torch.set_num_threads(1)
    if (
        len(roots) != 2
        or len(set(str(root).rstrip("/") for root in roots)) != 2
        or not 0 <= node_rank < nodes
        or not 1 <= workers <= 32
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", attempt_id)
        or timeout <= 0
    ):
        raise ValueError(
            "Require two distinct roots, valid topology/attempt-id/workers/timeout"
        )
    recipe = recipe or make_recipe(source_root)
    storage = storage or Storage(backend, serialize_mox=True)
    local = Path(local)
    identity = dict(
        recipe_sha256=fingerprint(recipe), nodes=nodes, attempt_id=attempt_id
    )
    exchange = f"preparation/{fingerprint(recipe)}/{attempt_id}"
    status_name = f"{exchange}/node{node_rank}.json"
    status_file = local / "preparation_status.json"

    def write_status(status, **extra):
        _write_dual(
            storage,
            roots,
            status_file,
            status_name,
            _seal(dict(identity=identity, status=status, node_rank=node_rank, **extra)),
        )

    def poll(name):
        deadline = time.monotonic() + timeout
        while True:
            for rank in range(nodes):
                # Status is mutable: mirrors can legitimately be one transition
                # apart. A failed state from either destination always wins.
                for root in roots:
                    status = read_optional_json(
                        storage, join(root, exchange), f"node{rank}.json"
                    )
                    if status is not None:
                        _checked(status, identity)
                        if status.get("status") == "failed":
                            raise RuntimeError(
                                f"MVS preparation node {rank} failed: {status.get('error')}"
                            )
            result = _read_mirrors(storage, roots, name, identity, require_dual=True)
            if result is not None:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for MVS preparation {name}")
            time.sleep(min(interval, max(0, deadline - time.monotonic())))

    try:
        ready = resolve_ready(storage, roots, fingerprint(recipe))
        if ready is not None:
            # A prior attempt may have published only one mirror. Stage from a
            # valid copy and let the sole leader repair both immutable copies.
            prepare_dependencies(
                local,
                [join(root, ready["snapshot"]) for root in roots],
                backend=backend,
                required=FILES,
                schema="fvtr-experiment-v1",
                bundle_sha256=ready["bundle_sha256"],
            )
            validate_payload(local, recipe)
            if node_rank == 0:
                ready = publish_snapshot(storage, roots, local, recipe)
                _write_dual(
                    storage,
                    roots,
                    local / "published.json",
                    f"{exchange}/published.json",
                    _seal(dict(identity=identity, ready=ready)),
                )
            else:
                ready = poll(f"{exchange}/published.json")["ready"]
            return stage_snapshot(storage, roots, local, recipe, ready, backend)
        write_status("auditing")
        index = read_source_index(storage, recipe)
        report = audit_shard(storage, roots, local, recipe, node_rank, nodes, workers)
        relative = f"{exchange}/report{node_rank}.json"
        _write_dual(
            storage,
            roots,
            local / "report.json",
            relative,
            _seal(dict(identity=identity, report=report, source_index=index)),
        )
        if report["failures"]:
            # Full pixel diagnostics remain in the dual-published node report.
            summaries = [
                {key: row[key] for key in ("scene_id", "error", "kind")}
                for row in report["failures"]
            ]
            raise ValueError(f"MVS source audit failed without exclusions: {summaries}")
        write_status("audited")
        if node_rank == 0:
            reports = [poll(f"{exchange}/report{rank}.json") for rank in range(nodes)]
            if any(item["source_index"] != index for item in reports):
                raise ValueError("MVS nodes read different source indexes")
            scenes = merge_shards(recipe, [item["report"] for item in reports])
            write_payload(local, recipe, index, scenes)
            ready = publish_snapshot(storage, roots, local, recipe)
            _write_dual(
                storage,
                roots,
                local / "published.json",
                f"{exchange}/published.json",
                _seal(dict(identity=identity, ready=ready)),
            )
        else:
            ready = poll(f"{exchange}/published.json")["ready"]
        result = stage_snapshot(storage, roots, local, recipe, ready, backend)
        write_status("verified", ready=ready)
        return result
    except Exception as exc:
        try:
            write_status("failed", error=str(exc))
        except Exception as publication_error:
            raise RuntimeError(
                f"{exc}; failure broadcast also failed: {publication_error}"
            ) from exc
        raise
