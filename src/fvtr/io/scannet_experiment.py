"""Exhaustive, resumable ScanNet++ v2 rendered-GT input preparation.

Quality exclusions are evidence, whereas missing/corrupt objects and coordinate
errors abort preparation. Scene records and audits are sharded to bound readers'
memory. CPU preparation must run under the cluster's all-card keepalive wrapper.
"""

import hashlib
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np

from . import dataset_preparation as shared
from .artifacts import atomic_json, sha256
from .dataset_preparation import _checked, _read_mirrors, _seal, _write_dual
from .dependencies import read_bundle, verify_local
from .experiment import fingerprint
from .mvs_experiment import _verify_pair_geometry
from .storage import Storage, join
from .wai_repair import DataOnlyUnpickler

SOURCE_ROOT = (
    "obs://yw-ads-training-gy1/data/external/personal/g00833899/y50046448/"
    "dataset/wai_dataset/scannetppv2"
)
INDEX_SHA256 = "9ef4f7797d7d0a57b0ffa2f2d6bd07d88a19fddb9f2a520bbcf35dbef8db842d"
INDEX_FILE = Path(__file__).parents[1] / "data/metadata/scannetppv2_sequence_list.json"
SCENE_IDS = tuple(json.loads(INDEX_FILE.read_text(encoding="utf-8")))
CONTENT_RESOLUTION = (1168, 1752)
RESOLUTION = (1216, 1792)
FILES = (
    "manifests/scannetpp.json",
    "manifests/scannetpp_eval_2v.json",
    "manifests/scannetpp_eval_1v.json",
    "audit/scannetpp_audit.json",
    "source/sequence_list.json",
    "source/split.json",
    "source/recipe.json",
)


def make_recipe(source_root=SOURCE_ROOT):
    if len(SCENE_IDS) != 956 or fingerprint(SCENE_IDS) != INDEX_SHA256:
        raise ValueError("Bundled ScanNet++ source index differs")
    return dict(
        schema="fvtr-scannetpp-input-recipe-v1",
        builder_version=1,
        source_root=str(source_root).rstrip("/"),
        scene_ids=list(SCENE_IDS),
        source_index_sha256=INDEX_SHA256,
        content_resolution=list(CONTENT_RESOLUTION),
        resolution=list(RESOLUTION),
        validation_scenes=96,
        evaluation_scenes=12,
        windows_per_scene=4,
        max_stride=8,
        seed=20261030,
        min_valid_fraction=0.1,
        min_eligible_scene_fraction=0.8,
        covisibility_threshold=0.25,
        covisibility_policy="minimum_of_directed_values_divided_by_source_diagonal",
        depth_validity="finite_positive_and_anon_valid_no_quantile_clip",
        split_policy="sha256_scannetpp_native_v1_first96_validation",
        frame_audit="every_nonflagged_rgb_anon_mask_depth_full_decode_camera_and_sha256",
        quality_exclusions=[
            "is_bad",
            "_is_interpolated",
            "native_valid_fraction_below_0.1",
            "no_eligible_pair",
        ],
        unindexed_policy="never_admit_unindexed_directories",
        pair_geometry=dict(
            sample_stride=16,
            min_overlap_fraction=0.05,
            max_median_relative_z_error=0.1,
            directions="both",
        ),
        camera_convention="opencv",
        camera_model="PINHOLE",
        pose_type="camera_to_world",
        depth_type="z",
        scale_type="metric",
    )


def fixed_split(recipe):
    order = sorted(
        recipe["scene_ids"], key=lambda x: fingerprint(["scannetpp_native_v1", x])
    )
    val = set(order[: recipe["validation_scenes"]])
    return {name: "val" if name in val else "train" for name in recipe["scene_ids"]}


def read_source_index(storage, recipe):
    uri = join(recipe["source_root"], "sequence_list.pkl")
    raw = storage.read_control(uri, 4 * 1024**2)
    names = DataOnlyUnpickler(io.BytesIO(raw)).load()
    if (
        names != recipe["scene_ids"]
        or fingerprint(names) != recipe["source_index_sha256"]
    ):
        raise ValueError("ScanNet++ source sequence index differs from pinned catalog")
    return dict(
        scenes=names,
        canonical_sha256=fingerprint(names),
        source=uri,
        source_pickle_sha256=hashlib.sha256(raw).hexdigest(),
    )


def read_covisibility(storage, recipe, scene_id, meta, count):
    declaration = meta["scene_modalities"]["pairwise_covisibility"]
    key = declaration.get("scene_key", "")
    path = PurePosixPath(key)
    if (
        declaration.get("format") != "mmap"
        or path.is_absolute()
        or "\\" in key
        or any(part in ("", ".", "..") for part in key.split("/"))
        or not key.startswith("covisibility/")
        or not key.endswith(".npy")
    ):
        raise ValueError("Invalid source covisibility declaration")
    raw = storage.read_bytes(join(recipe["source_root"], scene_id, key))
    matrix = np.load(io.BytesIO(raw), allow_pickle=False)
    if (
        not isinstance(matrix, np.ndarray)
        or matrix.shape != (count, count)
        or matrix.dtype.kind not in "fiu"
        or not np.isfinite(matrix).all()
        or (matrix < 0).any()
    ):
        raise ValueError("Invalid source covisibility matrix shape/type/values")
    return matrix, dict(
        path=key,
        sha256=hashlib.sha256(raw).hexdigest(),
        shape=list(matrix.shape),
        normalization=recipe["covisibility_policy"],
    )


def eligible_pairs(entries, matrix, recipe):
    from fvtr.data.mvs_synth import camera_from_entry

    names = list(entries)
    by_index = {entry["source_index"]: name for name, entry in entries.items()}
    poses = {name: camera_from_entry(entry)[1] for name, entry in entries.items()}
    pairs, reasons = (
        [],
        dict(no_original_neighbor=0, low_covisibility=0, identical_pose=0),
    )
    for first in names:
        i = entries[first]["source_index"]
        for stride in range(1, recipe["max_stride"] + 1):
            j = i + stride
            second = by_index.get(j)
            if second is None:
                reasons["no_original_neighbor"] += 1
                continue
            if (
                matrix[i, i] <= 0
                or matrix[j, j] <= 0
                or min(
                    float(matrix[i, j] / matrix[i, i]),
                    float(matrix[j, i] / matrix[j, j]),
                )
                < recipe["covisibility_threshold"]
            ):
                reasons["low_covisibility"] += 1
                continue
            if np.allclose(poses[first], poses[second], rtol=0, atol=1e-5):
                reasons["identical_pose"] += 1
                continue
            pairs.append([first, second])
    return pairs, reasons


def paired_anchors(pairs, count):
    """Four distinct reference IDs spread over the original-order pair list."""
    references = list(dict.fromkeys(pair[0] for pair in pairs))
    if len(references) < count:
        return []
    anchors = []
    for window in range(count):
        first = references[window * len(references) // count]
        candidates = [pair for pair in pairs if pair[0] == first]
        anchors.append(candidates[min(window, len(candidates) - 1)])
    return anchors


def _audit_scene(storage, recipe, scene_id, metadata_raw, split):
    import torch
    from fvtr.data.scannetpp import load_frame, transform_frame, validate_scene_metadata
    from fvtr.geometry import normalize_targets

    meta = json.loads(metadata_raw)
    source_entries = validate_scene_metadata(meta, scene_id)
    matrix, covisibility = read_covisibility(
        storage, recipe, scene_id, meta, len(source_entries)
    )
    entries, payload, evidence, exclusions = {}, {}, [], []
    keep_keys = (
        "frame_name",
        "file_path",
        "image",
        "anon_mask",
        "rendered_depth",
        "h",
        "w",
        "fl_x",
        "fl_y",
        "cx",
        "cy",
        "transform_matrix",
        "source_index",
        "is_bad",
        "_is_interpolated",
    )
    for frame_id, entry in source_entries.items():
        ordinal = entry["source_index"]
        flags = [key for key in ("is_bad", "_is_interpolated") if entry[key]]
        if flags:
            exclusions.append(
                dict(
                    frame_id=frame_id,
                    source_index=ordinal,
                    reasons=flags,
                    decoded=False,
                    evidence="source_metadata_flags",
                )
            )
            continue
        if [entry["h"], entry["w"]] != recipe["content_resolution"]:
            raise ValueError(
                f"Native ScanNet++ resolution differs: {scene_id}/{frame_id}"
            )
        frame = load_frame(
            storage, {"source_root": recipe["source_root"]}, scene_id, entry
        )
        valid_fraction = float(frame["valid"].mean())
        row = dict(
            frame_id=frame_id,
            source_index=ordinal,
            valid_fraction=valid_fraction,
            anon_valid_fraction=frame["anon_valid_fraction"],
            depth_statistics=frame["raw_depth_statistics"],
            payload_sha256=frame["payload_sha256"],
            camera_sha256=fingerprint(entry),
        )
        evidence.append(row)
        if valid_fraction < recipe["min_valid_fraction"]:
            exclusions.append(
                dict(
                    frame_id=frame_id,
                    source_index=ordinal,
                    reasons=["native_valid_fraction_below_0.1"],
                    decoded=True,
                    valid_fraction=valid_fraction,
                )
            )
        else:
            entries[frame_id] = {key: entry[key] for key in keep_keys}
            payload[frame_id] = frame["payload_sha256"]
        del frame
    pairs, pair_rejections = eligible_pairs(entries, matrix, recipe)
    anchors = (
        paired_anchors(pairs, recipe["windows_per_scene"]) if split == "val" else []
    )
    geometry = []
    for pair in anchors:
        frames = [
            load_frame(
                storage,
                {"source_root": recipe["source_root"]},
                scene_id,
                entries[name],
                payload[name],
            )
            for name in pair
        ]
        diagnostics = [
            _verify_pair_geometry(frames[0], frames[1], recipe["pair_geometry"]),
            _verify_pair_geometry(frames[1], frames[0], recipe["pair_geometry"]),
        ]
        transformed = [
            transform_frame(frame, recipe["resolution"], recipe["content_resolution"])
            for frame in frames
        ]
        scales = {}
        for views in (1, 2):
            batch = {
                key: torch.from_numpy(np.stack([f[key] for f in transformed[:views]]))[
                    None
                ]
                for key in ("depth", "valid", "intrinsics", "camera_to_world")
            }
            normalized = normalize_targets(batch)
            if not all(
                torch.isfinite(normalized[key]).all()
                for key in ("depth", "points", "extrinsics", "scale")
            ):
                raise ValueError("ScanNet++ normalized geometry is nonfinite")
            scales[str(views)] = float(normalized["scale"].item())
        geometry.append(
            dict(frame_ids=pair, directions=diagnostics, normalized_scales=scales)
        )
    scene = dict(
        id=scene_id,
        split=split,
        frames=list(entries),
        frame_entries=entries,
        source_indices={name: entry["source_index"] for name, entry in entries.items()},
        metadata_sha256=hashlib.sha256(metadata_raw).hexdigest(),
        payload_sha256=payload,
        training_pairs=pairs,
        pair_count=len(pairs),
    )
    return dict(
        scene=scene,
        source_frame_ids=list(source_entries),
        source_frame_count=len(source_entries),
        frame_audit=evidence,
        frame_exclusions=exclusions,
        scene_exclusion=None if pairs else "no_eligible_pair",
        covisibility=covisibility,
        pair_rejections=pair_rejections,
        anchors=anchors,
        pair_geometry=geometry,
        source_declared_split=meta.get("split"),
        status="verified",
    )


def audit_shard(storage, roots, local, recipe, node_rank, nodes, workers=4):
    local, recipe_hash = Path(local), fingerprint(recipe)
    split = fixed_split(recipe)
    assigned = recipe["scene_ids"][node_rank::nodes]

    def check(name):
        raw = storage.read_control(
            join(recipe["source_root"], name, "scene_meta.json"), 16 * 1024**2
        )
        identity = dict(
            recipe_sha256=recipe_hash,
            scene_id=name,
            metadata_sha256=hashlib.sha256(raw).hexdigest(),
        )
        relative = (
            f"preparation-cache/{recipe_hash}/{name}/{identity['metadata_sha256']}.json"
        )
        row = _read_mirrors(
            storage, roots, relative, identity, local / relative, repair=True
        )
        if row is None:
            row = _seal(
                dict(
                    identity=identity,
                    **_audit_scene(storage, recipe, name, raw, split[name]),
                )
            )
            _write_dual(storage, roots, local / relative, relative, row)
        return dict(
            scene_id=name,
            identity=identity,
            receipt_path=relative,
            content_sha256=row["content_sha256"],
            accepted=row["scene_exclusion"] is None,
            retained_frames=len(row["scene"]["frames"]),
            source_frames=row["source_frame_count"],
            excluded_frames=len(row["frame_exclusions"]),
        )

    scenes, failures = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check, name): name for name in assigned}
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                scenes.append(result)
                print(
                    f"ScanNet++ audit node {node_rank}: {len(scenes)}/{len(assigned)}; "
                    f"{name} retained={result['retained_frames']}/{result['source_frames']}",
                    flush=True,
                )
            except Exception as exc:
                failures.append(
                    dict(scene_id=name, kind="fatal_source_error", error=str(exc))
                )
                print(
                    f"ScanNet++ audit node {node_rank}: {name} FAILED: {exc}",
                    flush=True,
                )
    order = {name: i for i, name in enumerate(recipe["scene_ids"])}
    scenes.sort(key=lambda row: order[row["scene_id"]])
    report = dict(
        recipe_sha256=recipe_hash,
        node_rank=node_rank,
        nodes=nodes,
        assigned=assigned,
        scenes=scenes,
        failures=failures,
        status="failed" if failures else "verified",
    )
    atomic_json(local / "audit" / f"node{node_rank}.json", report)
    return report


def merge_shards(recipe, reports):
    refs = []
    for rank, report in enumerate(reports):
        assigned = recipe["scene_ids"][rank :: len(reports)]
        if (
            report.get("recipe_sha256") != fingerprint(recipe)
            or report.get("node_rank") != rank
            or report.get("nodes") != len(reports)
            or report.get("assigned") != assigned
            or report.get("failures")
            or report.get("status") != "verified"
            or [row["scene_id"] for row in report.get("scenes", [])] != assigned
        ):
            raise ValueError(
                "ScanNet++ audit omitted, failed, duplicated or reassigned scenes"
            )
        refs.extend(report["scenes"])
    order = {name: i for i, name in enumerate(recipe["scene_ids"])}
    refs.sort(key=lambda row: order[row["scene_id"]])
    if [row["scene_id"] for row in refs] != recipe["scene_ids"]:
        raise ValueError("ScanNet++ aggregate source catalog incomplete")
    return refs


def _scene_summary(row):
    scene = row["scene"]
    return dict(
        scene_id=scene["id"],
        split=scene["split"],
        source_frames=row["source_frame_count"],
        decoded_frames=len(row["frame_audit"]),
        retained_frames=len(scene["frames"]),
        excluded_frames=len(row["frame_exclusions"]),
        pair_count=scene["pair_count"],
        scene_exclusion=row["scene_exclusion"],
        anchors=row["anchors"],
        pair_geometry=row["pair_geometry"],
    )


def _eligibility(recipe, summaries):
    split = fixed_split(recipe)
    accepted = {
        part: [
            row["scene_id"]
            for row in summaries
            if row["split"] == part and row["scene_exclusion"] is None
        ]
        for part in ("train", "val")
    }
    minima = {
        part: math.ceil(
            sum(value == part for value in split.values())
            * recipe["min_eligible_scene_fraction"]
        )
        for part in accepted
    }
    candidates = sorted(
        (
            row["scene_id"]
            for row in summaries
            if row["split"] == "val"
            and row["scene_exclusion"] is None
            and len(row["anchors"]) == recipe["windows_per_scene"]
        ),
        key=lambda x: fingerprint(["scannetpp_eval_v1", x]),
    )
    failures = [
        f"{part} accepted {len(accepted[part])} < {minimum} required"
        for part, minimum in minima.items()
        if len(accepted[part]) < minimum
    ]
    if len(candidates) < recipe["evaluation_scenes"]:
        failures.append("Too few validation scenes with distinct verified anchors")
    return dict(
        accepted=accepted,
        minimum_scenes=minima,
        failures=failures,
        evaluation_candidates=candidates,
        evaluation_pool_sha256=fingerprint(candidates),
        selected_evaluation_scenes=candidates[: recipe["evaluation_scenes"]],
    )


def write_payload(local, recipe, index, refs, storage, roots):
    from fvtr.data.scannetpp import data_transform_sha256, data_transform_spec

    local = Path(local)
    descriptors, summaries, files = [], [], list(FILES)
    for ref in refs:
        row = _read_mirrors(
            storage,
            roots,
            ref["receipt_path"],
            ref["identity"],
            local / ref["receipt_path"],
            repair=True,
        )
        if row is None or row["content_sha256"] != ref["content_sha256"]:
            raise ValueError("ScanNet++ scene receipt reference differs")
        name = ref["scene_id"]
        audit_path = f"audit/scenes/{name}.json"
        atomic_json(local / audit_path, row)
        files.append(audit_path)
        summary = dict(
            _scene_summary(row),
            audit_path=audit_path,
            audit_sha256=sha256(local / audit_path),
        )
        summaries.append(summary)
        if row["scene_exclusion"] is None:
            scene = row["scene"]
            record_path = f"records/{name}.json"
            record_file = f"manifests/{record_path}"
            atomic_json(local / record_file, scene)
            record_bytes = (local / record_file).stat().st_size
            if record_bytes > 8 * 1024**2:
                raise ValueError(f"ScanNet++ scene record exceeds reader bound: {name}")
            files.append(record_file)
            descriptor = {
                key: scene[key]
                for key in (
                    "id",
                    "split",
                    "frames",
                    "source_indices",
                    "metadata_sha256",
                    "pair_count",
                )
            }
            descriptors.append(
                dict(
                    descriptor,
                    record_path=record_path,
                    record_sha256=sha256(local / record_file),
                    record_bytes=record_bytes,
                )
            )
    eligibility = _eligibility(recipe, summaries)
    audit = dict(
        schema="fvtr-scannetpp-audit-v1",
        recipe_sha256=fingerprint(recipe),
        source_index=index,
        source_scenes=len(summaries),
        accepted_scenes=len(descriptors),
        source_frames=sum(r["source_frames"] for r in summaries),
        decoded_frames=sum(r["decoded_frames"] for r in summaries),
        retained_frames=sum(r["retained_frames"] for r in summaries),
        excluded_frames=sum(r["excluded_frames"] for r in summaries),
        eligibility=eligibility,
        scenes=summaries,
        exclusions=[
            dict(scene_id=r["scene_id"], reason=r["scene_exclusion"])
            for r in summaries
            if r["scene_exclusion"] is not None
        ],
    )
    atomic_json(local / FILES[3], audit)
    if eligibility["failures"]:
        _write_dual(
            storage,
            roots,
            local / "quality_gate.json",
            f"quality-reports/{fingerprint(recipe)}/failed.json",
            _seal(dict(identity={"recipe_sha256": fingerprint(recipe)}, audit=audit)),
        )
        raise ValueError(
            f"ScanNet++ quality coverage gate failed: {eligibility['failures']}"
        )
    transform = data_transform_spec(recipe["resolution"], recipe["content_resolution"])
    manifest = dict(
        schema="fvtr-scannetpp-v1",
        roots={"source_root": recipe["source_root"]},
        **{
            key: recipe[key]
            for key in (
                "camera_convention",
                "camera_model",
                "pose_type",
                "depth_type",
                "scale_type",
            )
        },
        scenes=descriptors,
        data_transform=transform,
        data_transform_sha256=data_transform_sha256(transform),
        split_provenance="Internal scene split, not official benchmark or zero-shot evidence",
    )
    atomic_json(local / FILES[0], manifest)
    by_scene = {row["scene_id"]: row for row in summaries}
    selected = eligibility["selected_evaluation_scenes"]
    for views, filename in ((2, FILES[1]), (1, FILES[2])):
        windows = [
            dict(scene_id=name, frame_ids=pair[:views])
            for name in selected
            for pair in by_scene[name]["anchors"]
        ]
        atomic_json(
            local / filename,
            dict(
                schema="fvtr-eval-windows-v1",
                dataset="scannetpp",
                manifest_sha256=sha256(local / FILES[0]),
                views=views,
                resolution=recipe["resolution"],
                content_resolution=recipe["content_resolution"],
                seed=recipe["seed"],
                windows=windows,
                data_transform=transform,
                data_transform_sha256=data_transform_sha256(transform),
                selected_scene_ids=selected,
                eligible_pool_sha256=eligibility["evaluation_pool_sha256"],
                verification=dict(
                    all_windows_decoded=True,
                    normalized_geometry_checked=True,
                    cross_view_geometry_checked=True,
                    cross_view_directions="both",
                    every_nonflagged_source_frame_decoded=True,
                    reference_first=True,
                ),
            ),
        )
    atomic_json(local / FILES[4], index)
    split = fixed_split(recipe)
    atomic_json(
        local / FILES[5],
        dict(
            policy=recipe["split_policy"],
            official_benchmark=False,
            **{
                part: [name for name, value in split.items() if value == part]
                for part in ("train", "val")
            },
            accepted=eligibility["accepted"],
            selected_evaluation_scenes=selected,
        ),
    )
    atomic_json(local / FILES[6], recipe)
    atomic_json(
        local / "bundle.json",
        dict(
            schema="fvtr-experiment-v1",
            files=[dict(path=name, sha256=sha256(local / name)) for name in files],
        ),
    )
    validate_payload(local, recipe)


def validate_payload(local, recipe):
    from fvtr.data.scannetpp import (
        ScanNetPPOnline,
        data_transform_sha256,
        data_transform_spec,
    )

    local = Path(local)
    read = lambda name: json.loads((local / name).read_text(encoding="utf-8"))
    manifest, audit, index, split = [read(FILES[i]) for i in (0, 3, 4, 5)]
    if (
        read(FILES[6]) != recipe
        or index != audit["source_index"]
        or index.get("scenes") != recipe["scene_ids"]
        or index.get("canonical_sha256") != recipe["source_index_sha256"]
        or audit.get("recipe_sha256") != fingerprint(recipe)
        or [row["scene_id"] for row in audit["scenes"]] != recipe["scene_ids"]
        or manifest.get("roots") != {"source_root": recipe["source_root"]}
    ):
        raise ValueError("ScanNet++ input identity/coverage differs")
    expected_split = fixed_split(recipe)
    if (
        split.get("official_benchmark") is not False
        or split.get("policy") != recipe["split_policy"]
        or any(
            split.get(part)
            != [name for name, value in expected_split.items() if value == part]
            for part in ("train", "val")
        )
    ):
        raise ValueError("ScanNet++ internal split differs")
    descriptors = {row["id"]: row for row in manifest["scenes"]}
    expected_files = set(FILES)
    expected_files.update(f"audit/scenes/{name}.json" for name in recipe["scene_ids"])
    expected_files.update(f"manifests/records/{name}.json" for name in descriptors)
    bundle = read_bundle(local / "bundle.json", FILES, "fvtr-experiment-v1")
    if {item["path"] for item in bundle["files"]} != expected_files:
        raise ValueError("ScanNet++ bundle omits or adds dynamic scene records/audits")
    verify_local(local, bundle)
    for summary in audit["scenes"]:
        name = summary["scene_id"]
        if (
            summary["audit_path"] != f"audit/scenes/{name}.json"
            or sha256(local / summary["audit_path"]) != summary["audit_sha256"]
        ):
            raise ValueError("ScanNet++ scene audit checksum/path differs")
        row = read(summary["audit_path"])
        scene = row["scene"]
        _checked(
            row,
            dict(
                recipe_sha256=fingerprint(recipe),
                scene_id=name,
                metadata_sha256=scene["metadata_sha256"],
            ),
        )
        if _scene_summary(row) != {
            key: value
            for key, value in summary.items()
            if key not in ("audit_path", "audit_sha256")
        }:
            raise ValueError("ScanNet++ aggregate scene summary differs")
        source_ids = row["source_frame_ids"]
        ordinals = {frame_id: index for index, frame_id in enumerate(source_ids)}
        excluded = {f["frame_id"]: f for f in row["frame_exclusions"]}
        checked = {f["frame_id"]: f for f in row["frame_audit"]}
        if (
            scene["split"] != expected_split[name]
            or len(source_ids) != len(set(source_ids))
            or len(source_ids) != row["source_frame_count"]
            or len(excluded) != len(row["frame_exclusions"])
            or len(checked) != len(row["frame_audit"])
            or set(scene["frames"]) & set(excluded)
            or set(scene["frames"]) | set(excluded) != set(source_ids)
            or set(checked)
            != set(scene["frames"]) | {n for n, f in excluded.items() if f["decoded"]}
        ):
            raise ValueError("ScanNet++ frame audit coverage differs")
        for frame_id, frame in checked.items():
            fraction = frame["valid_fraction"]
            if not 0 <= fraction <= frame["anon_valid_fraction"] <= 1:
                raise ValueError("ScanNet++ native geometry audit invalid")
            if frame_id in scene["frames"] and fraction < recipe["min_valid_fraction"]:
                raise ValueError("ScanNet++ retained frame fails native coverage")
            if frame["source_index"] != ordinals[frame_id]:
                raise ValueError("ScanNet++ original frame ordinal changed")
            if frame_id in scene["frames"] and (
                scene["source_indices"][frame_id] != ordinals[frame_id]
                or frame["payload_sha256"] != scene["payload_sha256"][frame_id]
            ):
                raise ValueError("ScanNet++ retained frame evidence differs")
        for frame_id, exclusion in excluded.items():
            reasons = exclusion["reasons"]
            if exclusion["source_index"] != ordinals[frame_id]:
                raise ValueError("ScanNet++ excluded original frame ordinal changed")
            if exclusion["decoded"]:
                if reasons != ["native_valid_fraction_below_0.1"] or not (
                    exclusion["valid_fraction"]
                    == checked[frame_id]["valid_fraction"]
                    < recipe["min_valid_fraction"]
                ):
                    raise ValueError("ScanNet++ low-coverage exclusion lacks evidence")
            elif not reasons or set(reasons) - {"is_bad", "_is_interpolated"}:
                raise ValueError("ScanNet++ unsupported metadata exclusion")
        expected_anchors = (
            paired_anchors(scene["training_pairs"], recipe["windows_per_scene"])
            if scene["split"] == "val"
            else []
        )
        if row["anchors"] != expected_anchors or len(row["pair_geometry"]) != len(
            expected_anchors
        ):
            raise ValueError("ScanNet++ fixed anchors lack complete geometry evidence")
        for pair, geometry in zip(expected_anchors, row["pair_geometry"]):
            if geometry["frame_ids"] != pair or len(geometry["directions"]) != 2:
                raise ValueError("ScanNet++ bidirectional geometry evidence differs")
            if set(geometry["normalized_scales"]) != {"1", "2"} or not all(
                np.isfinite(value) and value > 0
                for value in geometry["normalized_scales"].values()
            ):
                raise ValueError(
                    "ScanNet++ fixed-window normalization evidence invalid"
                )
            for direction in geometry["directions"]:
                if (
                    direction["sampled_source_points"] <= 0
                    or direction["overlapping_valid_points"] <= 0
                    or not recipe["pair_geometry"]["min_overlap_fraction"]
                    <= direction["overlap_fraction"]
                    <= 1
                    or not 0
                    <= direction["median_relative_z_error"]
                    <= recipe["pair_geometry"]["max_median_relative_z_error"]
                ):
                    raise ValueError(
                        "ScanNet++ cross-view correspondence evidence invalid"
                    )
        if row["scene_exclusion"] is None:
            desc = descriptors.pop(name)
            record_file = local / "manifests" / desc["record_path"]
            if (
                desc["record_path"] != f"records/{name}.json"
                or sha256(record_file) != desc["record_sha256"]
                or record_file.stat().st_size != desc["record_bytes"]
                or read(f"manifests/{desc['record_path']}") != scene
            ):
                raise ValueError("ScanNet++ scene record differs from source audit")
        elif row["scene_exclusion"] != "no_eligible_pair" or scene["training_pairs"]:
            raise ValueError("ScanNet++ unsupported scene exclusion")
    eligibility = _eligibility(recipe, audit["scenes"])
    if (
        descriptors
        or eligibility != audit["eligibility"]
        or eligibility["failures"]
        or split["accepted"] != eligibility["accepted"]
    ):
        raise ValueError("ScanNet++ eligibility/quality coverage differs")
    transform = data_transform_spec(recipe["resolution"], recipe["content_resolution"])
    summaries = {row["scene_id"]: row for row in audit["scenes"]}
    for views, filename in ((2, FILES[1]), (1, FILES[2])):
        windows = read(filename)
        expected = [
            dict(scene_id=name, frame_ids=pair[:views])
            for name in eligibility["selected_evaluation_scenes"]
            for pair in summaries[name]["anchors"]
        ]
        if (
            windows.get("windows") != expected
            or windows.get("views") != views
            or len(expected)
            != recipe["evaluation_scenes"] * recipe["windows_per_scene"]
            or windows.get("manifest_sha256") != sha256(local / FILES[0])
            or windows.get("data_transform") != transform
            or windows.get("data_transform_sha256") != data_transform_sha256(transform)
        ):
            raise ValueError("ScanNet++ nested fixed windows differ")
    # Validate every per-scene reader record without retaining the whole corpus.
    for part in ("train", "val"):
        dataset = ScanNetPPOnline(
            local / FILES[0],
            part,
            backend="local",
            views=2,
            resolution=recipe["resolution"],
            content_resolution=recipe["content_resolution"],
        )
        for scene in dataset.scenes:
            dataset._scene_record(scene)


def publish_snapshot(storage, roots, local, recipe):
    return shared.publish_snapshot(
        storage, roots, local, recipe, FILES, validate_payload
    )


def stage_snapshot(storage, roots, local, recipe, ready, backend="auto"):
    return shared.stage_snapshot(
        storage, roots, local, recipe, ready, backend, FILES, validate_payload
    )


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
    storage = storage or Storage(backend, serialize_mox=True)
    operations = SimpleNamespace(
        files=FILES,
        validate_payload=validate_payload,
        publish_snapshot=publish_snapshot,
        stage_snapshot=stage_snapshot,
        read_source_index=read_source_index,
        audit_shard=audit_shard,
        merge_shards=merge_shards,
        write_payload=lambda loc, rec, index, refs: write_payload(
            loc, rec, index, refs, storage, roots
        ),
    )
    return shared.prepare_inputs(
        roots,
        local,
        operations,
        recipe or make_recipe(source_root),
        nodes=nodes,
        node_rank=node_rank,
        attempt_id=attempt_id,
        workers=workers,
        timeout=timeout,
        backend=backend,
        interval=interval,
        storage=storage,
    )
