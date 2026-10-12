"""Resumable per-scene WAI diagnostics; never write to the dataset itself."""

import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from fvtr.data.wai_audit import POLICY, audit_frame
from .storage import join, obs_parts
from .wai_repair import REQUIRED, fingerprint, read_index, safe_relative


def normalize_root(value):
    if not isinstance(value, str) or not value:
        raise ValueError("An explicit root is required")
    if value.startswith("obs://"):
        obs_parts(value)
        return value.rstrip("/")
    return Path(value).resolve().as_posix()


def validate_recipe(recipe):
    schema = recipe.get("schema")
    if schema not in ("fvtr-wai-repair-v1", "fvtr-wai-audit-recipe-v1"):
        raise ValueError("Expected a pinned WAI repair or content-audit recipe")
    if schema == "fvtr-wai-audit-recipe-v1" and (
        not isinstance(recipe.get("input_revision"), str)
        or not recipe["input_revision"].strip()
    ):
        raise ValueError("Audit recipes require a nonempty input_revision")
    sha = recipe.get("sequence_sha256", "")
    if (
        not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
    ):
        raise ValueError("Pin the sequence index SHA256")
    return normalize_root(recipe["target"])


def validate_report_roots(target, roots, local=None):
    roots = [normalize_root(root) for root in roots]
    if len(roots) != 2 or len(set(roots)) != 2:
        raise ValueError("Exactly two distinct report destinations are required")
    paths = [normalize_root(target), *roots]
    if local is not None:
        paths.append(normalize_root(local))
    # No root may contain another: temporary/report writes cannot touch inputs,
    # and a local staging directory is not an independent report destination.
    for i, left in enumerate(paths):
        for right in paths[i + 1 :]:
            if (
                left == right
                or left.startswith(right + "/")
                or right.startswith(left + "/")
            ):
                raise ValueError(
                    "Dataset, report roots and local scratch must be disjoint"
                )
    return roots


def build_audit_context(
    recipe, storage, *, scenes=None, max_scenes=None, chunk_frames=32
):
    target = validate_recipe(recipe)
    contract = audit_contract(recipe, target, chunk_frames=chunk_frames)
    names = read_index(storage, target, recipe["sequence_sha256"])
    return contract, select_scenes(names, scenes, max_scenes)


def audit_contract(recipe, target, policy=None, chunk_frames=32):
    if not 1 <= chunk_frames <= 128:
        raise ValueError("chunk_frames must be 1..128")
    return dict(
        schema="fvtr-wai-content-audit-v1",
        recipe_sha256=fingerprint(recipe),
        target=target,
        sequence_sha256=recipe["sequence_sha256"],
        policy=dict(POLICY if policy is None else policy),
        chunk_frames=chunk_frames,
    )


def select_scenes(names, scenes=None, max_scenes=None):
    if scenes is not None:
        if len(set(scenes)) != len(scenes) or not set(scenes) <= set(names):
            raise ValueError("Selected scenes must be unique and in the pinned index")
        names = sorted(scenes)
    if max_scenes is not None:
        if max_scenes < 1:
            raise ValueError("max_scenes must be positive")
        count = min(max_scenes, len(names))
        if count == 1:
            return [names[len(names) // 2]]
        # Deterministic whole-index spread; a small pilot should not cover only 1K.
        names = [names[i * (len(names) - 1) // (count - 1)] for i in range(count)]
    return names


def select_shard(names, nodes, node_rank):
    if nodes < 1 or not 0 <= node_rank < nodes:
        raise ValueError("Require nodes>=1 and 0<=node_rank<nodes")
    return names[node_rank::nodes]


def _metadata(meta, scene):
    if (
        not isinstance(meta, dict)
        or meta.get("scene_name") != scene
        or str(meta.get("dataset_name", "")).lower() != "dl3dv"
    ):
        raise ValueError("Scene metadata identity does not match the DL3DV index")
    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Empty or missing frames")
    names = []
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Frame must be an object")
        names.append(safe_relative(frame.get("frame_name"), single=True))
    if len(set(names)) != len(names):
        raise ValueError("Duplicate frame identities")
    fields = set()

    def visit(value):
        if not isinstance(value, dict):
            raise ValueError("Invalid frame_modalities schema")
        for child in value.values():
            if not isinstance(child, dict):
                raise ValueError("Invalid frame modality declaration")
            if "frame_key" in child:
                fields.add(child["frame_key"])
            else:
                visit(child)

    visit(meta.get("frame_modalities", {}))
    return frames, sorted(set(REQUIRED) - fields)


def _counts(rows):
    categories = Counter()
    for row in rows:
        categories.update({reason["category"] for reason in row["reasons"]})
    return dict(Counter(row["status"] for row in rows)), dict(categories)


def scale_diagnostics(rows, ratio_limits):
    medians = [
        row["positive_depth_median"]
        for row in rows
        if row["positive_depth_median"] is not None
    ]
    center = statistics.median(medians) if medians else None
    suspicious = []
    for row in rows:
        value = row["positive_depth_median"]
        ratio = value / center if center is not None and value is not None else None
        row["relative_to_scene_median"] = ratio
        row["suspicious_scale"] = ratio is not None and (
            ratio < ratio_limits[0] or ratio > ratio_limits[1]
        )
        if row["suspicious_scale"]:
            suspicious.append(dict(row))
    return dict(
        median_of_positive_frame_medians=center,
        ratio_limits=ratio_limits,
        suspicious_frames=suspicious,
        frames=rows,
        heuristic_only=True,
        changes_rejection_status=False,
    )


def audit_scene(
    storage, reports, target, scene, *, checker=audit_frame, stop_event=None
):
    """Commit at most chunk_frames newly decoded frames before each checkpoint.

    On restart every chunk is read with SHA validation. Completed rows are reused;
    retryable I/O rows are decoded again. Metadata changes invalidate old receipts.
    """

    def check_cancelled():
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Audit cancelled after another scene failed")

    check_cancelled()
    safe_relative(scene, single=True)
    scene_root = join(target, scene)
    report = dict(
        scene_id=scene,
        frames=0,
        terminal_frames=0,
        statuses={},
        category_counts={},
        complete=False,
        training_ready=False,
    )
    try:
        raw = storage.read_bytes(join(scene_root, "scene_meta.json"), 32 * 1024**2)
    except Exception as error:
        report.update(
            status="io_error", error=str(error), category_counts={"io_error": 1}
        )
        return report
    meta_sha = hashlib.sha256(raw).hexdigest()
    report["metadata_sha256"] = meta_sha
    prefix = f"scenes/{scene}/{meta_sha}"
    try:
        meta = json.loads(raw)
        frames, missing = _metadata(meta, scene)
    except (ValueError, TypeError, KeyError) as error:
        report.update(
            status="rejected",
            complete=True,
            error=str(error),
            category_counts={"invalid_schema": 1},
            chunks=[],
        )
        report["summary_path"] = f"{prefix}/summary.json"
        report["summary_object"] = reports.write(report["summary_path"], report)
        return report
    report["frames"] = len(frames)
    report.update(chunks=[], chunk_objects=[], reused_frames=0, examined_frames=0)
    totals, categories = Counter(), Counter()
    scale_rows = []
    chunk_size = reports.contract["chunk_frames"]
    for start in range(0, len(frames), chunk_size):
        check_cancelled()
        stop = min(start + chunk_size, len(frames))
        identity = dict(
            scene_id=scene, metadata_sha256=meta_sha, start=start, stop=stop
        )
        path = f"{prefix}/chunks/{start:08d}.json"
        cached = reports.read(path, identity)
        previous = cached["frames"] if cached else []
        if cached and (
            not isinstance(previous, list)
            or len(previous) != stop - start
            or any(
                row.get("frame_name") != frames[i]["frame_name"]
                or row.get("frame_index") != i
                or row.get("scene_id") != scene
                for i, row in enumerate(previous, start)
            )
        ):
            raise ValueError("Cached audit chunk frame identities differ")
        rows, changed, interrupted = [], cached is None, False
        for index in range(start, stop):
            check_cancelled()
            old = previous[index - start] if cached else None
            if (
                old
                and old.get("terminal") is True
                and old.get("status") in ("content_candidate", "rejected")
            ):
                rows.append(old)
                report["reused_frames"] += 1
                continue
            changed = True
            if interrupted:
                row = dict(
                    scene_id=scene,
                    frame_name=frames[index]["frame_name"],
                    frame_index=index,
                    status="pending",
                    terminal=False,
                    training_ready=False,
                    alignment_verified=False,
                    reasons=[dict(category="not_attempted_after_io")],
                )
            elif missing:
                row = dict(
                    scene_id=scene,
                    frame_name=frames[index]["frame_name"],
                    frame_index=index,
                    status="rejected",
                    terminal=True,
                    training_ready=False,
                    alignment_verified=False,
                    reasons=[dict(category="missing_labels", declared_fields=missing)],
                )
            else:
                row = checker(
                    storage,
                    scene_root,
                    scene,
                    frames[index],
                    index,
                    scene_meta=meta,
                    policy=reports.contract["policy"],
                )
            rows.append(row)
            interrupted = interrupted or row["status"] == "io_error"
        terminal = sum(row["terminal"] for row in rows)
        statuses, reasons = _counts(rows)
        chunk = dict(
            identity,
            frames=rows,
            terminal_frames=terminal,
            complete=terminal == len(rows),
            statuses=statuses,
            category_counts=reasons,
            training_ready=False,
        )
        pointer = (
            reports.write(path, chunk) if changed else reports.republish(path, cached)
        )
        totals.update(statuses)
        categories.update(reasons)
        report["terminal_frames"] += terminal
        report["examined_frames"] += sum(row["status"] != "pending" for row in rows)
        report["chunks"].append(path)
        report["chunk_objects"].append(dict(pointer, relative=path))
        for row in rows:
            quantiles = (
                row.get("modalities", {})
                .get("mvsanywhere_depth", {})
                .get("statistics", {})
                .get("positive_quantiles")
            )
            scale_rows.append(
                dict(
                    frame_name=row["frame_name"],
                    frame_index=row["frame_index"],
                    positive_depth_median=quantiles["p50"] if quantiles else None,
                )
            )
        if interrupted:
            break
    report["remaining_not_audited"] = len(frames) - report["examined_frames"]
    # Never commit complete against metadata that changed while payloads decoded.
    try:
        current = storage.read_bytes(join(scene_root, "scene_meta.json"), 32 * 1024**2)
    except Exception as error:
        report.update(status="io_error", error=str(error))
        categories.update({"io_error": 1})
    else:
        if hashlib.sha256(current).hexdigest() != meta_sha:
            report.update(
                status="metadata_changed", error="Metadata changed during content audit"
            )
            categories.update({"metadata_changed": 1})
        else:
            report["complete"] = report["terminal_frames"] == len(frames)
            report["status"] = (
                "io_error"
                if not report["complete"]
                else ("rejected" if totals["rejected"] else "content_candidate")
            )
    report.update(
        statuses=dict(totals),
        category_counts=dict(categories),
        summary_path=f"{prefix}/summary.json",
    )
    scales = scale_diagnostics(
        scale_rows, reports.contract["policy"]["suspicious_scene_median_ratio"]
    )
    scale_pointer = reports.write(
        f"{prefix}/scale_diagnostics.json",
        dict(scales, scene_id=scene, metadata_sha256=meta_sha),
    )
    report["scale_diagnostics"] = dict(
        median_of_positive_frame_medians=scales["median_of_positive_frame_medians"],
        suspicious_frames=scales["suspicious_frames"],
        heuristic_only=True,
        changes_rejection_status=False,
        object=scale_pointer,
    )
    report["summary_object"] = reports.write(report["summary_path"], report)
    return report
