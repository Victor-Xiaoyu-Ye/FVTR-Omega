"""Stage an already published native16 decision without redoing its preparation.

The ready marker pins the complete bundle produced by the full audit transaction.
We verify that immutable payload and its parent, policy, coverage and evidence
closure. This is reuse of the published audit, not another camera/beam/pixel audit.
An absent ready permits the ordinary partial builder; an invalid one never does.
"""

import re
import time
from pathlib import Path
from types import SimpleNamespace

from fvtr.data.materialized_windows import validate_materialized_windows
from fvtr.data.scannet_windows import SIXTEEN_POLICY, fixed_anchors

from . import dataset_preparation as shared
from . import main16_recovery as recovery
from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies, read_bundle
from .experiment import fingerprint, read_optional_json, validate_ready
from .scannet_multiframe import (
    GEOMETRY_EDGES_PER_CHUNK,
    MANIFEST,
    SIXTEEN_GEOMETRY,
    exclusion_reason,
    geometry_chunk_paths,
    read_json,
    sixteen_counts,
    window_files,
)
from .scannet_prepared_validation import PreparedRecords, VerifiedSemanticCache
from .storage import Storage, join

FILES = (
    MANIFEST,
    *window_files(16).values(),
    "audit/multiframe.json",
    "source/recipe.json",
)


def _ready(storage, roots, local):
    # Do not use resolve_ready here: a bad second marker must not be hidden by
    # a good first one. Only a missing mirror can be repaired by the leader.
    copies = [read_optional_json(storage, root, "ready.json") for root in roots]
    found = [row for row in copies if row is not None]
    if not found:
        return None
    for row in found:
        validate_ready(row, row.get("recipe_sha256"))
        if not re.fullmatch(r"[0-9a-f]{64}", row.get("recipe_sha256", "")):
            raise ValueError("Sealed native16 ready has an invalid recipe SHA256")
    if any(row != found[0] for row in found[1:]):
        raise ValueError("Sealed native16 ready mirrors disagree")
    marker = Path(local) / "input_ready.json"
    if marker.exists() and read_json(marker) != found[0]:
        raise ValueError("Sealed native16 local ready differs; use a new input cache")
    return found[0]


def _quarantine(local, recipe, row, parent_desc, referenced):
    """Check sealed negative evidence; the old exact plan was accepted at publish.

    Historical quarantine bundles contain the parent record and failed chunk,
    not the full rejected window list. Do not reconstruct that beam search here.
    """
    name, digest = row["scene_id"], fingerprint(recipe)
    if (
        recipe["schema"] != recovery.SCHEMA
        or name in recipe["selected_evaluation_scenes"]
    ):
        raise ValueError("Sealed native16 cannot quarantine this scene")
    descriptor = row["quarantine"]
    path, record_path = (
        f"audit/quarantine/{name}.json",
        f"audit/quarantine-records/{name}.json",
    )
    referenced.update((path, record_path))
    if (
        descriptor["path"] != path
        or descriptor["receipt_path"] != f"quarantine-cache/{digest}/{name}.json"
    ):
        raise ValueError("Sealed native16 quarantine path differs")
    if sha256(local / record_path) != parent_desc["record_sha256"]:
        raise ValueError("Sealed native16 quarantine parent SHA256 differs")
    record, payload = read_json(local / record_path), read_json(local / path)
    shared._checked(payload, {"recipe_sha256": digest, "scene_id": name})
    details, coverage = payload["geometry_failure"], payload["coverage"]
    source_hashes = {digest, fingerprint(recovery.legacy_recipe(recipe))}
    if (
        payload["content_sha256"] != descriptor["content_sha256"]
        or payload["reason"] != recovery.EXCLUSION
        or payload["source_diagnostic_sha256"] != fingerprint(details)
        or payload["source_record_sha256"] != parent_desc["record_sha256"]
        or coverage != descriptor["coverage"]
        or details["recipe_sha256"] not in source_hashes
        or details["source_record_sha256"] != parent_desc["record_sha256"]
        or details["scene_id"] != name
        or details["protocol"] != recipe["pair_geometry"]
        or details["scope"] != recipe["geometry_scope"]
        or details["status"] != "failed_geometry"
        or row["anchors"]
        or row["geometry"]
        or row["geometry_chunks"]
        or row["audited_edge_count"]
        or row["window_frame_count"]
    ):
        raise ValueError("Sealed native16 quarantine evidence differs")
    size, number = recipe["geometry_edges_per_chunk"], details["chunk_index"]
    total, count = coverage["candidate_edges"], len(details["geometry"])
    if (
        type(number) is not int
        or number < 0
        or coverage["candidate_windows"] <= 0
        or not number * size < total
        or count != min(size, total - number * size)
        or coverage["evidence_edges"] != count
        or coverage["other_edges_not_verified_by_this_failure_receipt"] != total - count
    ):
        raise ValueError("Sealed native16 quarantine coverage differs")
    failed, seen = [], set()
    pairs = {tuple(p) for p in record["training_pairs"]}
    for edge in details["geometry"]:
        frames, directions = edge["frame_ids"], edge["directions"]
        if (
            tuple(frames) not in pairs
            or tuple(frames) in seen
            or [(d["source"], d["target"]) for d in directions] != [(0, 1), (1, 0)]
        ):
            raise ValueError("Sealed native16 quarantine edge identity differs")
        seen.add(tuple(frames))
        for direction in directions:
            for end in ("source", "target"):
                frame = frames[direction[end]]
                if (
                    direction[f"{end}_frame_id"] != frame
                    or direction[f"{end}_ordinal"] != record["source_indices"][frame]
                ):
                    raise ValueError(
                        "Sealed native16 quarantine frame identity differs"
                    )
            recovery.validate_direction(direction, recipe["pair_geometry"])
        if any(not d["passed"] for d in directions):
            failed.append(frames)
    if not failed or coverage["failed_edges"] != failed:
        raise ValueError("Sealed native16 quarantine has no matching failed edges")


def _validate(
    local, source, recipe, geometry_recovery, evaluation_scenes, windows_per_scene
):
    local, source = Path(local), Path(source)
    parent = read_json(source / MANIFEST)
    parent_descriptors = {row["id"]: row for row in parent["scenes"]}
    manifest, audit = (
        read_json(local / MANIFEST),
        read_json(local / "audit/multiframe.json"),
    )
    rows = {row["scene_id"]: row for row in audit["scenes"]}
    if len(rows) != len(audit["scenes"]) or set(rows) != set(parent_descriptors):
        raise ValueError("Sealed native16 audit scene coverage differs")
    candidates = sorted(
        name
        for name, row in rows.items()
        if row["split"] == "val"
        and (
            row["quarantine"]["coverage"]["candidate_windows"]
            if row["exclusion"] == recovery.EXCLUSION
            else row["window_count"]
        )
        >= windows_per_scene
    )
    selected = sorted(candidates, key=lambda n: fingerprint(["scannetpp_eval_v1", n]))[
        :evaluation_scenes
    ]
    expected = {
        "schema": "fvtr-scannetpp-multiframe-recipe-v4",
        "window_policy": SIXTEEN_POLICY,
        "parent_manifest_sha256": sha256(source / MANIFEST),
        "parent_bundle_sha256": sha256(source / "bundle.json"),
        "scene_ids": list(parent_descriptors),
        "evaluation_scenes": evaluation_scenes,
        "windows_per_scene": windows_per_scene,
        "min_eligible_scene_fraction": 0.8,
        "pair_geometry": dict(SIXTEEN_GEOMETRY),
        "geometry_scope": "all_training_and_validation_window_edges",
        "geometry_edges_per_chunk": GEOMETRY_EDGES_PER_CHUNK,
        "selected_evaluation_scenes": selected,
        "evaluation_pool_sha256": fingerprint(candidates),
    }
    if geometry_recovery:
        expected = recovery.enable_recipe(expected)
    if recipe != expected or read_json(local / "source/recipe.json") != recipe:
        raise ValueError("Sealed native16 parent/policy/recovery recipe differs")
    digest = fingerprint(recipe)
    descriptors = {row["id"]: row for row in manifest["scenes"]}
    if (
        len(descriptors) != len(manifest["scenes"])
        or manifest
        != dict(
            parent,
            scenes=manifest["scenes"],
            window_policy=SIXTEEN_POLICY,
            parent_manifest_sha256=recipe["parent_manifest_sha256"],
        )
        or list(descriptors)
        != [name for name in parent_descriptors if rows[name]["window_count"]]
    ):
        raise ValueError("Sealed native16 manifest identity/order differs")
    coverage = sixteen_counts(audit["scenes"])
    exclusions = [
        {k: row[k] for k in ("scene_id", "split", "exclusion")}
        for row in audit["scenes"]
        if row["exclusion"] is not None
    ]
    if (
        audit["recipe_sha256"] != digest
        or audit["parent_manifest_sha256"] != expected["parent_manifest_sha256"]
        or audit["coverage"] != coverage
        or audit["geometry_scope"] != recipe["geometry_scope"]
        or audit["exclusions"] != exclusions
        or audit["selected_evaluation_scenes"] != selected
        or len(selected) != evaluation_scenes
        or any(c["fraction"] < 0.8 for c in coverage.values())
    ):
        raise ValueError("Sealed native16 audit protocol/coverage differs")
    referenced = set(FILES)
    started = time.monotonic()
    for index, (name, parent_desc) in enumerate(parent_descriptors.items(), 1):
        row = rows[name]
        shared._checked(row, {"recipe_sha256": digest, "scene_id": name})
        if (
            row["split"] != parent_desc["split"]
            or row["source_record_sha256"] != parent_desc["record_sha256"]
            or row["parent_frame_count"] != len(parent_desc["frames"])
        ):
            raise ValueError("Sealed native16 audit parent record identity differs")
        if row["exclusion"] == recovery.EXCLUSION:
            _quarantine(local, recipe, row, parent_desc, referenced)
        elif row["exclusion"] != (
            None if row["window_count"] else exclusion_reason(16)
        ):
            raise ValueError("Sealed native16 exclusion reason differs")
        if not row["window_count"]:
            if (
                name in descriptors
                or row["anchors"]
                or row["geometry"]
                or row["geometry_chunks"]
                or row["audited_edge_count"]
                or row["window_frame_count"]
            ):
                raise ValueError("Sealed native16 excluded scene retains training data")
            continue
        desc = descriptors[name]
        if {
            k: v for k, v in desc.items() if k not in ("record_sha256", "record_bytes")
        } != {
            k: v
            for k, v in parent_desc.items()
            if k not in ("record_sha256", "record_bytes")
        }:
            raise ValueError("Sealed native16 record descriptor differs from parent")
        original, actual = (
            PreparedRecords.read(source, parent_desc),
            PreparedRecords.read(local, desc),
        )
        windows = validate_materialized_windows(actual, SIXTEEN_POLICY)
        if (
            actual != dict(original, training_windows=windows)
            or row["window_count"] != len(windows)
            or row["window_frame_count"] != len({f for w in windows for f in w})
            or row["geometry"]
        ):
            raise ValueError("Sealed native16 record/window counts differ")
        anchors = fixed_anchors(windows, windows_per_scene) if name in selected else []
        if row["anchors"] != anchors:
            raise ValueError("Sealed native16 fixed anchors differ")
        referenced.add(f"manifests/{desc['record_path']}")
        size, edges = recipe["geometry_edges_per_chunk"], row["audited_edge_count"]
        if edges <= 0 or len(row["geometry_chunks"]) != (edges + size - 1) // size:
            raise ValueError("Sealed native16 geometry audit is incomplete")
        for number, chunk in enumerate(row["geometry_chunks"]):
            relative, path = geometry_chunk_paths(recipe, name, number)
            if (
                chunk["path"] != path
                or chunk["receipt_path"] != relative
                or chunk["edge_count"] != min(size, edges - number * size)
                or not re.fullmatch(r"[0-9a-f]{64}", chunk["content_sha256"])
            ):
                raise ValueError("Sealed native16 geometry chunk descriptor differs")
            referenced.add(path)
        if index == 1 or index % 50 == 0 or index == len(rows):
            print(
                f"Sealed native16 records verified {index}/{len(rows)}; elapsed_seconds={time.monotonic() - started:.1f}; no beam/camera/pixel audit",
                flush=True,
            )
    bundle = read_bundle(local / "bundle.json", FILES, "fvtr-experiment-v1")
    if {item["path"] for item in bundle["files"]} != referenced:
        raise ValueError("Sealed native16 audit evidence/bundle closure differs")
    for views, filename in window_files(16).items():
        payload = read_json(local / filename)
        if (
            payload["windows"]
            != [
                {"scene_id": n, "frame_ids": w[:views]}
                for n in selected
                for w in rows[n]["anchors"]
            ]
            or payload["views"] != views
            or payload["manifest_sha256"] != sha256(local / MANIFEST)
            or payload["selected_scene_ids"] != selected
            or payload["eligible_pool_sha256"] != recipe["evaluation_pool_sha256"]
            or payload["window_policy"] != SIXTEEN_POLICY
            or payload["verification"]
            != {
                "frame_payload_sha256_checked": True,
                "cross_view_directions": "audited_graph_bidirectional",
                "geometry_protocol": recipe["pair_geometry"],
                "source_frame_audit_reused": True,
                "reference_first": True,
                "normalized_geometry_checked": False,
            }
        ):
            raise ValueError("Sealed native16 nested fixed windows differ")


def stage_sealed_inputs(
    roots,
    local,
    source,
    *,
    views=16,
    geometry_recovery=False,
    evaluation_scenes=12,
    windows_per_scene=4,
    nodes=1,
    node_rank=0,
    attempt_id="",
    workers=4,
    timeout=21600,
    backend="auto",
    interval=10,
    storage=None,
):
    """Return the complete ready, or None only when both published markers lack it."""
    if views != 16 or len(roots) != 2 or len({str(r).rstrip("/") for r in roots}) != 2:
        raise ValueError(
            "Sealed native16 reuse requires sixteen views and two distinct roots"
        )
    storage = storage or Storage(backend, serialize_mox=True)
    local = Path(local)
    ready = _ready(storage, roots, local)
    if ready is None:
        print(
            f"No sealed native16 ready: node={node_rank}; continuing partial preparation",
            flush=True,
        )
        return None
    started = time.monotonic()
    print(
        f"Reusing sealed native16 snapshot: node={node_rank}, bundle={ready['bundle_sha256']}; no window planning or source audit",
        flush=True,
    )
    prepare_dependencies(
        local,
        [join(r, ready["snapshot"]) for r in roots],
        backend,
        required=FILES,
        schema="fvtr-experiment-v1",
        bundle_sha256=ready["bundle_sha256"],
    )
    recipe = read_json(local / "source/recipe.json")
    validate_ready(ready, fingerprint(recipe))
    validate = VerifiedSemanticCache(
        lambda path, contract: _validate(
            path,
            source,
            contract,
            geometry_recovery,
            evaluation_scenes,
            windows_per_scene,
        ),
        FILES,
    )
    validate(local, recipe)

    def no_rebuild(*args, **kwargs):
        raise FileNotFoundError("Sealed native16 ready disappeared during reuse")

    operations = SimpleNamespace(
        files=FILES,
        validate_payload=validate,
        read_source_index=no_rebuild,
        publish_snapshot=lambda st, rs, loc, rec: shared.publish_snapshot(
            st, rs, loc, rec, FILES, validate, reuse_existing=True
        ),
        stage_snapshot=lambda st, rs, loc, rec, mark, be: shared.stage_snapshot(
            st, rs, loc, rec, mark, be, FILES, validate
        ),
    )
    result = shared.prepare_inputs(
        roots,
        local,
        operations,
        recipe,
        nodes=nodes,
        node_rank=node_rank,
        attempt_id=attempt_id,
        workers=workers,
        timeout=timeout,
        backend=backend,
        interval=interval,
        storage=storage,
    )
    elapsed = time.monotonic() - started
    atomic_json(
        local / "sealed_reuse_receipt.json",
        {
            "schema": "fvtr-scannetpp-sealed-reuse-v1",
            "ready": result,
            "node_rank": node_rank,
            "roots": list(map(str, roots)),
            "views": 16,
            "source_audit_rerun": False,
            "window_selection_rerun": False,
            "validation": "sealed_publication_parent_policy_audit_closure_and_full_payload_sha256",
            "elapsed_seconds": elapsed,
        },
    )
    print(
        f"Sealed native16 snapshot verified at both destinations: node={node_rank}, elapsed_seconds={elapsed:.1f}",
        flush=True,
    )
    return result
