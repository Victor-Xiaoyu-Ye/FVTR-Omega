"""Reuse sealed frame audits; build and verify a new native four-view snapshot."""

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from fvtr.data.scannet_windows import (
    POLICY,
    EIGHT_POLICY,
    fixed_anchors,
    windows_for_policy,
    geometry_directions,
)
from fvtr.data.scannetpp import ScanNetPPOnline, load_frame

from . import dataset_preparation as shared
from . import scannet_experiment as parent
from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies, read_bundle, verify_local
from .experiment import fingerprint, resolve_ready
from .scannet_records import write_four_view_record
from .storage import Storage, join
from .visibility_geometry import (
    PROTOCOL,
    WindowGeometryError,
    measure_pair,
    validate_result,
)

PARENT_MANIFEST_SHA = "bf1f6ef8cf74e46532a9661495202a784fcb76224786ed6ae1e71dde5247d668"
MANIFEST = "manifests/scannetpp.json"
WINDOWS = {v: f"manifests/scannetpp_eval_{v}v.json" for v in (4, 2, 1)}
FILES = (MANIFEST, *WINDOWS.values(), "audit/multiframe.json", "source/recipe.json")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_parent(local, roots, backend="auto"):
    """Only an already published v11 snapshot; never rebuild its source audit."""
    local = Path(local)
    try:
        verify_local(
            local,
            read_bundle(local / "bundle.json", parent.FILES, "fvtr-experiment-v1"),
        )
    except (OSError, ValueError):
        ready = resolve_ready(
            Storage(backend), roots, fingerprint(parent.make_recipe())
        )
        if ready is None:
            raise FileNotFoundError("Published ScanNet++ parent snapshot is required")
        prepare_dependencies(
            local,
            [join(root, ready["snapshot"]) for root in roots],
            backend,
            required=parent.FILES,
            schema="fvtr-experiment-v1",
            bundle_sha256=ready["bundle_sha256"],
        )
    if sha256(local / MANIFEST) != PARENT_MANIFEST_SHA:
        raise ValueError("ScanNet++ parent manifest differs from v13")
    parent.validate_payload(local, parent.make_recipe())
    return local


class WindowBuilder:
    """Dataset callbacks for the shared multi-node transaction protocol."""

    def __init__(
        self, source, storage, roots, evaluation_scenes=12, windows_per_scene=4, views=4
    ):
        if views not in (4, 8):
            raise ValueError("Only four/eight-view snapshots are supported")
        self.views = views
        self.policy = EIGHT_POLICY if views == 8 else POLICY
        self.window_files = {
            v: f"manifests/scannetpp_eval_{v}v.json"
            for v in ((8, 4, 2, 1) if views == 8 else (4, 2, 1))
        }
        self.files = (
            MANIFEST,
            *self.window_files.values(),
            "audit/multiframe.json",
            "source/recipe.json",
        )
        self.source, self.storage, self.roots = Path(source), storage, roots
        self.manifest = read_json(self.source / MANIFEST)
        self.descriptors = {s["id"]: s for s in self.manifest["scenes"]}
        self.recipe = {
            "schema": "fvtr-scannetpp-multiframe-recipe-v3"
            if views == 8
            else "fvtr-scannetpp-multiframe-recipe-v2",
            "window_policy": self.policy,
            "parent_manifest_sha256": sha256(self.source / MANIFEST),
            "parent_bundle_sha256": sha256(self.source / "bundle.json"),
            "scene_ids": list(self.descriptors),
            "evaluation_scenes": evaluation_scenes,
            "windows_per_scene": windows_per_scene,
            "min_eligible_scene_fraction": 0.8,
            "pair_geometry": dict(PROTOCOL),
        }
        self.windows = {
            name: windows_for_policy(self.record(name), self.policy)
            for name in self.descriptors
        }
        candidates = [
            name
            for name, desc in self.descriptors.items()
            if desc["split"] == "val" and len(self.windows[name]) >= windows_per_scene
        ]
        self.selected = sorted(
            candidates, key=lambda n: fingerprint(["scannetpp_eval_v1", n])
        )[:evaluation_scenes]
        self.recipe["selected_evaluation_scenes"] = self.selected
        self.recipe["evaluation_pool_sha256"] = fingerprint(sorted(candidates))

    def record(self, name):
        desc = self.descriptors[name]
        path = self.source / "manifests" / desc["record_path"]
        if (
            path.stat().st_size != desc["record_bytes"]
            or sha256(path) != desc["record_sha256"]
        ):
            raise ValueError(f"Parent record differs: {name}")
        return read_json(path)

    def audit_scene(self, name):
        recipe_hash = fingerprint(self.recipe)
        identity = {"recipe_sha256": recipe_hash, "scene_id": name}
        relative = f"window-cache/{recipe_hash}/{name}.json"
        local = self.local / relative
        cached = shared._read_mirrors(
            self.storage,
            self.roots,
            relative,
            identity,
            local,
            repair=True,
            immutable=True,
        )
        if cached is not None:
            return {"scene_id": name, "receipt_path": relative, "cache_hit": True}
        windows = self.windows[name]
        anchors = (
            fixed_anchors(windows, self.recipe["windows_per_scene"])
            if name in self.selected
            else []
        )
        record = self.record(name)
        geometry = []
        # Bound live native arrays to one window per worker. Check all 12 directed edges.
        for window in anchors:
            frames = [
                load_frame(
                    self.storage,
                    self.manifest["roots"],
                    name,
                    record["frame_entries"][f],
                    record["payload_sha256"][f],
                )
                for f in window
            ]
            if any(f["native_valid_fraction"] < 0.1 for f in frames):
                raise ValueError(f"Pinned window lost native geometry: {name}/{window}")
            directions = [
                {
                    "source": i,
                    "target": j,
                    "source_frame_id": window[i],
                    "target_frame_id": window[j],
                    "source_ordinal": record["source_indices"][window[i]],
                    "target_ordinal": record["source_indices"][window[j]],
                    **measure_pair(frames[i], frames[j], self.recipe["pair_geometry"]),
                }
                for i, j in geometry_directions(record, window, self.policy)
            ]
            geometry.append({"frame_ids": window, "directions": directions})
        if any(not d["passed"] for w in geometry for d in w["directions"]):
            details = {
                "scene_id": name,
                "recipe_sha256": recipe_hash,
                "protocol": self.recipe["pair_geometry"],
                "geometry": geometry,
                "status": "failed_geometry",
                "source_record_sha256": self.descriptors[name]["record_sha256"],
            }
            # Keep every direction/window, including the evidence explaining a failure.
            shared._write_dual(
                self.storage,
                self.roots,
                self.local / f"window-diagnostics/{name}.json",
                f"window-diagnostics/{recipe_hash}/{name}.json",
                details,
            )
            raise WindowGeometryError(details)
        row = shared._seal(
            {
                "identity": identity,
                "scene_id": name,
                "split": record["split"],
                "window_count": len(windows),
                "anchors": anchors,
                "geometry": geometry,
                "exclusion": None
                if windows
                else (
                    "no_eight_view_connected_window"
                    if self.views == 8
                    else "no_four_view_clique"
                ),
            }
        )
        shared._write_dual(self.storage, self.roots, local, relative, row)
        return {"scene_id": name, "receipt_path": relative, "cache_hit": False}

    def audit_shard(self, storage, roots, local, recipe, node_rank, nodes, workers):
        self.local = Path(local)
        assigned = recipe["scene_ids"][node_rank::nodes]
        refs, failures = [], []
        started, cache_hits, computed = time.monotonic(), 0, 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(self.audit_scene, name): name for name in assigned}
            for future in as_completed(pending):
                name = pending[future]
                try:
                    ref = future.result()
                    reused = ref.pop("cache_hit")
                    cache_hits += int(reused)
                    computed += int(not reused)
                    refs.append(ref)
                    action = "cached" if reused else "prepared"
                except Exception as exc:  # noqa: BLE001 - publish every worker failure to peers.
                    action = "failed"
                    failures.append(
                        {
                            "scene_id": name,
                            "kind": "fatal_window_error",
                            "error": str(exc),
                            **(
                                {"diagnostics": exc.details}
                                if isinstance(exc, WindowGeometryError)
                                else {}
                            ),
                        }
                    )
                print(
                    f"{self.views}-view preparation node {node_rank}: {len(refs) + len(failures)}/{len(assigned)}; {name} [{action}]",
                    flush=True,
                )
        timing = {
            "cache_hits": cache_hits,
            "computed_scenes": computed,
            "elapsed_seconds": time.monotonic() - started,
        }
        print(
            json.dumps(
                {
                    "event": "four_view_preparation_summary",
                    "node_rank": node_rank,
                    "failed_scenes": len(failures),
                    **timing,
                }
            ),
            flush=True,
        )
        return {
            "node_rank": node_rank,
            "nodes": nodes,
            "scenes": sorted(refs, key=lambda r: r["scene_id"]),
            "failures": failures,
            **timing,
        }

    def merge_shards(self, recipe, reports):
        ids = []
        refs = []
        for rank, report in enumerate(reports):
            expected = sorted(recipe["scene_ids"][rank :: len(reports)])
            if (
                report["node_rank"] != rank
                or report["nodes"] != len(reports)
                or report["failures"]
                or [r["scene_id"] for r in report["scenes"]] != expected
            ):
                raise ValueError("Four-view shard coverage/topology differs")
            ids.extend(expected)
            refs.extend(report["scenes"])
        if len(set(ids)) != len(recipe["scene_ids"]):
            raise ValueError("Four-view shards duplicate or omit scenes")
        return sorted(refs, key=lambda r: r["scene_id"])

    def write_payload(self, local, recipe, index, refs):
        local = Path(local)
        rows, descriptors = [], []
        for ref in refs:
            name = ref["scene_id"]
            row = shared._read_mirrors(
                self.storage,
                self.roots,
                ref["receipt_path"],
                {"recipe_sha256": fingerprint(recipe), "scene_id": name},
                require_dual=True,
                immutable=True,
            )
            if row is None:
                raise ValueError(f"Four-view receipt missing: {name}")
            rows.append(row)
            if row["window_count"]:
                record = self.record(name)
                record["training_windows"] = self.windows[name]
                desc = copy.deepcopy(self.descriptors[name])
                path = local / "manifests" / desc["record_path"]
                desc.update(write_four_view_record(path, record))
                descriptors.append(desc)
        coverage = {}
        for split in ("train", "val"):
            original = sum(d["split"] == split for d in self.descriptors.values())
            accepted = sum(d["split"] == split for d in descriptors)
            coverage[split] = {
                "parent_scenes": original,
                "accepted_scenes": accepted,
                "fraction": accepted / max(1, original),
            }
        audit = {
            "recipe_sha256": fingerprint(recipe),
            "coverage": coverage,
            "scenes": rows,
            "selected_evaluation_scenes": self.selected,
            "parent_manifest_sha256": recipe["parent_manifest_sha256"],
        }
        atomic_json(local / "audit/multiframe.json", audit)
        if len(self.selected) != recipe["evaluation_scenes"] or any(
            v["fraction"] < recipe["min_eligible_scene_fraction"]
            for v in coverage.values()
        ):
            shared._write_dual(
                self.storage,
                self.roots,
                local / "quality_gate.json",
                f"quality-reports/{fingerprint(recipe)}/failed.json",
                audit,
            )
            raise ValueError(
                f"Four-view coverage insufficient; explicit exclusions saved: {coverage}"
            )
        manifest = dict(
            self.manifest,
            scenes=descriptors,
            window_policy=self.policy,
            parent_manifest_sha256=recipe["parent_manifest_sha256"],
        )
        atomic_json(local / MANIFEST, manifest)
        by_name = {r["scene_id"]: r for r in rows}
        template = read_json(self.source / parent.FILES[1])
        for views, filename in self.window_files.items():
            payload = dict(
                template,
                manifest_sha256=sha256(local / MANIFEST),
                views=views,
                selected_scene_ids=self.selected,
                eligible_pool_sha256=recipe["evaluation_pool_sha256"],
                window_policy=self.policy,
                windows=[
                    {"scene_id": n, "frame_ids": w[:views]}
                    for n in self.selected
                    for w in by_name[n]["anchors"]
                ],
                verification={
                    "frame_payload_sha256_checked": True,
                    "cross_view_directions": "audited_graph_bidirectional"
                    if self.views == 8
                    else "all_12",
                    "geometry_protocol": recipe["pair_geometry"],
                    "source_frame_audit_reused": True,
                    "reference_first": True,
                    "normalized_geometry_checked": False,
                },
            )
            atomic_json(local / filename, payload)
        atomic_json(local / "source/recipe.json", recipe)
        files = [*self.files, *(f"manifests/{d['record_path']}" for d in descriptors)]
        atomic_json(
            local / "bundle.json",
            {
                "schema": "fvtr-experiment-v1",
                "files": [
                    {"path": name, "sha256": sha256(local / name)} for name in files
                ],
            },
        )


def validate_payload(local, recipe):
    local = Path(local)
    policy = recipe.get("window_policy")
    views_count = 8 if policy == EIGHT_POLICY else 4
    expected_schema = (
        "fvtr-scannetpp-multiframe-recipe-v3"
        if views_count == 8
        else "fvtr-scannetpp-multiframe-recipe-v2"
    )
    window_files = {
        v: f"manifests/scannetpp_eval_{v}v.json"
        for v in ((8, 4, 2, 1) if views_count == 8 else (4, 2, 1))
    }
    if (
        recipe.get("schema") != expected_schema
        or policy not in (POLICY, EIGHT_POLICY)
        or recipe.get("pair_geometry") != PROTOCOL
    ):
        raise ValueError("Unsupported four-view visibility recipe")
    if read_json(local / "source/recipe.json") != recipe:
        raise ValueError("Four-view recipe differs")
    manifest = read_json(local / MANIFEST)
    audit = read_json(local / "audit/multiframe.json")
    if manifest.get("parent_manifest_sha256") != recipe[
        "parent_manifest_sha256"
    ] or audit["recipe_sha256"] != fingerprint(recipe):
        raise ValueError("Four-view parent/audit identity differs")
    rows = {r["scene_id"]: r for r in audit["scenes"]}
    if len(rows) != len(audit["scenes"]) or set(rows) != set(recipe["scene_ids"]):
        raise ValueError("Four-view audit coverage differs")
    descriptors = {s["id"]: s for s in manifest["scenes"]}
    for name, row in rows.items():
        shared._checked(row, {"recipe_sha256": fingerprint(recipe), "scene_id": name})
        if (name in descriptors) != (row["window_count"] > 0):
            raise ValueError("Four-view exclusions differ")
        if row["exclusion"] != (
            None
            if row["window_count"]
            else (
                "no_eight_view_connected_window"
                if views_count == 8
                else "no_four_view_clique"
            )
        ):
            raise ValueError("Four-view exclusion reason differs")
    coverage = {}
    for split in ("train", "val"):
        original = sum(row["split"] == split for row in rows.values())
        accepted = sum(desc["split"] == split for desc in descriptors.values())
        coverage[split] = {
            "parent_scenes": original,
            "accepted_scenes": accepted,
            "fraction": accepted / max(1, original),
        }
    if coverage != audit["coverage"]:
        raise ValueError("Four-view coverage statistics differ")
    if any(
        v["fraction"] < recipe["min_eligible_scene_fraction"]
        for v in audit["coverage"].values()
    ):
        raise ValueError("Four-view eligibility failed")
    options = {
        "manifest": local / MANIFEST,
        "window_policy": policy,
        "backend": "local",
        "resolution": manifest["data_transform"]["resolution"],
        "content_resolution": manifest["data_transform"]["content_resolution"],
    }
    for split in ("train", "val"):
        dataset = ScanNetPPOnline(split=split, views=views_count, **options)
        for desc in dataset.scenes:
            record = dataset._scene_record(desc)
            row = rows[desc["id"]]
            if (
                row["window_count"] != len(record["training_windows"])
                or row["split"] != split
            ):
                raise ValueError("Four-view audit/record differs")
            anchors = (
                fixed_anchors(record["training_windows"], recipe["windows_per_scene"])
                if desc["id"] in recipe["selected_evaluation_scenes"]
                else []
            )
            if row["anchors"] != anchors or len(row["geometry"]) != len(anchors):
                raise ValueError("Four-view fixed anchors differ")
            for ids, geometry in zip(anchors, row["geometry"]):
                directions = geometry["directions"]
                if geometry["frame_ids"] != ids or [
                    (d["source"], d["target"]) for d in directions
                ] != geometry_directions(record, ids, policy):
                    raise ValueError("Four-view directed geometry coverage differs")
                for d in directions:
                    for end in ("source", "target"):
                        frame_id = ids[d[end]]
                        if (
                            d.get(f"{end}_frame_id") != frame_id
                            or d.get(f"{end}_ordinal")
                            != record["source_indices"][frame_id]
                        ):
                            raise ValueError(
                                "Four-view directed frame identity differs"
                            )
                    validate_result(d, recipe["pair_geometry"])
    selected = recipe["selected_evaluation_scenes"]
    if len(selected) != recipe["evaluation_scenes"] or len(set(selected)) != len(
        selected
    ):
        raise ValueError("Four-view evaluation scene coverage differs")
    for views, filename in window_files.items():
        payload = read_json(local / filename)
        expected = [
            {"scene_id": n, "frame_ids": w[:views]}
            for n in selected
            for w in rows[n]["anchors"]
        ]
        if (
            payload["windows"] != expected
            or payload["views"] != views
            or len(expected)
            != recipe["evaluation_scenes"] * recipe["windows_per_scene"]
            or payload["manifest_sha256"] != sha256(local / MANIFEST)
            or payload.get("verification", {}).get("geometry_protocol")
            != recipe["pair_geometry"]
        ):
            raise ValueError("Four-view nested windows differ")
        ScanNetPPOnline(
            split="val", views=views, window_manifest=local / filename, **options
        )


def prepare_inputs(roots, local, source, **kwargs):
    backend = kwargs.get("backend", "auto")
    storage = kwargs.pop("storage", None) or Storage(backend, serialize_mox=True)
    builder = WindowBuilder(
        source,
        storage,
        roots,
        evaluation_scenes=kwargs.pop("evaluation_scenes", 12),
        windows_per_scene=kwargs.pop("windows_per_scene", 4),
        views=kwargs.pop("views", 4),
    )
    print(
        json.dumps(
            {
                "event": "four_view_audit_protocol",
                "recipe_sha256": fingerprint(builder.recipe),
                "schema": builder.recipe["schema"],
                "pair_geometry": builder.recipe["pair_geometry"],
            }
        ),
        flush=True,
    )
    recipe = builder.recipe
    operations = SimpleNamespace(
        files=builder.files,
        validate_payload=validate_payload,
        publish_snapshot=lambda s, r, l, p: shared.publish_snapshot(
            s, r, l, p, builder.files, validate_payload, reuse_existing=True
        ),
        stage_snapshot=lambda s, r, l, p, ready, b: shared.stage_snapshot(
            s, r, l, p, ready, b, builder.files, validate_payload
        ),
        read_source_index=lambda s, p: {
            "scenes": p["scene_ids"],
            "parent_manifest_sha256": p["parent_manifest_sha256"],
        },
        audit_shard=builder.audit_shard,
        merge_shards=builder.merge_shards,
        write_payload=builder.write_payload,
    )
    return shared.prepare_inputs(
        roots, local, operations, recipe, storage=storage, **kwargs
    )
