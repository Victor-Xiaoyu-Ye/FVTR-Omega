"""Reuse sealed frame audits; build and verify a new native four-view snapshot."""

import copy
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from fvtr.data.scannet_windows import (
    POLICY_VIEWS,
    fixed_anchors,
    geometry_directions,
    selected_edges,
    windows_for_policy,
)
from fvtr.data.scannetpp import ScanNetPPOnline, load_frame, load_geometry_frame

from . import dataset_preparation as shared
from . import main16_recovery as recovery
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
SIXTEEN_GEOMETRY = dict(PROTOCOL, directions="all_selected_window_edges_bidirectional")
GEOMETRY_EDGES_PER_CHUNK = 1024


def window_files(views):
    return {
        v: f"manifests/scannetpp_eval_{v}v.json" for v in (16, 8, 4, 2, 1) if v <= views
    }


def exclusion_reason(views):
    return {
        4: "no_four_view_clique",
        8: "no_eight_view_connected_window",
        16: "no_sixteen_view_connected_window",
    }[views]


def geometry_chunk_identity(recipe, name, number):
    return {
        "recipe_sha256": fingerprint(recipe),
        "scene_id": name,
        "chunk_index": number,
    }


def geometry_chunk_paths(recipe, name, number):
    suffix = f"{name}/{number:05d}.json"
    return f"geometry-cache/{fingerprint(recipe)}/{suffix}", f"audit/geometry/{suffix}"


def validate_geometry_chunk(chunk, recipe, record, number, edges):
    shared._checked(chunk, geometry_chunk_identity(recipe, record["id"], number))
    geometry = chunk["geometry"]
    if [row["frame_ids"] for row in geometry] != [list(e) for e in edges]:
        raise ValueError("Sixteen-view selected edge coverage differs")
    for edge, row in zip(edges, geometry):
        directions = row["directions"]
        if [(d["source"], d["target"]) for d in directions] != [(0, 1), (1, 0)]:
            raise ValueError("Sixteen-view bidirectional geometry coverage differs")
        for direction in directions:
            for end in ("source", "target"):
                frame_id = edge[direction[end]]
                if (
                    direction[f"{end}_frame_id"] != frame_id
                    or direction[f"{end}_ordinal"] != record["source_indices"][frame_id]
                ):
                    raise ValueError("Sixteen-view directed frame identity differs")
            validate_result(direction, recipe["pair_geometry"])
    if recipe.get("schema") == recovery.SCHEMA:
        recovery.validate_imported_chunk(chunk, recipe, record, number, edges)
    elif "recovery_provenance" in chunk:
        raise ValueError("Legacy geometry receipt contains recovery provenance")


def sixteen_counts(rows):
    counts = {}
    for split in ("train", "val"):
        parent_rows = [r for r in rows if r["split"] == split]
        accepted = [r for r in parent_rows if r["window_count"]]
        counts[split] = {
            "parent_scenes": len(parent_rows),
            "accepted_scenes": len(accepted),
            "excluded_scenes": len(parent_rows) - len(accepted),
            "fraction": len(accepted) / max(1, len(parent_rows)),
            "parent_frames": sum(r["parent_frame_count"] for r in parent_rows),
            "accepted_scene_frames": sum(r["parent_frame_count"] for r in accepted),
            "window_frames": sum(r["window_frame_count"] for r in accepted),
            "window_count": sum(r["window_count"] for r in accepted),
            "audited_edges": sum(r["audited_edge_count"] for r in accepted),
            "audited_directions": sum(r["audited_edge_count"] * 2 for r in accepted),
        }
    return counts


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
        self,
        source,
        storage,
        roots,
        evaluation_scenes=12,
        windows_per_scene=4,
        views=4,
        recovery_roots=None,
        recovery_local=None,
        prepared_windows=None,
    ):
        if views not in (4, 8, 16):
            raise ValueError("Only four/eight/sixteen-view snapshots are supported")
        self.views = views
        self.policy = {v: p for p, v in POLICY_VIEWS.items()}[views]
        self.window_files = window_files(views)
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
        if views == 16:
            self.recipe.update(
                schema="fvtr-scannetpp-multiframe-recipe-v4",
                pair_geometry=dict(SIXTEEN_GEOMETRY),
                geometry_scope="all_training_and_validation_window_edges",
                geometry_edges_per_chunk=GEOMETRY_EDGES_PER_CHUNK,
            )
        if prepared_windows is None:
            self.windows = {}
            started = time.monotonic()
            print(
                f"Window construction started: views={views}, scenes={len(self.descriptors)}",
                flush=True,
            )
            for number, name in enumerate(self.descriptors, 1):
                self.windows[name] = windows_for_policy(self.record(name), self.policy)
                if number == 1 or number % 25 == 0 or number == len(self.descriptors):
                    print(
                        f"Window construction: views={views}, {number}/{len(self.descriptors)}; latest={name}; elapsed_seconds={time.monotonic() - started:.1f}",
                        flush=True,
                    )
        else:
            if views != 16 or set(prepared_windows) != set(self.descriptors):
                raise ValueError("Prepared native16 window coverage differs")
            self.windows = prepared_windows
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
        self.recovery = None
        self.cancel_audit = threading.Event()
        if recovery_roots is not None:
            if views != 16 or set(map(str, roots)) & set(map(str, recovery_roots)):
                raise ValueError(
                    "Native16 recovery requires new roots and sixteen views"
                )
            self.recipe = recovery.enable_recipe(self.recipe)
            self.recovery = recovery.RecoverySource(
                storage, recovery_roots, recovery_local, self.recipe
            )
        elif recovery_local is not None:
            raise ValueError("Recovery local cache requires explicit source roots")

    def record(self, name):
        desc = self.descriptors[name]
        path = self.source / "manifests" / desc["record_path"]
        if (
            path.stat().st_size != desc["record_bytes"]
            or sha256(path) != desc["record_sha256"]
        ):
            raise ValueError(f"Parent record differs: {name}")
        return read_json(path)

    def audit_all_edges(self, name, record, windows):
        """Check every train/val graph edge once, with bounded native geometry RAM."""
        edges = selected_edges(record, windows)
        chunks, frames = [], OrderedDict()

        def frame(frame_id):
            if frame_id not in frames:
                # Original ordinal gap <=8; keep only nine depth/mask arrays.
                while len(frames) >= 9:
                    frames.popitem(last=False)
                value = load_geometry_frame(
                    self.storage,
                    self.manifest["roots"],
                    name,
                    record["frame_entries"][frame_id],
                    record["payload_sha256"][frame_id],
                )
                if value["native_valid_fraction"] < 0.1:
                    raise ValueError(
                        f"Pinned frame lost native geometry: {name}/{frame_id}"
                    )
                frames[frame_id] = value
            frames.move_to_end(frame_id)
            return frames[frame_id]

        size = self.recipe["geometry_edges_per_chunk"]
        for number, start in enumerate(range(0, len(edges), size)):
            if self.cancel_audit.is_set():
                raise RuntimeError("Native16 audit cancelled after a fatal peer scene")
            selected = edges[start : start + size]
            relative, path = geometry_chunk_paths(self.recipe, name, number)
            identity = geometry_chunk_identity(self.recipe, name, number)
            local = self.local / relative
            chunk = shared._read_mirrors(
                self.storage,
                self.roots,
                relative,
                identity,
                local,
                repair=True,
                immutable=True,
            )
            origin = "current_cache" if chunk is not None else "computed"
            if chunk is None and self.recovery is not None:
                chunk = self.recovery.chunk(name, record, number, selected, self.recipe)
                if chunk is not None:
                    origin = "legacy_cache"
                    shared._write_dual(self.storage, self.roots, local, relative, chunk)
            if chunk is None:
                geometry = []
                for first, second in selected:
                    if self.cancel_audit.is_set():
                        raise RuntimeError("Native16 audit cancelled after a fatal peer scene")
                    pair = [first, second]
                    loaded = [frame(first), frame(second)]
                    directions = [
                        {
                            "source": i,
                            "target": j,
                            "source_frame_id": pair[i],
                            "target_frame_id": pair[j],
                            "source_ordinal": record["source_indices"][pair[i]],
                            "target_ordinal": record["source_indices"][pair[j]],
                            **measure_pair(
                                loaded[i], loaded[j], self.recipe["pair_geometry"]
                            ),
                        }
                        for i, j in ((0, 1), (1, 0))
                    ]
                    geometry.append({"frame_ids": pair, "directions": directions})
                if any(not d["passed"] for row in geometry for d in row["directions"]):
                    details = {
                        "scene_id": name,
                        "recipe_sha256": fingerprint(self.recipe),
                        "protocol": self.recipe["pair_geometry"],
                        "geometry": geometry,
                        "status": "failed_geometry",
                        "chunk_index": number,
                        "scope": self.recipe["geometry_scope"],
                        "source_record_sha256": self.descriptors[name]["record_sha256"],
                    }
                    diagnostic = f"window-diagnostics/{fingerprint(self.recipe)}/{name}/{number:05d}.json"
                    shared._write_dual(
                        self.storage,
                        self.roots,
                        self.local / diagnostic,
                        diagnostic,
                        details,
                    )
                    raise WindowGeometryError(details)
                chunk = shared._seal({"identity": identity, "geometry": geometry})
                shared._write_dual(self.storage, self.roots, local, relative, chunk)
            validate_geometry_chunk(chunk, self.recipe, record, number, selected)
            chunks.append(
                {
                    "receipt_path": relative,
                    "path": path,
                    "content_sha256": chunk["content_sha256"],
                    "edge_count": len(selected),
                    **({"reused_legacy_receipt": "recovery_provenance" in chunk}
                       if self.recovery is not None else {}),
                }
            )
            print(
                f"16-view geometry {name}: {start + len(selected)}/{len(edges)} edges; "
                f"both directions verified; source={origin}",
                flush=True,
            )
        return edges, chunks

    def quarantine_scene(self, name, record, details):
        """Exclude only a proven geometric failure; fixed16 anchors remain strict."""
        if self.recovery is None or name in self.selected:
            raise WindowGeometryError(details)
        source_recipe = (
            self.recovery.recipe
            if details.get("recipe_sha256") == fingerprint(self.recovery.recipe)
            else self.recipe
        )
        evidence = recovery.validate_diagnostic(
            details, source_recipe, record,
            self.descriptors[name]["record_sha256"], self.windows[name],
        )
        identity = {"recipe_sha256": fingerprint(self.recipe), "scene_id": name}
        relative = f"quarantine-cache/{fingerprint(self.recipe)}/{name}.json"
        payload = shared._seal({
            "identity": identity, "reason": recovery.EXCLUSION,
            "source_diagnostic_sha256": fingerprint(details),
            "source_record_sha256": self.descriptors[name]["record_sha256"],
            "geometry_failure": details, "coverage": evidence,
        })
        shared._write_dual(self.storage, self.roots, self.local / relative, relative, payload)
        row = shared._seal({
            "identity": identity, "scene_id": name, "split": record["split"],
            "window_count": 0, "anchors": [], "geometry": [],
            "exclusion": recovery.EXCLUSION, "geometry_chunks": [],
            "audited_edge_count": 0, "parent_frame_count": len(record["frames"]),
            "window_frame_count": 0,
            "source_record_sha256": self.descriptors[name]["record_sha256"],
            "quarantine": {
                "receipt_path": relative, "path": f"audit/quarantine/{name}.json",
                "content_sha256": payload["content_sha256"],
                "coverage": evidence,
            },
        })
        receipt = f"window-cache/{fingerprint(self.recipe)}/{name}.json"
        shared._write_dual(self.storage, self.roots, self.local / receipt, receipt, row)
        print(json.dumps({"event": "sixteen_view_scene_quarantined", "scene_id": name,
                          "split": record["split"], "reason": recovery.EXCLUSION,
                          "diagnostic": relative, **evidence}), flush=True)
        return {"scene_id": name, "receipt_path": receipt, "cache_hit": False,
                "quarantined": True}

    def audit_scene(self, name):
        if self.cancel_audit.is_set():
            raise RuntimeError("Native16 audit cancelled after a fatal peer scene")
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
            return {"scene_id": name, "receipt_path": relative, "cache_hit": True,
                    **({"quarantined": True} if cached.get("exclusion") == recovery.EXCLUSION else {})}
        windows = self.windows[name]
        anchors = (
            fixed_anchors(windows, self.recipe["windows_per_scene"])
            if name in self.selected
            else []
        )
        record = self.record(name)
        if self.views == 16:
            if self.recovery is not None:
                details = self.recovery.failed_diagnostic(
                    name, record, self.descriptors[name]["record_sha256"], windows
                )
                if details is not None:
                    return self.quarantine_scene(name, record, details)
            try:
                edges, chunks = self.audit_all_edges(name, record, windows)
            except WindowGeometryError as exc:
                if self.recovery is None:
                    raise
                return self.quarantine_scene(name, record, exc.details)
            row = shared._seal(
                {
                    "identity": identity,
                    "scene_id": name,
                    "split": record["split"],
                    "window_count": len(windows),
                    "anchors": anchors,
                    "geometry": [],
                    "exclusion": None if windows else exclusion_reason(16),
                    "geometry_chunks": chunks,
                    "audited_edge_count": len(edges),
                    "parent_frame_count": len(record["frames"]),
                    "window_frame_count": len({f for w in windows for f in w}),
                    "source_record_sha256": self.descriptors[name]["record_sha256"],
                }
            )
            shared._write_dual(self.storage, self.roots, local, relative, row)
            return {"scene_id": name, "receipt_path": relative, "cache_hit": False,
                    **({"imported": bool(chunks) and all(c.get("reused_legacy_receipt") for c in chunks)}
                       if self.recovery is not None else {})}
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
        if self.recovery is not None:
            assigned = sorted(assigned, key=lambda n: (n not in recovery.PRIORITY_SCENES, n))
        refs, failures = [], []
        started, cache_hits, computed = time.monotonic(), 0, 0
        imported_scenes, quarantined_scenes = 0, 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(self.audit_scene, name): name for name in assigned}
            for future in as_completed(pending):
                name = pending[future]
                try:
                    ref = future.result()
                    reused = ref.pop("cache_hit")
                    quarantined = ref.pop("quarantined", False)
                    imported = ref.pop("imported", False)
                    imported_scenes += int(imported)
                    quarantined_scenes += int(quarantined)
                    cache_hits += int(reused)
                    computed += int(not reused and not imported and not quarantined)
                    refs.append(ref)
                    action = "quarantined" if quarantined else "cached" if reused else "imported" if imported else "prepared"
                except Exception as exc:  # noqa: BLE001 - publish every worker failure to peers.
                    action = "failed"
                    failures.append(
                        {
                            "scene_id": name,
                            "kind": "fatal_window_error",
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            **(
                                {"diagnostics": exc.details}
                                if isinstance(exc, WindowGeometryError)
                                else {}
                            ),
                        }
                    )
                    if self.recovery is not None:
                        self.cancel_audit.set()
                        for waiting in pending:
                            waiting.cancel()
                        if hasattr(self, "on_audit_failure"):
                            self.on_audit_failure(failures[-1])
                        print(json.dumps({"event": "sixteen_view_audit_failure",
                                          "scene_id": name, "error": str(exc),
                                          "details": str(self.local / "audit_failure.json")}), flush=True)
                        raise RuntimeError(
                            f"Native16 scene audit failed immediately: {name}: {exc}"
                        ) from exc
                print(
                    f"{self.views}-view preparation node {node_rank}: {len(refs) + len(failures)}/{len(assigned)}; {name} [{action}]",
                    flush=True,
                )
        timing = {
            "cache_hits": cache_hits,
            "computed_scenes": computed,
            "elapsed_seconds": time.monotonic() - started,
            **({"imported_scenes": imported_scenes, "quarantined_scenes": quarantined_scenes}
               if self.recovery is not None else {}),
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
        rows, descriptors, geometry_files = [], [], []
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
            if row.get("exclusion") == recovery.EXCLUSION:
                if self.recipe.get("schema") != recovery.SCHEMA:
                    raise ValueError("Legacy snapshot cannot contain quarantine exclusions")
                descriptor = row["quarantine"]
                payload = shared._read_mirrors(
                    self.storage, self.roots, descriptor["receipt_path"],
                    {"recipe_sha256": fingerprint(recipe), "scene_id": name},
                    local / descriptor["receipt_path"], repair=True,
                    require_dual=True, immutable=True,
                )
                if payload is None or payload["content_sha256"] != descriptor["content_sha256"]:
                    raise ValueError("Native16 quarantine evidence missing/different")
                atomic_json(local / descriptor["path"], payload)
                record_path = f"audit/quarantine-records/{name}.json"
                target = local / record_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((self.source / "manifests" / self.descriptors[name]["record_path"]).read_bytes())
                geometry_files.extend([descriptor["path"], record_path])
            if self.views == 16:
                for number, descriptor in enumerate(row["geometry_chunks"]):
                    relative, path = geometry_chunk_paths(recipe, name, number)
                    if (
                        descriptor["path"] != path
                        or descriptor["receipt_path"] != relative
                    ):
                        raise ValueError("Sixteen-view geometry chunk path differs")
                    chunk = shared._read_mirrors(
                        self.storage,
                        self.roots,
                        relative,
                        geometry_chunk_identity(recipe, name, number),
                        local / relative,
                        repair=True,
                        require_dual=True,
                        immutable=True,
                    )
                    if (
                        chunk is None
                        or chunk["content_sha256"] != descriptor["content_sha256"]
                    ):
                        raise ValueError(
                            f"Sixteen-view geometry chunk missing/different: {name}"
                        )
                    atomic_json(local / path, chunk)
                    geometry_files.append(path)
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
        if self.views == 16:
            coverage = sixteen_counts(rows)
        audit = {
            "recipe_sha256": fingerprint(recipe),
            "coverage": coverage,
            "scenes": rows,
            "selected_evaluation_scenes": self.selected,
            "parent_manifest_sha256": recipe["parent_manifest_sha256"],
        }
        if self.views == 16:
            audit["exclusions"] = [
                {k: row[k] for k in ("scene_id", "split", "exclusion")}
                for row in rows
                if row["exclusion"] is not None
            ]
            audit["geometry_scope"] = recipe["geometry_scope"]
            print(
                json.dumps(
                    {
                        "event": "sixteen_view_coverage",
                        "coverage": coverage,
                        "exclusions": audit["exclusions"],
                    }
                ),
                flush=True,
            )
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
                    if self.views in (8, 16)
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
        files.extend(geometry_files)
        atomic_json(
            local / "bundle.json",
            {
                "schema": "fvtr-experiment-v1",
                "files": [
                    {"path": name, "sha256": sha256(local / name)} for name in files
                ],
            },
        )


def validate_sixteen_geometry(local, recipe, record, row):
    edges = selected_edges(record, record["training_windows"])
    if (
        row["audited_edge_count"] != len(edges)
        or row["parent_frame_count"] != len(record["frames"])
        or row["window_frame_count"]
        != len({f for w in record["training_windows"] for f in w})
        or row["geometry"] != []
    ):
        raise ValueError("Sixteen-view full-window geometry counts differ")
    size = recipe["geometry_edges_per_chunk"]
    chunks = row["geometry_chunks"]
    if len(chunks) != (len(edges) + size - 1) // size:
        raise ValueError("Sixteen-view geometry chunks incomplete")
    for number, descriptor in enumerate(chunks):
        relative, path = geometry_chunk_paths(recipe, record["id"], number)
        if descriptor["path"] != path or descriptor["receipt_path"] != relative:
            raise ValueError("Sixteen-view geometry chunk path differs")
        chunk = read_json(local / path)
        selected = edges[number * size : (number + 1) * size]
        if chunk["content_sha256"] != descriptor["content_sha256"] or descriptor[
            "edge_count"
        ] != len(selected):
            raise ValueError("Sixteen-view geometry chunk descriptor differs")
        validate_geometry_chunk(chunk, recipe, record, number, selected)


def validate_payload(local, recipe, *, source=None, prepared_windows=None):
    local = Path(local)
    policy = recipe.get("window_policy")
    views_count = POLICY_VIEWS.get(policy, 4)
    prepared = None
    if prepared_windows is not None:
        if source is None or views_count != 16:
            raise ValueError(
                "Prepared record validation requires native16 and pinned parent"
            )
        from .scannet_prepared_validation import PreparedRecords

        prepared = PreparedRecords(source, recipe, prepared_windows)
    expected_schema = (
        f"fvtr-scannetpp-multiframe-recipe-v{ {4: 2, 8: 3, 16: 4}[views_count] }"
    )
    if recipe.get("schema") == recovery.SCHEMA:
        if views_count != 16:
            raise ValueError("Native16 recovery cannot change view policy")
        recovery.legacy_recipe(recipe)
        expected_schema = recovery.SCHEMA
    files = window_files(views_count)
    if (
        recipe.get("schema") != expected_schema
        or policy not in POLICY_VIEWS
        or recipe.get("pair_geometry")
        != (SIXTEEN_GEOMETRY if views_count == 16 else PROTOCOL)
        or (
            views_count == 16
            and (
                recipe.get("geometry_scope")
                != "all_training_and_validation_window_edges"
                or recipe.get("geometry_edges_per_chunk") != GEOMETRY_EDGES_PER_CHUNK
            )
        )
    ):
        raise ValueError("Unsupported four-view visibility recipe")
    if read_json(local / "source/recipe.json") != recipe:
        raise ValueError("Four-view recipe differs")
    manifest = read_json(local / MANIFEST)
    if prepared:
        prepared.validate_manifest(manifest)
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
        if (
            row["exclusion"] == recovery.EXCLUSION
            and recipe.get("schema") == recovery.SCHEMA
        ):
            recovery.validate_quarantine(
                local, recipe, row,
                windows=prepared_windows[name] if prepared_windows is not None else None,
            )
        elif row["exclusion"] != (
            None if row["window_count"] else exclusion_reason(views_count)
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
    if views_count == 16:
        coverage = sixteen_counts(list(rows.values()))
        if audit.get("geometry_scope") != recipe["geometry_scope"] or audit.get(
            "exclusions"
        ) != [
            {k: row[k] for k in ("scene_id", "split", "exclusion")}
            for row in rows.values()
            if row["exclusion"] is not None
        ]:
            raise ValueError("Sixteen-view coverage/exclusion evidence differs")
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
        started = time.monotonic()
        print(
            f"Input semantic scenes: views={views_count}, split={split}, scenes={len(dataset.scenes)}, prepared_windows={prepared is not None}",
            flush=True,
        )
        for number, desc in enumerate(dataset.scenes, 1):
            record = (
                prepared.record(local, desc)
                if prepared
                else dataset._scene_record(desc)
            )
            if not prepared and record["training_windows"] != windows_for_policy(record, policy):
                raise ValueError("Prepared canonical window list differs")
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
            if row["anchors"] != anchors:
                raise ValueError("Four-view fixed anchors differ")
            if views_count == 16:
                validate_sixteen_geometry(local, recipe, record, row)
                if number == 1 or number % 25 == 0 or number == len(dataset.scenes):
                    print(
                        f"Input semantic scenes verified: split={split}, {number}/{len(dataset.scenes)}; latest={desc['id']}; elapsed_seconds={time.monotonic() - started:.1f}",
                        flush=True,
                    )
                continue
            if len(row["geometry"]) != len(anchors):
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
            if number == 1 or number % 25 == 0 or number == len(dataset.scenes):
                print(
                    f"Input semantic scenes verified: split={split}, {number}/{len(dataset.scenes)}; latest={desc['id']}; elapsed_seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )
    selected = recipe["selected_evaluation_scenes"]
    if len(selected) != recipe["evaluation_scenes"] or len(set(selected)) != len(
        selected
    ):
        raise ValueError("Four-view evaluation scene coverage differs")
    for views, filename in files.items():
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
    prepared_windows = None
    if kwargs.get("recovery_roots") is not None and kwargs.get("views") == 16:
        from .scannet_window_cache import prepare_window_cache

        prepared_windows = prepare_window_cache(
            source,
            storage,
            roots,
            local,
            views=16,
            nodes=kwargs.get("nodes", 1),
            node_rank=kwargs.get("node_rank", 0),
            attempt_id=kwargs.get("attempt_id", ""),
            workers=kwargs.get("workers", 4),
            timeout=kwargs.get("timeout", 21600),
            interval=kwargs.get("interval", 10),
        )
    builder = WindowBuilder(
        source,
        storage,
        roots,
        evaluation_scenes=kwargs.pop("evaluation_scenes", 12),
        windows_per_scene=kwargs.pop("windows_per_scene", 4),
        views=kwargs.pop("views", 4),
        recovery_roots=kwargs.pop("recovery_roots", None),
        recovery_local=kwargs.pop("recovery_local", None),
        prepared_windows=prepared_windows,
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
    check_payload = validate_payload
    if prepared_windows is not None:
        from .scannet_prepared_validation import VerifiedSemanticCache

        check_payload = VerifiedSemanticCache(
            lambda l, r: validate_payload(
                l, r, source=source, prepared_windows=prepared_windows
            ),
            builder.files,
        )
    operations = SimpleNamespace(
        files=builder.files,
        validate_payload=check_payload,
        publish_snapshot=lambda s, r, l, p: shared.publish_snapshot(
            s, r, l, p, builder.files, check_payload, reuse_existing=True
        ),
        stage_snapshot=lambda s, r, l, p, ready, b: shared.stage_snapshot(
            s, r, l, p, ready, b, builder.files, check_payload
        ),
        read_source_index=lambda s, p: {
            "scenes": p["scene_ids"],
            "parent_manifest_sha256": p["parent_manifest_sha256"],
        },
        audit_shard=builder.audit_shard,
        merge_shards=builder.merge_shards,
        write_payload=builder.write_payload,
        bind_audit_failure=lambda callback: setattr(
            builder, "on_audit_failure", callback
        ),
    )
    return shared.prepare_inputs(
        roots, local, operations, recipe, storage=storage, **kwargs
    )
