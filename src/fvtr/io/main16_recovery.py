"""Evidence-preserving recovery of native16 audits; never quarantine I/O errors."""

import copy
import json
import math
import threading
from pathlib import Path

from fvtr.data.scannet_windows import selected_edges, windows_for_policy

from . import dataset_preparation as shared
from .experiment import fingerprint
from .artifacts import sha256
from .visibility_geometry import failure_reasons, validate_result

SCHEMA = "fvtr-scannetpp-multiframe-recipe-v5"
EXCLUSION = "failed_bidirectional_geometry"
POLICY = {
    "version": 1,
    "action": "quarantine_non_anchor_scene_with_verified_geometry_failure",
    "fixed16_evaluation_scenes": "unchanged",
    "io_decode_hash_shape_errors": "fatal",
    "remaining_scenes": "audit_all_selected_edges",
}
PRIORITY_SCENES = (
    "4c141d5b1b",
    "45ba9ea301",
    "a30646cae6",
    "19cfd590f4",
    "3d0b7d4b4e",
    "b8d441d736",
)


def legacy_recipe(recipe):
    result = copy.deepcopy(recipe)
    recovery = result.pop("recovery", None)
    result["schema"] = "fvtr-scannetpp-multiframe-recipe-v4"
    if recipe.get("schema") == SCHEMA and recovery != {
        "policy": POLICY,
        "source_recipe_sha256": fingerprint(result),
    }:
        raise ValueError("Native16 recovery policy/source identity differs")
    return result


def enable_recipe(recipe):
    if recipe["schema"] != "fvtr-scannetpp-multiframe-recipe-v4":
        raise ValueError("Native16 recovery requires the exact legacy v4 recipe")
    result = copy.deepcopy(recipe)
    result["schema"] = SCHEMA
    result["recovery"] = {
        "policy": copy.deepcopy(POLICY),
        "source_recipe_sha256": fingerprint(recipe),
    }
    return result


def validate_direction(row, protocol):
    """Validate failed statistics as strictly as successful ones, including masks."""
    keys = (
        "sampled_source_points",
        "overlapping_valid_points",
        "visible_points",
        "occluded_points",
        "free_space_violation_points",
    )
    sampled, overlap, visible, occluded, free = (row[k] for k in keys)
    if any(type(row[k]) is not int or row[k] < 0 for k in keys) or not (
        0 <= visible <= overlap <= sampled
        and visible + occluded == overlap
        and free <= visible
    ):
        raise ValueError("Invalid failed-geometry support counts")
    ratios = {
        "overlap_fraction": overlap / max(1, sampled),
        "visible_overlap_fraction": visible / max(1, sampled),
        "occluded_fraction": occluded / overlap if overlap else 0.0,
        "free_space_violation_fraction": free / visible if visible else None,
    }
    for key, expected in ratios.items():
        value = row[key]
        if expected is None:
            if value is not None:
                raise ValueError("Invalid empty failed-geometry fraction")
        elif (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError(f"Failed-geometry fraction differs: {key}")
    for key, count in (
        ("raw_median_relative_z_error", overlap),
        ("fraction_below_5_percent", overlap),
        ("median_relative_z_error", visible),
    ):
        value = row[key]
        if not count:
            if value is not None:
                raise ValueError("Invalid empty failed-geometry statistic")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid failed-geometry statistic")
    if overlap and row["fraction_below_5_percent"] > 1:
        raise ValueError("Invalid failed-geometry fraction range")
    quantiles = row["raw_signed_relative_z_quantiles"]
    if overlap:
        if (
            not isinstance(quantiles, list)
            or len(quantiles) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in quantiles)
            or quantiles != sorted(quantiles)
        ):
            raise ValueError("Invalid failed-geometry signed quantiles")
    elif quantiles is not None:
        raise ValueError("Invalid empty failed-geometry signed quantiles")
    reasons = failure_reasons(row, protocol)
    if (
        row.get("geometry_version") != 2
        or row.get("failure_reasons") != reasons
        or (type(row.get("passed")) is not bool or row["passed"] != (not reasons))
    ):
        raise ValueError("Failed-geometry decision differs from the fixed protocol")
    if row["passed"]:
        validate_result(row, protocol)


def validate_diagnostic(details, recipe, record, record_sha256, windows):
    """A complete failed chunk is evidence; an exception string is not."""
    edges = selected_edges(record, windows)
    number = details.get("chunk_index")
    size = recipe["geometry_edges_per_chunk"]
    if type(number) is not int or number < 0 or number * size >= len(edges):
        raise ValueError("Invalid native16 failed chunk index")
    if any(
        details.get(k) != value
        for k, value in {
            "scene_id": record["id"],
            "recipe_sha256": fingerprint(recipe),
            "protocol": recipe["pair_geometry"],
            "status": "failed_geometry",
            "scope": recipe["geometry_scope"],
            "source_record_sha256": record_sha256,
        }.items()
    ):
        raise ValueError("Native16 failure source/protocol identity differs")
    selected = edges[number * size : (number + 1) * size]
    geometry = details["geometry"]
    if [r["frame_ids"] for r in geometry] != [list(pair) for pair in selected]:
        raise ValueError(
            "Native16 failed chunk does not cover the exact selected edges"
        )
    failed = []
    for edge, row in zip(selected, geometry):
        directions = row["directions"]
        if [(d["source"], d["target"]) for d in directions] != [(0, 1), (1, 0)]:
            raise ValueError("Native16 failed chunk lacks both directions")
        for direction in directions:
            for end in ("source", "target"):
                frame = edge[direction[end]]
                if (
                    direction[f"{end}_frame_id"] != frame
                    or direction[f"{end}_ordinal"] != record["source_indices"][frame]
                ):
                    raise ValueError("Native16 failed chunk frame identity differs")
            validate_direction(direction, recipe["pair_geometry"])
        if any(not d["passed"] for d in directions):
            failed.append(list(edge))
    if not failed:
        raise ValueError("A passing chunk cannot quarantine a scene")
    return {
        "candidate_windows": len(windows),
        "candidate_edges": len(edges),
        "evidence_edges": len(selected),
        "failed_edges": failed,
        "other_edges_not_verified_by_this_failure_receipt": len(edges) - len(selected),
    }


def validate_imported_chunk(chunk, recipe, record, number, edges):
    """Verify provenance by reconstructing the exact sealed original receipt."""
    provenance = chunk.get("recovery_provenance")
    if provenance is None:
        return
    from .scannet_multiframe import geometry_chunk_paths, validate_geometry_chunk

    old = legacy_recipe(recipe)
    old_identity = {
        "recipe_sha256": fingerprint(old),
        "scene_id": record["id"],
        "chunk_index": number,
    }
    source = shared._seal({"identity": old_identity, "geometry": chunk["geometry"]})
    expected = {
        "source_recipe_sha256": fingerprint(old),
        "source_receipt_path": geometry_chunk_paths(old, record["id"], number)[0],
        "source_content_sha256": source["content_sha256"],
    }
    if provenance != expected:
        raise ValueError("Recovered geometry provenance differs")
    validate_geometry_chunk(source, old, record, number, edges)


def validate_quarantine(local, recipe, row, *, windows=None):
    name = row["scene_id"]
    if name in recipe["selected_evaluation_scenes"]:
        raise ValueError("Fixed16 evaluation scenes cannot be quarantined")
    descriptor = row["quarantine"]
    expected_path = f"audit/quarantine/{name}.json"
    expected_receipt = f"quarantine-cache/{fingerprint(recipe)}/{name}.json"
    if (
        descriptor["path"] != expected_path
        or descriptor["receipt_path"] != expected_receipt
    ):
        raise ValueError("Native16 quarantine path differs")
    local = Path(local)
    record_path = local / f"audit/quarantine-records/{name}.json"
    if sha256(record_path) != row["source_record_sha256"]:
        raise ValueError("Native16 quarantined parent record SHA differs")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (
        record["id"] != name
        or record["split"] != row["split"]
        or (
            row["window_count"] != 0
            or row["anchors"] != []
            or row["geometry"] != []
            or row["geometry_chunks"] != []
            or row["audited_edge_count"] != 0
            or row["window_frame_count"] != 0
            or row["parent_frame_count"] != len(record["frames"])
        )
    ):
        raise ValueError("Native16 quarantine scene counts/identity differ")
    payload = json.loads((local / expected_path).read_text(encoding="utf-8"))
    shared._checked(payload, {"recipe_sha256": fingerprint(recipe), "scene_id": name})
    details = payload["geometry_failure"]
    old = legacy_recipe(recipe)
    source_recipe = old if details.get("recipe_sha256") == fingerprint(old) else recipe
    evidence = validate_diagnostic(
        details,
        source_recipe,
        record,
        row["source_record_sha256"],
        windows
        if windows is not None
        else windows_for_policy(record, recipe["window_policy"]),
    )
    if payload["content_sha256"] != descriptor["content_sha256"] or any(
        (
            payload.get("reason") != EXCLUSION,
            payload.get("source_diagnostic_sha256") != fingerprint(details),
            payload.get("source_record_sha256") != row["source_record_sha256"],
            payload.get("coverage") != evidence,
            descriptor.get("coverage") != evidence,
        )
    ):
        raise ValueError("Native16 quarantine provenance/coverage differs")


class RecoverySource:
    """Read legacy evidence without mutating the old attempt or its mirrors."""

    def __init__(self, storage, roots, local, recipe):
        if not roots or len(set(map(str, roots))) != len(roots):
            raise ValueError("Require distinct native16 recovery roots")
        self.storage, self.roots = storage, list(map(str, roots))
        self.local = Path(local) if local else None
        self.recipe = legacy_recipe(recipe)
        self._diagnostics = None
        self._inventory_lock = threading.Lock()

    def diagnostic_inventory(self):
        """One recursive LIST per source, rather than probing951 missing folders."""
        with self._inventory_lock:
            if self._diagnostics is not None:
                return self._diagnostics
            prefix = f"window-diagnostics/{fingerprint(self.recipe)}"
            result = {}
            for root in self.roots:
                folder = root.rstrip("/") + "/" + prefix
                if not folder.startswith("obs://") and not Path(folder).exists():
                    result[root] = set()
                    continue
                result[root] = {
                    row["uri"].replace("\\", "/")[len(folder) + 1 :]
                    for row in self.storage.list(folder, delimiter="")
                    if not row["directory"] and row["uri"].endswith(".json")
                }
            self._diagnostics = result
            return result

    def chunk(self, name, record, number, edges, recipe):
        from .scannet_multiframe import (
            geometry_chunk_identity,
            geometry_chunk_paths,
            validate_geometry_chunk,
        )

        relative = geometry_chunk_paths(self.recipe, name, number)[0]
        source = shared._read_mirrors(
            self.storage,
            self.roots,
            relative,
            geometry_chunk_identity(self.recipe, name, number),
            self.local / relative if self.local else None,
            immutable=True,
        )
        if source is None:
            return None
        if set(source) != {"identity", "geometry", "content_sha256"}:
            raise ValueError("Unsupported legacy geometry receipt fields")
        validate_geometry_chunk(source, self.recipe, record, number, edges)
        return shared._seal(
            {
                "identity": geometry_chunk_identity(recipe, name, number),
                "geometry": source["geometry"],
                "recovery_provenance": {
                    "source_recipe_sha256": fingerprint(self.recipe),
                    "source_receipt_path": relative,
                    "source_content_sha256": source["content_sha256"],
                },
            }
        )

    def failed_diagnostic(self, name, record, record_sha256, windows):
        relative = f"window-diagnostics/{fingerprint(self.recipe)}/{name}"
        names = set()
        if self.local and (self.local / relative).exists():
            names.update(f.name for f in (self.local / relative).glob("*.json"))
        inventory = self.diagnostic_inventory()
        for paths in inventory.values():
            names.update(
                path.rsplit("/", 1)[-1] for path in paths if path.startswith(name + "/")
            )
        found = []
        for filename in sorted(names):
            if not filename.endswith(".json") or not filename[:-5].isdigit():
                raise ValueError("Unexpected native16 diagnostic filename")
            copies = []
            local = self.local / relative / filename if self.local else None
            if local and local.exists():
                copies.append(json.loads(local.read_text(encoding="utf-8")))
            for root in self.roots:
                if f"{name}/{filename}" in inventory[root]:
                    copies.append(
                        json.loads(
                            self.storage.read_control(
                                root.rstrip("/") + "/" + relative + "/" + filename
                            )
                        )
                    )
            if not copies or any(row != copies[0] for row in copies[1:]):
                raise ValueError("Native16 diagnostic missing or mirrors disagree")
            row = copies[0]
            if filename != f"{row.get('chunk_index', -1):05d}.json":
                raise ValueError("Native16 diagnostic chunk filename differs")
            validate_diagnostic(row, self.recipe, record, record_sha256, windows)
            found.append(row)
        return found[0] if found else None
