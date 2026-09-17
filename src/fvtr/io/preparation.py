"""Checksummed, job-scoped exchange for parallel input preparation."""

import copy
from pathlib import Path
import time

from .artifacts import atomic_json, sha256, stage_checked
from .experiment import fingerprint, read_optional_json
from .storage import join


class PreparationExchange:
    def __init__(self, storage, root, local, recipe, nodes, timeout=21600, interval=10):
        self.storage, self.root, self.local = storage, root, Path(local)
        self.identity = dict(recipe_sha256=fingerprint(recipe), nodes=nodes)
        self.nodes, self.timeout, self.interval = nodes, timeout, interval
        self.local.mkdir(parents=True, exist_ok=True)

    def publish(self, name, payload=None, files=None):
        entries = []
        for key, path in (files or {}).items():
            digest = sha256(path)
            relative = f"objects/{digest}/{key}"
            self.storage.copy(str(path), join(self.root, relative))
            entries.append(dict(name=key, path=relative, sha256=digest))
        marker = dict(**self.identity, payload=payload or {}, files=entries)
        path = self.local / f"{name}.json"
        atomic_json(path, marker)
        self.storage.copy(str(path), join(self.root, f"{name}.json"))
        return marker

    def wait(self, name):
        deadline = time.monotonic() + self.timeout
        while True:
            for node in range(self.nodes):
                status = read_optional_json(
                    self.storage, join(self.root, f"node{node}"), "status.json"
                )
                if (
                    status
                    and status.get("recipe_sha256") == self.identity["recipe_sha256"]
                    and status.get("status") == "failed"
                ):
                    raise RuntimeError(
                        f"Preparation node {node} failed: {status.get('error')}"
                    )
            marker = read_optional_json(self.storage, self.root, f"{name}.json")
            if marker is not None:
                if any(marker.get(k) != v for k, v in self.identity.items()):
                    raise ValueError(
                        "Preparation job topology/recipe changed; use a new job status prefix"
                    )
                return marker
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for preparation artifact: {name}"
                )
            print(f"Preparation: waiting for {name}", flush=True)
            time.sleep(min(self.interval, max(0, deadline - time.monotonic())))

    def fetch(self, name, destination):
        marker = self.wait(name)
        result = {}
        for entry in marker["files"]:
            key = entry["name"]
            if Path(key).name != key or "/" in key or "\\" in key:
                raise ValueError("Invalid preparation artifact name")
            relative = f"objects/{entry['sha256']}/{key}"
            if entry["path"] != relative:
                raise ValueError("Invalid preparation artifact path")
            target = Path(destination) / key
            if not target.exists() or sha256(target) != entry["sha256"]:
                stage_checked(
                    self.storage, target, [join(self.root, relative)], entry["sha256"]
                )
            result[key] = target
        return result


def merge_audits(shards, recipe):
    nodes = len(shards)
    if not nodes:
        raise ValueError("No audit shards")
    common = shards[0]["audit_scope"]
    scenes, excluded, selected = [], [], []
    for index, shard in enumerate(shards):
        scope = shard["audit_scope"]
        if scope["shard_index"] != index or scope["num_shards"] != nodes:
            raise ValueError("Audit shard assignment differs")
        if any(
            scope[k] != common[k]
            for k in ("selection_sha256", "selection_scenes", "protocol_sha256")
        ):
            raise ValueError("Nodes discovered different scene catalogs/protocols")
        ids = scope["selected_ids"]
        observed = [r["id"] for r in shard["scenes"]] + [
            r["scene"] for r in shard["excluded"]
        ]
        if sorted(ids) != sorted(observed) or len(ids) != len(set(ids)):
            raise ValueError("Audit shard omitted or duplicated scenes")
        if any(r.get("kind") != "data" for r in shard["excluded"]):
            raise ValueError("Cannot merge I/O failures as excluded data")
        if shard["roots"] != {k: recipe[k] for k in ("rgb_cam_root", "depth_root")}:
            raise ValueError("Audit roots differ from recipe")
        selected.extend(ids)
        scenes.extend(shard["scenes"])
        excluded.extend(shard["excluded"])
    if len(selected) != common["selection_scenes"] or len(set(selected)) != len(
        selected
    ):
        raise ValueError("Audit shards overlap or are incomplete")
    scenes.sort(key=lambda r: r["id"])
    rows = [{k: r[k] for k in ("id", "split", "frames")} for r in scenes]
    if fingerprint(rows) != recipe["catalog_sha256"]:
        raise ValueError("Merged catalog differs from pinned v5 scene/frame selection")
    result = copy.deepcopy(shards[0])
    result.update(
        scenes=scenes,
        excluded=sorted(excluded, key=lambda r: r["scene"]),
        created_unix=time.time(),
    )
    result["audit_scope"].update(selected_scenes=len(selected), prepared_by_nodes=nodes)
    for key in ("shard_index", "num_shards", "selected_ids"):
        result["audit_scope"].pop(key)
    return result


def merge_verification(protocol, reports, source_sha):
    indices, rejected = [], []
    for rank, report in enumerate(reports):
        if (
            report["status"] != "verified"
            or report["source_windows_sha256"] != source_sha
            or report["shard_index"] != rank
            or report["num_shards"] != len(reports)
        ):
            raise ValueError("Window verification shard failed or differs")
        indices.extend(report["verified_indices"])
        rejected.extend(report["rejected"])
    if sorted(indices) != list(range(len(protocol["windows"]))) or rejected:
        raise ValueError("Window shards overlap, omit windows or rejected candidates")
    protocol = copy.deepcopy(protocol)
    protocol["verification"] = dict(
        all_windows_decoded=True,
        normalized_geometry_checked=True,
        rejected_candidates=[],
        prepared_by_nodes=len(reports),
        repair_policy="No repair; every fixed window decoded by its assigned node",
    )
    return protocol
