"""Construct a new multiview evaluation protocol, with recorded geometry repair."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fvtr.geometry import normalize_targets
from fvtr.io.artifacts import atomic_json
from fvtr.io.experiment import fingerprint
from fvtr.io.storage import Storage
from .dl3dv import DL3DVOnline
from .sampling import InsufficientGeometryError


def verify_scene_windows(
    manifest, protocol, node_rank, nodes, output, cache, backend="auto", workers=8
):
    """No scene exclusion; only invalid-geometry candidates may be replaced before publication."""
    torch.set_num_threads(1)
    dataset = DL3DVOnline(
        manifest,
        "val",
        views=protocol["views"],
        resolution=protocol["resolution"],
        backend=backend,
    )
    dataset.storage = Storage(backend, serialize_mox=True)
    identity = fingerprint(
        dict(manifest_sha256=dataset.fingerprint, protocol=protocol, builder_version=1)
    )
    scenes = sorted(dataset.scenes, key=lambda s: s["id"])
    original = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if len(scenes) != sum(s["split"] == "val" for s in original["scenes"]):
        raise ValueError("Multiview evaluation would exclude short scenes")

    def check(scene):
        key = hashlib.sha256(scene["id"].encode()).hexdigest()
        receipt = Path(cache) / identity / (key + ".json")
        if receipt.exists():
            result = json.loads(receipt.read_text(encoding="utf-8"))
            if (
                result.get("identity") != identity
                or result.get("scene_id") != scene["id"]
            ):
                raise ValueError("Scene verification cache identity differs")
            if result.get("content_sha256") != fingerprint(
                {k: v for k, v in result.items() if k != "content_sha256"}
            ):
                raise ValueError("Scene verification cache checksum differs")
            return result
        rng = np.random.default_rng(
            np.random.SeedSequence([protocol["seed"], int(key[:16], 16)])
        )
        count, views = protocol["windows_per_scene"], protocol["views"]
        limit = max(
            1,
            min(
                protocol["max_stride"], (len(scene["frames"]) - 1) // max(1, views - 1)
            ),
        )
        windows, rejected, chosen = [], [], set()
        for window in range(count):
            for attempt in range(32):
                stride = (
                    int(np.rint(np.geomspace(1, limit, count)[window]))
                    if attempt == 0
                    else int(rng.integers(1, limit + 1))
                )
                starts = len(scene["frames"]) - (views - 1) * stride
                lo, hi = (
                    (window * starts // count, (window + 1) * starts // count)
                    if attempt == 0
                    else (0, starts)
                )
                start = int(rng.integers(lo, max(lo + 1, hi)))
                ids = tuple(start + j * stride for j in range(views))
                if ids in chosen:
                    continue
                try:
                    sample = dataset._load_window(scene, list(ids), window)
                    normalize_targets(torch.utils.data.default_collate([sample]))
                except InsufficientGeometryError as exc:
                    rejected.append(
                        dict(window=window, attempt=attempt, details=exc.details)
                    )
                    continue
                # I/O, camera, scale and all other errors propagate; never reclassify as bad geometry.
                chosen.add(ids)
                windows.append(
                    dict(scene_id=scene["id"], frame_ids=sample["frame_ids"])
                )
                break
            else:
                raise ValueError(
                    f"No valid {views}-view window for {scene['id']}: {rejected}"
                )
        result = dict(
            identity=identity, scene_id=scene["id"], windows=windows, rejected=rejected
        )
        result["content_sha256"] = fingerprint(result)
        atomic_json(receipt, result)
        return result

    assigned = scenes[node_rank::nodes]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, result in enumerate(pool.map(check, assigned), 1):
            rows.append(result)
            if count % 10 == 0 or count == len(assigned):
                print(
                    f"{protocol['views']}-view preparation node {node_rank}: {count}/{len(assigned)} scenes verified",
                    flush=True,
                )
    result = dict(
        identity=identity,
        manifest_sha256=dataset.fingerprint,
        protocol=protocol,
        node_rank=node_rank,
        nodes=nodes,
        scenes=rows,
    )
    atomic_json(output, result)
    return result


def merge_scene_windows(manifest, manifest_sha, protocol, shards):
    expected_ids = sorted(s["id"] for s in manifest["scenes"] if s["split"] == "val")
    rows = []
    identity = fingerprint(
        dict(manifest_sha256=manifest_sha, protocol=protocol, builder_version=1)
    )
    for rank, shard in enumerate(shards):
        if (
            shard.get("identity") != identity
            or shard.get("manifest_sha256") != manifest_sha
            or shard.get("protocol") != protocol
            or shard.get("node_rank") != rank
            or shard.get("nodes") != len(shards)
            or [r["scene_id"] for r in shard["scenes"]]
            != expected_ids[rank :: len(shards)]
        ):
            raise ValueError("Multiview verification shard identity/coverage differs")
        for row in shard["scenes"]:
            if row.get("content_sha256") != fingerprint(
                {k: v for k, v in row.items() if k != "content_sha256"}
            ):
                raise ValueError("Multiview scene receipt checksum differs")
        rows.extend(shard["scenes"])
    rows.sort(key=lambda r: r["scene_id"])
    return dict(
        schema="fvtr-eval-windows-v1",
        manifest_sha256=manifest_sha,
        **protocol,
        windows=[w for r in rows for w in r["windows"]],
        verification=dict(
            all_windows_decoded=True,
            normalized_geometry_checked=True,
            prepared_by_nodes=len(shards),
            construction_version=1,
            rejected_candidates=[
                dict(scene_id=r["scene_id"], **x) for r in rows for x in r["rejected"]
            ],
            repair_policy="new protocol only: at most 32 deterministic same-scene candidates; only insufficient geometry may be repaired; no scene removal",
        ),
    )
