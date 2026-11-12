"""Shard exact window planning across nodes and persist its immutable CPU result.

This is an I/O cache of ``windows_for_policy``, not another sampling algorithm.
Workers receive only local paths and JSON descriptors, never an OBS/NPU client.
"""

import hashlib
import json
import multiprocessing
import re
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import combinations
from pathlib import Path

from fvtr.data import scannet_windows

from . import dataset_preparation as shared
from .artifacts import sha256
from .experiment import fingerprint

MANIFEST = "manifests/scannetpp.json"


def plan_identity(source, views):
    """Normalize checkout line endings, without relaxing algorithm identity."""
    policies = {v: p for p, v in scannet_windows.POLICY_VIEWS.items()}
    if views not in policies:
        raise ValueError("Unsupported window-cache view count")
    algorithm = Path(scannet_windows.__file__).read_bytes().replace(b"\r\n", b"\n")
    return {
        "schema": "fvtr-scannet-window-plan-v1",
        "parent_manifest_sha256": sha256(Path(source) / MANIFEST),
        "parent_bundle_sha256": sha256(Path(source) / "bundle.json"),
        "window_policy": policies[views],
        "algorithm_sha256": hashlib.sha256(algorithm).hexdigest(),
    }


def read_record(source, descriptor):
    folder = (Path(source) / "manifests").resolve()
    path = (folder / descriptor["record_path"]).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("Window source record escapes manifest directory")
    data = path.read_bytes()
    if (
        len(data) != descriptor["record_bytes"]
        or hashlib.sha256(data).hexdigest() != descriptor["record_sha256"]
    ):
        raise ValueError(f"Parent record differs: {descriptor['id']}")
    record = json.loads(data)
    if record["id"] != descriptor["id"]:
        raise ValueError("Window source record scene identity differs")
    return record


def validate_windows(record, windows, policy):
    """Check cached graph support and order without repeating the beam search."""
    views = scannet_windows.POLICY_VIEWS[policy]
    frames, indices = record["frames"], record["source_indices"]
    positions = {name: number for number, name in enumerate(frames)}
    edges = {tuple(pair) for pair in record["training_pairs"]}
    if len(positions) != len(frames) or any(
        a not in positions or b not in positions or not 0 < indices[b] - indices[a] <= 8
        for a, b in edges
    ):
        raise ValueError("Window cache source graph is invalid")
    if not isinstance(windows, list):
        raise TypeError("Cached windows must be a list")
    previous = -1
    for window in windows:
        if (
            not isinstance(window, list)
            or len(window) != views
            or len(set(window)) != views
            or any(frame not in positions for frame in window)
        ):
            raise ValueError("Cached window frame coverage differs")
        order = [positions[f] for f in window]
        ordinals = [indices[f] for f in window]
        if (
            order != sorted(order)
            or ordinals != sorted(ordinals)
            or len(set(ordinals)) != views
            or order[0] <= previous
        ):
            raise ValueError("Cached window reference/frame order differs")
        previous = order[0]
        if any(edge not in edges for edge in combinations(window[:4], 2)):
            raise ValueError("Cached window four-frame clique differs")
        for number in range(4, views):
            frame = window[number]
            if (window[number - 1], frame) not in edges or sum(
                (prior, frame) in edges for prior in window[:number]
            ) < 2:
                raise ValueError("Cached window connected support differs")
    return windows


def compute_windows(source, descriptor, policy):
    """Spawn-safe pure CPU worker; keep original window output byte-for-byte."""
    record = read_record(source, descriptor)
    windows = scannet_windows.windows_for_policy(record, policy)
    return validate_windows(record, windows, policy)


def _scene_identity(plan, descriptor):
    return {
        "plan_sha256": fingerprint(plan),
        "scene_id": descriptor["id"],
        "source_record_sha256": descriptor["record_sha256"],
        "source_record_bytes": descriptor["record_bytes"],
    }


def _scene_path(plan, descriptor):
    return f"window-plan-cache/{fingerprint(plan)}/{descriptor['id']}.json"


def _read_scene(source, storage, roots, local, plan, descriptor):
    relative = _scene_path(plan, descriptor)
    row = shared._read_mirrors(
        storage,
        roots,
        relative,
        _scene_identity(plan, descriptor),
        local=Path(local) / relative,
        repair=True,
        require_dual=True,
        immutable=True,
    )
    if row is not None:
        validate_windows(
            read_record(source, descriptor), row["windows"], plan["window_policy"]
        )
    return row


def _exchange_path(plan, attempt, rank):
    return f"window-plan-exchange/{fingerprint(plan)}/{attempt}/node{rank}.json"


def _read_nodes(storage, roots, local, plan, attempt, nodes, *, validated=False):
    identity = {"plan_sha256": fingerprint(plan), "attempt_id": attempt, "nodes": nodes}
    rows = []
    for rank in range(nodes):
        relative = _exchange_path(plan, attempt, rank)
        failure_path = relative.replace(f"node{rank}.json", f"failure-node{rank}.json")
        failure = shared._read_mirrors(
            storage,
            roots,
            failure_path,
            dict(identity, node_rank=rank),
            local=Path(local) / failure_path,
            repair=True,
            immutable=False,
        )
        if failure is not None:
            raise RuntimeError(
                f"Window planning failed on node {rank}: {failure['error']}"
            )
        if validated:
            relative = relative.replace(
                f"node{rank}.json", f"validated-node{rank}.json"
            )
        row = shared._read_mirrors(
            storage,
            roots,
            relative,
            dict(identity, node_rank=rank),
            local=Path(local) / relative,
            repair=True,
            require_dual=True,
            immutable=True,
        )
        if row is not None:
            if row.get("status") == "failed":
                raise RuntimeError(
                    f"Window planning failed on node {rank}: {row['error']}"
                )
            if row.get("status") != ("validated" if validated else "complete"):
                raise ValueError("Invalid window-plan node completion")
        rows.append(row)
    return rows


def _publish_node(storage, roots, local, plan, attempt, nodes, rank, **payload):
    relative = _exchange_path(plan, attempt, rank)
    if payload.get("status") == "failed":
        relative = relative.replace(f"node{rank}.json", f"failure-node{rank}.json")
    elif payload.get("status") == "validated":
        relative = relative.replace(f"node{rank}.json", f"validated-node{rank}.json")
    row = shared._seal(
        {
            "identity": {
                "plan_sha256": fingerprint(plan),
                "attempt_id": attempt,
                "nodes": nodes,
                "node_rank": rank,
            },
            **payload,
        }
    )
    shared._write_dual(storage, roots, Path(local) / relative, relative, row)


def _stop_workers(executor):
    """Python 3.11 has no public terminate_workers; reap only this owned pool."""
    processes = list((executor._processes or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=3)
        if process.is_alive():
            process.kill()
            process.join(timeout=3)


def _build_shard(
    source, storage, roots, local, plan, descriptors, workers, deadline, rank, pulse
):
    completed, pending, missing = {}, {}, []
    started = time.monotonic()
    for number, descriptor in enumerate(descriptors, 1):
        pulse()
        row = _read_scene(source, storage, roots, local, plan, descriptor)
        if row is None:
            missing.append(descriptor)
        else:
            completed[descriptor["id"]] = row["content_sha256"]
        if number % 25 == 0:
            print(
                f"Window plan node {rank}: cache checked {number}/{len(descriptors)}; "
                f"latest={descriptor['id']}",
                flush=True,
            )
    print(
        f"Window plan node {rank}: reused={len(completed)}, pending={len(missing)}; "
        f"workers={workers}",
        flush=True,
    )
    if not missing:
        return completed
    if workers == 1:
        for descriptor in missing:
            pulse()
            print(
                f"Window plan node {rank}: computing={descriptor['id']}; "
                f"completed={len(completed)}/{len(descriptors)}",
                flush=True,
            )
            row = shared._seal(
                {
                    "identity": _scene_identity(plan, descriptor),
                    "windows": compute_windows(
                        str(source), descriptor, plan["window_policy"]
                    ),
                }
            )
            relative = _scene_path(plan, descriptor)
            shared._write_dual(storage, roots, Path(local) / relative, relative, row)
            completed[descriptor["id"]] = row["content_sha256"]
        return completed
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    )
    print(
        f"Window plan node {rank}: computing={missing[0]['id']}; queued={len(missing)}",
        flush=True,
    )
    try:
        for descriptor in missing:
            future = executor.submit(
                compute_windows, str(source), descriptor, plan["window_policy"]
            )
            pending[future] = descriptor
        while pending:
            pulse()
            done, _ = wait(
                pending,
                timeout=min(30, max(0.01, deadline - time.monotonic())),
                return_when=FIRST_COMPLETED,
            )
            if not done:
                print(
                    f"Window plan node {rank}: {len(completed)}/{len(descriptors)}; "
                    f"computing={next(iter(pending.values()))['id']}; "
                    f"elapsed_seconds={time.monotonic() - started:.1f}",
                    flush=True,
                )
            for future in done:
                descriptor = pending.pop(future)
                row = shared._seal(
                    {
                        "identity": _scene_identity(plan, descriptor),
                        "windows": future.result(),
                    }
                )
                relative = _scene_path(plan, descriptor)
                shared._write_dual(
                    storage, roots, Path(local) / relative, relative, row
                )
                completed[descriptor["id"]] = row["content_sha256"]
                if len(completed) == 1 or len(completed) % 10 == 0 or not pending:
                    print(
                        f"Window plan node {rank}: {len(completed)}/{len(descriptors)}; "
                        f"latest={descriptor['id']}; "
                        f"elapsed_seconds={time.monotonic() - started:.1f}",
                        flush=True,
                    )
    except BaseException:
        _stop_workers(executor)
        raise
    else:
        executor.shutdown(wait=True)
    return completed


def prepare_window_cache(
    source,
    storage,
    roots,
    local,
    *,
    views,
    nodes,
    node_rank,
    attempt_id,
    workers,
    timeout,
    interval=10,
):
    """Return the complete exact plan after every modulo shard is dual-published."""
    if (
        type(nodes) is not int
        or nodes < 1
        or type(node_rank) is not int
        or not 0 <= node_rank < nodes
        or type(workers) is not int
        or workers < 1
        or timeout <= 0
        or interval <= 0
        or len(roots) != 2
        or len(set(roots)) != 2
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", attempt_id)
    ):
        raise ValueError("Invalid window-plan topology, mirrors or attempt")
    source, local = Path(source), Path(local)
    plan = plan_identity(source, views)
    descriptors = json.loads((source / MANIFEST).read_bytes())["scenes"]
    names = [d["id"] for d in descriptors]
    if len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names
    ):
        raise ValueError("Window-plan scene identities are duplicate or invalid")
    deadline = time.monotonic() + timeout
    checked = time.monotonic()

    def pulse():
        nonlocal checked
        if time.monotonic() >= deadline:
            raise TimeoutError("Window planning exceeded the preparation timeout")
        if time.monotonic() - checked >= 30:
            _read_nodes(storage, roots, local, plan, attempt_id, nodes)
            checked = time.monotonic()

    print(
        f"Window plan started: views={views}, node={node_rank}/{nodes}, "
        f"scenes={len(descriptors)}, plan={fingerprint(plan)}",
        flush=True,
    )
    try:
        _read_nodes(storage, roots, local, plan, attempt_id, nodes)
        completed = _build_shard(
            source,
            storage,
            roots,
            local,
            plan,
            descriptors[node_rank::nodes],
            workers,
            deadline,
            node_rank,
            pulse,
        )
        _publish_node(
            storage,
            roots,
            local,
            plan,
            attempt_id,
            nodes,
            node_rank,
            status="complete",
            scenes=completed,
        )
        while True:
            rows = _read_nodes(storage, roots, local, plan, attempt_id, nodes)
            if all(row is not None for row in rows):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("Waiting for all window-plan nodes exceeded timeout")
            print(
                f"Window plan node {node_rank}: waiting for nodes "
                f"{[i for i, row in enumerate(rows) if row is None]}",
                flush=True,
            )
            time.sleep(min(interval, max(0.01, deadline - time.monotonic())))
        receipts = {}
        for rank, row in enumerate(rows):
            if set(row["scenes"]) != set(names[rank::nodes]):
                raise ValueError("Window-plan node shard coverage differs")
            receipts.update(row["scenes"])
        windows = {}
        for number, descriptor in enumerate(descriptors, 1):
            pulse()
            row = _read_scene(source, storage, roots, local, plan, descriptor)
            if row is None or row["content_sha256"] != receipts[descriptor["id"]]:
                raise ValueError(
                    f"Window-plan scene receipt differs: {descriptor['id']}"
                )
            windows[descriptor["id"]] = row["windows"]
            if number % 50 == 0 or number == len(descriptors):
                print(
                    f"Window plan node {node_rank}: verified {number}/{len(descriptors)}",
                    flush=True,
                )
        digest = fingerprint(windows)
        _publish_node(
            storage,
            roots,
            local,
            plan,
            attempt_id,
            nodes,
            node_rank,
            status="validated",
            windows_sha256=digest,
        )
        while True:
            rows = _read_nodes(
                storage, roots, local, plan, attempt_id, nodes, validated=True
            )
            if all(row is not None for row in rows):
                if any(row["windows_sha256"] != digest for row in rows):
                    raise ValueError("Verified window maps differ across nodes")
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Waiting for all window-map validations exceeded timeout"
                )
            print(
                f"Window plan node {node_rank}: waiting for full-map validation on nodes "
                f"{[i for i, row in enumerate(rows) if row is None]}",
                flush=True,
            )
            time.sleep(min(interval, max(0.01, deadline - time.monotonic())))
        return windows
    except Exception as exc:
        try:
            _publish_node(
                storage,
                roots,
                local,
                plan,
                attempt_id,
                nodes,
                node_rank,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        except Exception as publication_error:  # noqa: BLE001 -- preserve original failure
            print(
                f"Window planning failure publication failed: {publication_error}",
                flush=True,
            )
        raise
