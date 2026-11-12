"""Window planning keeps scientific outputs and amortizes CPU work across retries."""

import copy
import json
import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fvtr.data.scannet_windows import SIXTEEN_POLICY, windows_for_policy
from fvtr.io import scannet_window_cache as cache
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage


def source(tmp_path, count=3):
    root = tmp_path / "parent"
    descriptors = []
    for number in range(count):
        name = f"scene{number}"
        frames = [f"frame{i:04d}" for i in range(24)]
        record = {
            "id": name,
            "frames": frames,
            "source_indices": {f: i for i, f in enumerate(frames)},
            "training_pairs": [
                [a, b] for i, a in enumerate(frames) for b in frames[i + 1 : i + 9]
            ],
        }
        path = root / "manifests" / "records" / f"{name}.json"
        atomic_json(path, record)
        descriptors.append(
            {
                "id": name,
                "record_path": f"records/{name}.json",
                "record_bytes": path.stat().st_size,
                "record_sha256": sha256(path),
            }
        )
    atomic_json(root / cache.MANIFEST, {"scenes": descriptors})
    atomic_json(root / "bundle.json", {"fixture": "sealed-parent"})
    return root, descriptors


def run(tmp_path, parent, *, nodes=1, workers=1, attempt="first", timeout=30):
    roots = [str(tmp_path / "mirror-a"), str(tmp_path / "mirror-b")]

    def node(rank):
        return cache.prepare_window_cache(
            parent,
            Storage("local"),
            roots,
            tmp_path / f"node{rank}",
            views=16,
            nodes=nodes,
            node_rank=rank,
            attempt_id=attempt,
            workers=workers,
            timeout=timeout,
            interval=0.01,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        result = list(pool.map(node, range(nodes)))
    assert all(row == result[0] for row in result)
    return result[0]


def test_exact_parallel_shards_and_warm_different_node_count(tmp_path, monkeypatch):
    parent, descriptors = source(tmp_path)
    original = cache.compute_windows
    called = []

    def recording(path, descriptor, policy):
        called.append(descriptor["id"])
        return original(path, descriptor, policy)

    monkeypatch.setattr(cache, "compute_windows", recording)
    first = run(tmp_path, parent, nodes=2)
    assert sorted(called) == [d["id"] for d in descriptors]
    for descriptor in descriptors:
        assert first[descriptor["id"]] == windows_for_policy(
            cache.read_record(parent, descriptor), SIXTEEN_POLICY
        )
    called.clear()
    assert run(tmp_path, parent, nodes=3, attempt="retry") == first
    assert called == []


def test_spawn_cpu_workers_produce_exact_output(tmp_path):
    parent, descriptors = source(tmp_path, count=2)
    result = run(tmp_path, parent, workers=2)
    assert result == {
        d["id"]: windows_for_policy(cache.read_record(parent, d), SIXTEEN_POLICY)
        for d in descriptors
    }


def test_record_hash_failure_broadcasts_to_peer(tmp_path):
    parent, descriptors = source(tmp_path, count=2)
    path = parent / "manifests" / descriptors[0]["record_path"]
    path.write_text(path.read_text() + " ")
    with pytest.raises(
        (ValueError, RuntimeError), match="Parent record differs|planning failed"
    ):
        run(tmp_path, parent, nodes=2)
    failed = list(
        (tmp_path / "mirror-a" / "window-plan-exchange").rglob("failure-node0.json")
    )
    assert len(failed) == 1
    assert json.loads(failed[0].read_bytes())["status"] == "failed"


def test_missing_mirror_is_repaired_without_algorithm(tmp_path, monkeypatch):
    parent, _ = source(tmp_path, count=1)
    expected = run(tmp_path, parent)
    target = next((tmp_path / "mirror-b" / "window-plan-cache").rglob("scene0.json"))
    target.unlink()

    def no_work(*args):
        pytest.fail("Warm cache reran the window algorithm")

    monkeypatch.setattr(cache, "compute_windows", no_work)
    assert run(tmp_path, parent, attempt="repair") == expected
    assert target.exists()


def test_sealed_but_structurally_invalid_cache_rejected(tmp_path):
    parent, descriptors = source(tmp_path, count=1)
    run(tmp_path, parent)
    plan = cache.plan_identity(parent, 16)
    relative = cache._scene_path(plan, descriptors[0])
    for folder in ("mirror-a", "mirror-b", "node0"):
        path = tmp_path / folder / relative
        row = json.loads(path.read_bytes())
        row["windows"][0][1] = row["windows"][0][0]
        atomic_json(path, cache.shared._seal(row))
    with pytest.raises(ValueError, match="frame coverage"):
        run(tmp_path, parent, attempt="corrupt")


def test_graph_and_reference_order_validation(tmp_path):
    parent, descriptors = source(tmp_path, count=1)
    record = cache.read_record(parent, descriptors[0])
    windows = windows_for_policy(record, SIXTEEN_POLICY)
    reversed_windows = list(reversed(windows))
    with pytest.raises(ValueError, match="order"):
        cache.validate_windows(record, reversed_windows, SIXTEEN_POLICY)
    unsupported = copy.deepcopy(record)
    unsupported["training_pairs"].remove(windows[0][:2])
    with pytest.raises(ValueError, match="clique"):
        cache.validate_windows(unsupported, windows, SIXTEEN_POLICY)


def test_waiting_node_times_out_and_publishes_failure(tmp_path):
    parent, _ = source(tmp_path, count=0)
    with pytest.raises(TimeoutError, match="all window-plan nodes"):
        cache.prepare_window_cache(
            parent,
            Storage("local"),
            [str(tmp_path / "a"), str(tmp_path / "b")],
            tmp_path / "local",
            views=16,
            nodes=2,
            node_rank=0,
            attempt_id="timeout",
            workers=1,
            timeout=0.05,
            interval=0.01,
        )
    path = next((tmp_path / "a" / "window-plan-exchange").rglob("failure-node0.json"))
    assert json.loads(path.read_bytes())["status"] == "failed"


def test_plan_key_binds_algorithm_parent_and_policy(tmp_path, monkeypatch):
    parent, _ = source(tmp_path, count=1)
    original = cache.plan_identity(parent, 16)
    assert cache.plan_identity(parent, 8) != original
    algorithm = tmp_path / "algorithm.py"
    algorithm.write_text("original\r\n", newline="")
    monkeypatch.setattr(cache.scannet_windows, "__file__", str(algorithm))
    crlf = cache.plan_identity(parent, 16)
    algorithm.write_text("original\n", newline="")
    assert cache.plan_identity(parent, 16) == crlf
    algorithm.write_text("changed\n", newline="")
    assert cache.plan_identity(parent, 16) != crlf
    before_parent_change = cache.plan_identity(parent, 16)
    atomic_json(parent / "bundle.json", {"new": "parent"})
    assert cache.plan_identity(parent, 16) != before_parent_change


def slow_windows(*args):
    time.sleep(30)


def test_timeout_terminates_only_owned_workers(tmp_path, monkeypatch):
    parent, _ = source(tmp_path, count=2)
    previous = {p.pid for p in multiprocessing.active_children()}
    monkeypatch.setattr(cache, "compute_windows", slow_windows)
    with pytest.raises(TimeoutError, match="planning exceeded"):
        run(tmp_path, parent, workers=2, timeout=1)
    assert {p.pid for p in multiprocessing.active_children()} <= previous


def test_failure_after_complete_does_not_replace_immutable_marker(tmp_path):
    parent, _ = source(tmp_path, count=1)
    run(tmp_path, parent)
    plan, roots = (
        cache.plan_identity(parent, 16),
        [str(tmp_path / "mirror-a"), str(tmp_path / "mirror-b")],
    )
    relative = cache._exchange_path(plan, "first", 0)
    original = (tmp_path / "mirror-a" / relative).read_bytes()
    cache._publish_node(
        Storage("local"),
        roots,
        tmp_path / "node0",
        plan,
        "first",
        1,
        0,
        status="failed",
        error="late verification failure",
    )
    assert (tmp_path / "mirror-a" / relative).read_bytes() == original
    with pytest.raises(RuntimeError, match="late verification failure"):
        cache._read_nodes(
            Storage("local"), roots, tmp_path / "observer", plan, "first", 1
        )


def test_peer_gather_failure_rejects_already_validated_node(tmp_path, monkeypatch):
    parent, _ = source(tmp_path, count=2)
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    first_validated = threading.Event()
    original_read, original_publish = cache._read_scene, cache._publish_node

    def read(source, storage, roots, local, plan, descriptor):
        if local.name == "node1" and descriptor["id"] == "scene0":
            assert first_validated.wait(10), (
                "Node0 did not reach final validation barrier"
            )
            raise ValueError("Injected peer full-map verification failure")
        return original_read(source, storage, roots, local, plan, descriptor)

    def publish(storage, roots, local, plan, attempt, nodes, rank, **payload):
        result = original_publish(
            storage, roots, local, plan, attempt, nodes, rank, **payload
        )
        if rank == 0 and payload.get("status") == "validated":
            first_validated.set()
        return result

    def node(rank):
        return cache.prepare_window_cache(
            parent,
            Storage("local"),
            roots,
            tmp_path / f"node{rank}",
            views=16,
            nodes=2,
            node_rank=rank,
            attempt_id="late-failure",
            workers=1,
            timeout=20,
            interval=0.01,
        )

    monkeypatch.setattr(cache, "_read_scene", read)
    monkeypatch.setattr(cache, "_publish_node", publish)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(node, rank) for rank in range(2)]
        for future in futures:
            with pytest.raises(
                (ValueError, RuntimeError), match="full-map verification failure"
            ):
                future.result()
    assert first_validated.is_set()
