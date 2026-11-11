"""Inspect publication copies and synchronize paper reports across allocations."""

import hashlib
import json
import math
import time
from pathlib import Path

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import join


def distinct_roots(roots):
    normalized = [
        root.rstrip("/") if root.startswith("obs://") else str(Path(root).resolve())
        for root in roots
    ]
    if len(normalized) != 2 or len(set(normalized)) != 2:
        raise ValueError("Paper collection requires two independent destinations")


def optional_json(storage, path):
    # Do not turn permission/transport/invalid-JSON failures into absent objects.
    if storage.object_size(path) is None:
        return None
    return json.loads(storage.read_control(path))


def inspect_measurement(storage, roots, run):
    """Return a document only when BOTH current roots contain the same result."""
    copies, documents = [], []
    for root in roots:
        uri = join(root, run)
        row = {"root": uri, "status_path": join(uri, "rank_status.json")}
        copies.append(row)
        status = optional_json(storage, row["status_path"])
        if status is None:
            row["state"] = "missing_status"
            continue
        row["run_status"] = status.get("status")
        if row["run_status"] not in ("complete", "capacity_limited"):
            row["state"] = "incomplete"
            continue
        name = (
            "capacity_limit.json"
            if row["run_status"] == "capacity_limited"
            else "measurement.json"
        )
        row["document_path"] = join(uri, name)
        document = optional_json(storage, row["document_path"])
        if document is None:
            row["state"] = "missing_document"
            continue
        if (
            document.get("schema") != "fvtr-reconstruction-measurement-v1"
            or document.get("status") != row["run_status"]
        ):
            raise ValueError(f"Invalid paper measurement identity: {row}")
        payload = json.dumps(document, sort_keys=True, allow_nan=False).encode()
        row.update(state="available", sha256=hashlib.sha256(payload).hexdigest())
        documents.append(document)
    evidence = {"run": run, "copies": copies, "available_copies": len(documents)}
    if len(documents) == 2:
        equal = documents[0] == documents[1]
        evidence["status"] = "verified" if equal else "conflicting_copies"
        return (documents[0] if equal else None), evidence
    evidence["status"] = "pending_publication" if documents else "pending"
    return None, evidence


def _publish_marker(storage, roots, local, marker):
    atomic_json(local, marker)
    errors = []
    for root in roots:
        path = join(root, "result.json")
        try:
            storage.copy(str(local), path)
            if json.loads(storage.read_control(path)) != marker:
                raise OSError("Paper collection marker readback differs")
        except Exception as exc:  # noqa: BLE001 - attempt both destinations independently.
            errors.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
    if errors:
        raise OSError(f"Paper collection marker publication failed: {errors}")


def synchronized_collect(
    action,
    storage,
    destinations,
    local,
    identity,
    node,
    nodes,
    world,
    timeout=7200,
    *,
    poll_seconds=5,
):
    """All nodes wait for node0's dual-published report, including its failures."""
    from wait_launch_ready import wait_ready

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Paper collection timeout must be positive and finite")
    if nodes < 1 or not 0 <= node < nodes or world < nodes or world % nodes:
        raise ValueError("Invalid paper collection topology")
    distinct_roots(destinations)
    local = Path(local)
    roots = [
        join(root, "collection-sync", identity["attempt"], identity["phase"])
        for root in destinations
    ]
    # Same fresh attempt policy as preparation. Old successful markers cannot
    # authorize a new invocation; every node must enter before node0 collects.
    wait_ready(
        storage,
        join(roots[0], "ready"),
        node,
        nodes,
        world,
        local / "ready.json",
        timeout,
    )
    expected = dict(identity, nodes=nodes, world=world)
    if node == 0:
        try:
            report = action()
            marker = dict(
                expected,
                status="complete",
                report_status=report["status"],
                report_sha256=hashlib.sha256(
                    json.dumps(report, sort_keys=True, allow_nan=False).encode()
                ).hexdigest(),
            )
            _publish_marker(storage, roots, local / "result.json", marker)
        except Exception as exc:
            marker = dict(
                expected, status="failed", error=f"{type(exc).__name__}: {exc}"
            )
            try:
                _publish_marker(storage, roots, local / "result.json", marker)
            except Exception as publish_error:  # noqa: BLE001 - keep original failure.
                print(
                    f"Paper collection failure broadcast: {publish_error}", flush=True
                )
            raise
    deadline = time.monotonic() + timeout
    while True:
        found = []
        for root in roots:
            marker = optional_json(storage, join(root, "result.json"))
            if marker is None:
                continue
            if any(marker.get(key) != value for key, value in expected.items()):
                raise ValueError("Paper collection synchronization identity differs")
            if marker.get("status") == "failed":
                raise RuntimeError(
                    f"Paper collection failed on node0: {marker['error']}"
                )
            if marker.get("status") != "complete":
                raise ValueError("Invalid paper collection synchronization status")
            found.append(marker)
        if len(found) == 2:
            if found[0] != found[1]:
                raise ValueError("Paper collection synchronization copies differ")
            atomic_json(local / "result.json", found[0])
            return found[0]
        if time.monotonic() >= deadline:
            raise TimeoutError("Paper report was not published on both destinations")
        time.sleep(poll_seconds)
