"""Immutable attempt snapshots and independently verified publication."""

import hashlib
import json
import time
import uuid
from pathlib import Path

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import join


def publish(storage, local, roots, relative, value):
    if len({str(root).rstrip("/") for root in roots}) != 2:
        raise ValueError("DTU requires two distinct publication destinations")
    path = Path(local) / "publication" / (uuid.uuid4().hex + ".json")
    atomic_json(path, value)
    expected = sha256(path)
    errors, destinations = [], []
    for root in roots:
        target = join(root, relative)
        try:
            storage.copy(str(path), target)
            # Fresh control read also detects MemArts cached mutable snapshots.
            raw = storage.read_control(target)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise OSError("DTU publication readback SHA differs")
            destinations.append({"uri": target, "sha256": expected, "bytes": len(raw)})
        except Exception as exc:  # noqa: BLE001 -- verify the second destination independently.
            errors.append({"path": target, "error": f"{type(exc).__name__}: {exc}"})
    if errors:
        raise OSError(f"DTU double publication failed: {errors}")
    # Platform outputs can be node-local mounts. The writer proves its own two
    # reads, then commits an immutable owner snapshot. Peers read that proof;
    # they never try to read another node's /home/... output mount.
    snapshot = join(roots[0], ".metadata", expected + ".json")
    storage.copy(str(path), snapshot)
    if storage.checksum(snapshot) != {"sha256": expected, "bytes": path.stat().st_size}:
        raise OSError("DTU immutable control snapshot readback differs")
    proof = {
        "schema": "fvtr-dtu-publication-commit-v1",
        "relative": relative,
        "snapshot": snapshot,
        "sha256": expected,
        "bytes": path.stat().st_size,
        "destinations": destinations,
        "verified_by": "writing_node_readback",
    }
    atomic_json(path, proof)
    target = join(roots[0], relative + ".commit.json")
    storage.copy(str(path), target)
    if storage.read_control(target) != path.read_bytes():
        raise OSError("DTU owner commit readback differs")
    path.unlink(missing_ok=True)


def read_pair(storage, roots, relative):
    """Read shared-owner commit proof, not two live cross-node platform reads."""
    target = join(roots[0], relative + ".commit.json")
    try:
        proof = json.loads(storage.read_control(target))
    except FileNotFoundError:
        return None
    except OSError as exc:
        # Native SDK Storage._checked has this exact encoding; the isolated
        # MoXing reader already normalizes 404 to FileNotFoundError.
        if str(exc).startswith("OBS status=404, code="):
            return None
        raise
    destinations = proof.get("destinations", [])
    if (
        proof.get("schema") != "fvtr-dtu-publication-commit-v1"
        or proof.get("relative") != relative
        or len(destinations) != 2
        or len({d["uri"] for d in destinations}) != 2
        or destinations[0]["uri"] != join(roots[0], relative)
        or proof.get("verified_by") != "writing_node_readback"
        or any(
            d["sha256"] != proof["sha256"] or d["bytes"] != proof["bytes"]
            for d in destinations
        )
        or proof.get("snapshot")
        != join(roots[0], ".metadata", proof["sha256"] + ".json")
    ):
        raise ValueError("Invalid DTU double-publication commit proof")
    raw = storage.read_bytes(proof["snapshot"])
    if hashlib.sha256(raw).hexdigest() != proof["sha256"] or len(raw) != proof["bytes"]:
        raise ValueError("DTU committed snapshot differs")
    return json.loads(raw)


def publish_file(storage, roots, path, relative):
    """Persist immutable predictions/previews, with streamed SHA verification."""
    path = Path(path)
    expected = {"sha256": sha256(path), "bytes": path.stat().st_size}
    receipts, errors = [], []
    for root in roots:
        target = join(root, relative)
        try:
            existing = storage.object_size(target)
            if existing is not None:
                if storage.checksum(target) != expected:
                    raise ValueError(f"Immutable DTU artifact differs: {target}")
            else:
                storage.copy(str(path), target)
                if storage.checksum(target) != expected:
                    raise OSError(f"DTU artifact readback differs: {target}")
            receipts.append({"uri": target, **expected})
        except Exception as exc:  # noqa: BLE001 -- both destinations must be attempted.
            errors.append({"uri": target, "error": f"{type(exc).__name__}: {exc}"})
    if errors:
        raise OSError(f"DTU artifact double publication failed: {errors}")
    return receipts


def wait_nodes(storage, roots, attempt, phase, nodes, timeout=3600):
    deadline = time.monotonic() + timeout
    pending = set(range(nodes))
    reports = {}
    while pending:
        for node in range(nodes):
            fatal = read_pair(
                storage, roots, f"attempts/{attempt}/fatal/node{node}.json"
            )
            if fatal:
                raise RuntimeError(f"DTU preparation failed on node {node}: {fatal}")
        for node in sorted(pending):
            report = read_pair(
                storage, roots, f"attempts/{attempt}/{phase}/node{node}.json"
            )
            if report is None or report["status"] == "running":
                continue
            if report["status"] != "complete":
                raise RuntimeError(f"DTU {phase} failed on node {node}: {report}")
            reports[node] = report
            pending.remove(node)
        if not pending:
            break
        print(f"DTU {phase}: waiting for nodes {sorted(pending)}", flush=True)
        if time.monotonic() > deadline:
            raise TimeoutError(f"DTU {phase} timeout; missing nodes {sorted(pending)}")
        time.sleep(15)
    return reports
