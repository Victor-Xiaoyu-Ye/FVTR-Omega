"""Reuse reviewed measurement evidence; never relabel it as a new measurement."""

import hashlib
import json
import math
from pathlib import Path

from compare_reconstruction import index_measurement
from paper_collection import distinct_roots

from fvtr.io.storage import join

PHASE = "control_dino_native_s3407"
MAX_BYTES = 8 * 1024**2
DINO_PIN = {
    "phase": PHASE,
    "run": "measure_paper_v18_control_dino_native_s3407_paper_20261111_01",
    "measurement_sha256": "c9e2418682a9a99dd8598c69867a67ef7db0ebcdf349b9526f2bd6168722fbce",
    "proof_sha256": "fb5be4dc497c170d8356f12e17d37f7f5f40a0390b2e92993971ce3959c32903",
    "checkpoint_sha256": "d1283d507fed5d8b27d54451a25864179b6b5bd4e4a9dc66ea5b312ceb4eabc1",
    "step": 2000,
    "world": 24,
    "nodes": 3,
}
POOL4_SUITE = "paper_20261111_02"
POOL4_PIN = {
    "phase": "control_dino_pool4_s3407",
    "run": "measure_paper_v18_control_dino_pool4_s3407_paper_20261112_controls_01",
    "measurement_sha256": "2cffb58a087234f8e45befeaf13520ecb1019026f20191e991cf7a1a80b50cfc",
    "proof_sha256": "facf2d86fdd9d61bf271e0f256366d46208e76645ff8c4cf7c629ec6ddef7574",
    "checkpoint_sha256": "c23c5353f523bb9d602e28cb9cbcd17f9236dea63062149b4107222dd1570cd8",
    "step": 2000,
    "world": 24,
    "nodes": 3,
}


def followup_pins(suite, reuse_pool4=False):
    """Additional historical arms require explicit, suite-bound selection."""
    pins = {PHASE: DINO_PIN}
    if reuse_pool4:
        if suite != POOL4_SUITE:
            raise ValueError(f"Reviewed pool4 belongs to suite {POOL4_SUITE}")
        pins[POOL4_PIN["phase"]] = POOL4_PIN
    return pins


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def proof_names(world, nodes):
    names = []
    for rank in range(world):
        prefix = "" if rank == 0 else f"workers/rank{rank}/"
        names.extend(
            prefix + name for name in ("rank_status.json", "publication_status.json")
        )
    return names + [f"launcher/node{node}/exit.json" for node in range(nodes)]


def proof_digest(files):
    return _sha(_json_bytes({name: _sha(raw.encode()) for name, raw in files.items()}))


def _timestamp(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("Invalid historical completion timestamp")
    return value


def _validate(raw, evidence, source, pin):
    if _sha(raw) != pin["measurement_sha256"]:
        raise ValueError("Historical measurement differs from the reviewed SHA256")
    if (
        evidence.get("schema") != "fvtr-paper-history-v1"
        or evidence.get("pin") != pin
        or evidence.get("source_root") != source
        or evidence.get("reused") is not True
        or evidence.get("new_measurement") is not False
    ):
        raise ValueError("Historical measurement provenance differs")
    files = evidence["source_files"]
    if (
        set(files) != set(proof_names(pin["world"], pin["nodes"]))
        or proof_digest(files) != pin["proof_sha256"]
    ):
        raise ValueError(
            "Historical completion evidence differs from the reviewed SHA256"
        )
    document = json.loads(raw)
    index_measurement(document)
    identity = document["model_identity"]
    if (
        document["environment"]["rank"] != 0
        or document["environment"]["world_size"] != pin["world"]
        or identity.get("kind") != "trained_checkpoint"
        or identity.get("step") != pin["step"]
        or identity.get("sha256") != pin["checkpoint_sha256"]
        or not document.get("quality_enabled")
    ):
        raise ValueError("Historical measurement checkpoint/topology differs")
    statuses = []
    for rank in range(pin["world"]):
        prefix = "" if rank == 0 else f"workers/rank{rank}/"
        status = json.loads(files[prefix + "rank_status.json"])
        receipt = json.loads(files[prefix + "publication_status.json"])
        destinations = receipt.get("destinations", [])
        if (
            status.get("rank") != rank
            or status.get("status") != "complete"
            or receipt.get("status") != "synced"
            or receipt.get("errors") != []
            or len(set(destinations)) != 2
            or _timestamp(receipt["unix_time"]) < _timestamp(status["unix_time"])
        ):
            raise ValueError(f"Historical rank {rank} is not complete/published")
        statuses.append(status["unix_time"])
    per_node = pin["world"] // pin["nodes"]
    for node in range(pin["nodes"]):
        launcher = json.loads(files[f"launcher/node{node}/exit.json"])
        if launcher.get("exit_code") != 0 or _timestamp(launcher["unix_time"]) < max(
            statuses[node * per_node : (node + 1) * per_node]
        ):
            raise ValueError(f"Historical node {node} has no successful launcher exit")
    return document


def _publish(storage, paths, local, payloads):
    # Existing conflicting bytes are never overwritten, even if the other copy is absent.
    missing = []
    for root in paths:
        for name, payload in payloads.items():
            path = join(root, name)
            if storage.object_size(path) is None:
                missing.append((name, path))
            elif storage.read_bytes(path, max_bytes=MAX_BYTES) != payload:
                raise ValueError(f"Historical evidence destination conflicts: {path}")
    for name, path in missing:
        storage.copy(str(local / name), path)
    for root in paths:
        for name, payload in payloads.items():
            if storage.read_bytes(join(root, name), max_bytes=MAX_BYTES) != payload:
                raise OSError(
                    f"Historical evidence publication readback differs: {root}/{name}"
                )


def reuse_dino(storage, owner_runs_root, local_dir, destinations, *, pin=None):
    """Publish pinned small evidence to report/history, keeping original timing intact.

    Source receipts describe the previous allocation. The new dual copy is an
    evidence archive, not a claim that its original platform URI was reverified.
    Local/published archives avoid rereading 51 source status files per phase;
    every reuse still checks pinned raw document/proof hashes and both targets.
    """
    pin = dict(DINO_PIN if pin is None else pin)
    if pin["nodes"] < 1 or pin["world"] < pin["nodes"] or pin["world"] % pin["nodes"]:
        raise ValueError("Invalid historical measurement topology")
    distinct_roots(destinations)
    source = join(owner_runs_root, pin["run"])
    targets = destinations
    local = Path(local_dir)
    local.mkdir(parents=True, exist_ok=True)
    names = ("measurement.json", "provenance.json")
    if all((local / name).is_file() for name in names):
        payloads = {name: (local / name).read_bytes() for name in names}
    else:
        payloads = None
        for target in targets:
            if all(
                storage.object_size(join(target, name)) is not None for name in names
            ):
                payloads = {
                    name: storage.read_bytes(join(target, name), max_bytes=MAX_BYTES)
                    for name in names
                }
                break
        if payloads is None:
            raw = storage.read_bytes(
                join(source, "measurement.json"), max_bytes=MAX_BYTES
            )
            if _sha(raw) != pin["measurement_sha256"]:
                raise ValueError(
                    "Historical measurement differs from the reviewed SHA256"
                )
            files = {
                name: storage.read_bytes(
                    join(source, name), max_bytes=MAX_BYTES
                ).decode("utf-8")
                for name in proof_names(pin["world"], pin["nodes"])
            }
            evidence = {
                "schema": "fvtr-paper-history-v1",
                "reused": True,
                "new_measurement": False,
                "pin": pin,
                "source_root": source,
                "source_files": files,
                "interpretation": "Original timing/quality and completion receipts are reused unchanged. "
                "These two report copies archive historical evidence; the previous allocation's "
                "platform OBS URI is unknown and was not independently reread. "
                "No checkpoint, point cloud, or GPU measurement was copied or executed.",
            }
            payloads = {
                "measurement.json": raw,
                "provenance.json": _json_bytes(evidence),
            }
    if any(len(payload) > MAX_BYTES for payload in payloads.values()):
        raise ValueError("Historical evidence exceeds the JSON read limit")
    evidence = json.loads(payloads["provenance.json"])
    document = _validate(payloads["measurement.json"], evidence, source, pin)
    for name, payload in payloads.items():
        (local / name).write_bytes(payload)
    _publish(storage, targets, local, payloads)
    return document, {
        "status": "verified_reuse",
        "reused": True,
        "new_measurement": False,
        "run": pin["run"],
        "source_root": source,
        "measurement_sha256": pin["measurement_sha256"],
        "proof_sha256": pin["proof_sha256"],
        "available_copies": 2,
        "copies": [
            {"root": root, "state": "verified_evidence_archive"} for root in targets
        ],
        "provenance_file": "provenance.json",
    }
