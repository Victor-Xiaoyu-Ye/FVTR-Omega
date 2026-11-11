"""Verify a finished run before a suite starts its next experiment."""

import hashlib
import json
import math
import time

from fvtr.io.artifacts import validate_checkpoint_pointer
from fvtr.io.storage import join
from .evaluation_specs import contract_evaluations


def _sha(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _timestamp(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Invalid completion timestamp")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid completion timestamp")
    return value


def read_complete(storage, roots, world, nodes):
    """Check metadata/size and Publisher's durable SHA-verification receipts.

    This deliberately does not download and rehash multi-GB checkpoints. The
    training Publisher verifies their bytes/SHA before publishing the pointers.
    """
    if len(roots) != 2 or len({r.rstrip("/") for r in roots}) != 2:
        raise ValueError("Completion requires two independent output destinations")
    if (
        type(world) is not int
        or type(nodes) is not int
        or nodes < 1
        or world < nodes
        or world % nodes
    ):
        raise ValueError("Invalid completion topology")

    def read(root, name):
        return json.loads(storage.read_control(join(root, name)))

    identity, metrics = None, None
    for root in roots:
        run = read(root, "run.json")
        contract = run["contract"]
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        step = contract["train"]["steps"]
        source = run.get("source_tree", {})
        if (
            contract.get("schema")
            not in (
                "fvtr-training-v7",
                "fvtr-training-v8",
                "fvtr-training-v9",
                "fvtr-training-v10",
                "fvtr-training-v11",
                "fvtr-training-v12",
            )
            or contract.get("world_size") != world
            or run.get("contract_sha256") != digest
            or type(step) is not int
            or step < 1
            or not _sha(source.get("sha256"))
            or source.get("version") != 1
            or type(source.get("files")) is not int
            or source["files"] < 1
        ):
            raise ValueError("Completion contract or source identity differs")
        pointer = validate_checkpoint_pointer(read(root, "final.json"), digest)
        latest = validate_checkpoint_pointer(read(root, "latest.json"), digest)
        if pointer != latest or pointer["step"] != step:
            raise ValueError("Final/latest checkpoint has not reached configured steps")
        if storage.object_size(join(root, pointer["path"])) != pointer["bytes"]:
            raise ValueError("Published final checkpoint object size differs")
        current = dict(
            step=step, checkpoint=pointer, contract_sha256=digest, source_tree=source
        )
        if identity is not None and current != identity:
            raise ValueError("Destinations disagree on the completed run")
        identity = current
        status_times = []
        for rank in range(world):
            prefix = "" if rank == 0 else f"workers/rank{rank}/"
            rank_run = read(root, prefix + "run.json")
            status = read(root, prefix + "rank_status.json")
            receipt = read(root, prefix + "publication_status.json")
            status_time = _timestamp(status["unix_time"])
            if (
                rank_run.get("rank") != rank
                or rank_run.get("world") != world
                or rank_run.get("contract") != contract
                or rank_run.get("contract_sha256") != digest
                or rank_run.get("source_tree") != source
                or status.get("rank") != rank
                or status.get("step") != step
                or status.get("status") != "complete"
                or receipt.get("status") != "synced"
                or receipt.get("errors") != []
                or _timestamp(receipt["unix_time"]) < status_time
                or status_time < _timestamp(rank_run["session_started_unix"])
                or receipt.get("verification")
                != "checkpoint bytes and SHA256 verified after copy; pointers published last"
            ):
                raise ValueError(f"Rank {rank} has no matching completion/publication")
            status_times.append(status_time)
        per_node = world // nodes
        for node in range(nodes):
            receipt = read(root, f"launcher/node{node}/exit.json")
            if (
                type(receipt.get("exit_code")) is not int
                or receipt["exit_code"] != 0
                or _timestamp(receipt["unix_time"])
                < max(status_times[node * per_node : (node + 1) * per_node])
            ):
                raise ValueError(f"Node {node} has no successful final launcher exit")
        raw_metrics = storage.read_control(join(root, "metrics.jsonl"))
        if metrics is not None and raw_metrics != metrics:
            raise ValueError("Output destinations have different metric histories")
        metrics = raw_metrics

    rows = [json.loads(line) for line in metrics.splitlines() if line.strip()]
    training = [r for r in rows if r.get("phase") == "train"]
    if [r.get("step") for r in training] != list(range(1, identity["step"] + 1)):
        raise ValueError("Completed training history is missing or duplicates steps")
    for phase, metric_names in contract_evaluations(contract):
        final = [r for r in rows if r.get("phase") == phase and r.get("step") == step]
        if len(final) != 1:
            raise ValueError(f"Missing or duplicate final evaluation: {phase}")
        for metric in metric_names:
            value = final[0].get(metric)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Missing or nonfinite final evaluation: {phase}/{metric}"
                )
    return dict(
        schema="fvtr-run-completion-v1",
        status="passed",
        world=world,
        nodes=nodes,
        checked_unix=time.time(),
        verification="pointer metadata, object size and Publisher SHA receipts; no fresh checkpoint rehash",
        **identity,
    )


def read_measurement_complete(
    storage, roots, world, nodes, *, allow_capacity_limit=False
):
    """All measurement replicas and launcher exits must be durably published."""
    if len(set(roots)) != 2 or nodes < 1 or world < nodes or world % nodes:
        raise ValueError("Invalid measurement completion destinations/topology")

    def read(root, name):
        return json.loads(storage.read_control(join(root, name)))

    expected = None
    for root in roots:
        times = []
        for rank in range(world):
            prefix = "" if rank == 0 else f"workers/rank{rank}/"
            status = read(root, prefix + "rank_status.json")
            limited = (
                status.get("status") == "capacity_limited" and allow_capacity_limit
            )
            result = read(
                root,
                prefix + ("capacity_limit.json" if limited else "measurement.json"),
            )
            receipt = read(root, prefix + "publication_status.json")
            identity = result["model_identity"]
            native = identity.get("kind") == "pretrained_base"
            if native:
                hashes = identity.get("base_hashes", {})
                if (
                    result["config"]["model"]["name"] != "omega_reference"
                    or hashes != result.get("base_hashes")
                    or not all(
                        _sha(hashes.get(k)) for k in ("encoder_sha256", "omega_sha256")
                    )
                    or hashes["encoder_sha256"] != hashes["omega_sha256"]
                ):
                    raise ValueError("Invalid native Omega measurement identity")
                identity = dict(
                    step=0,
                    sha256=hashes["omega_sha256"],
                    contract_sha256=hashlib.sha256(
                        json.dumps(
                            {"kind": "pretrained_base", "base_hashes": hashes},
                            sort_keys=True,
                        ).encode()
                    ).hexdigest(),
                )
            if limited and (
                not native
                or not result.get("errors")
                or not any(row is not None for row in result["errors"])
                or any(
                    row is not None and row.get("device_oom") is not True
                    for row in result["errors"]
                )
            ):
                raise ValueError("Capacity limit lacks device OOM evidence")
            if (
                result.get("schema") != "fvtr-reconstruction-measurement-v1"
                or result.get("status")
                != ("capacity_limited" if limited else "complete")
                or result["environment"]["rank"] != rank
                or result["environment"]["world_size"] != world
                or status.get("rank") != rank
                or status.get("status")
                != ("capacity_limited" if limited else "complete")
                or receipt.get("status") != "synced"
                or receipt.get("errors") != []
                or _timestamp(receipt["unix_time"]) < _timestamp(status["unix_time"])
                or not _sha(identity.get("sha256"))
                or not _sha(identity.get("contract_sha256"))
                or sorted(
                    (r if limited else r["environment"])["rank"]
                    for r in result["all_ranks"]
                )
                != list(range(world))
            ):
                raise ValueError(f"Measurement rank {rank} is not complete/published")
            digest = hashlib.sha256(
                json.dumps(result["all_ranks"], sort_keys=True).encode()
            ).hexdigest()
            current = dict(
                outcome="capacity_limited" if limited else "complete",
                step=identity["step"],
                sha256=identity["sha256"],
                contract_sha256=identity["contract_sha256"],
                measurement_sha256=digest,
            )
            if expected is not None and expected != current:
                raise ValueError("Measurement ranks/destinations disagree")
            expected = current
            times.append(status["unix_time"])
        per_node = world // nodes
        for node in range(nodes):
            launcher = read(root, f"launcher/node{node}/exit.json")
            if launcher.get("exit_code") != 0 or _timestamp(
                launcher["unix_time"]
            ) < max(times[node * per_node : (node + 1) * per_node]):
                raise ValueError(
                    f"Measurement node {node} has no successful launcher exit"
                )
    return dict(
        schema="fvtr-measurement-completion-v1",
        status="passed",
        world=world,
        nodes=nodes,
        step=expected["step"],
        contract_sha256=expected["contract_sha256"],
        checkpoint=expected,
        checked_unix=time.time(),
    )
