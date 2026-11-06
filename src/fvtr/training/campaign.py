"""Read-only promotion checks between fresh processes of the same experiment."""

import json
import math
import time

from fvtr.io.storage import join
from .evaluation_specs import contract_evaluations, quality_metrics


class PromotionRejected(ValueError):
    """A completed pilot is unsuitable for promotion; waiting cannot repair it."""


def _finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def assess_metrics(rows, step, contract, resources, elapsed_seconds):
    training = [r for r in rows if r.get("phase") == "train"]
    if [r["step"] for r in training] != list(range(1, step + 1)):
        raise ValueError("Training history is missing or duplicates optimizer steps")
    required = (
        "loss",
        "gradient_norm",
        "DI_throughput",
        "seconds",
        "data_seconds",
        "depth_absrel",
    )
    if contract.get("schema") in (
        "fvtr-training-v8",
        "fvtr-training-v9",
        "fvtr-training-v10",
        "fvtr-training-v11",
        "fvtr-training-v12",
    ):
        required += quality_metrics(contract["train"], contract["views"])[1:]
    else:
        required += ("camera_relative_rotation_deg", "scene_point_l1")
    group_names = [g["name"] for g in contract["train"]["parameter_groups"]]
    required += tuple("gradient_norm_" + name for name in group_names)
    for row in training:
        if any(not _finite(row.get(k)) for k in required):
            raise ValueError(
                f"Missing or nonfinite pilot telemetry at step {row['step']}"
            )
        if row["seconds"] <= 0 or row["DI_throughput"] <= 0:
            raise ValueError("Invalid timing or throughput")
    seen_views = {r["views_per_scene"] for r in training}
    expected_views = contract.get("view_counts") or [contract.get("views", 2)]
    if seen_views != set(expected_views):
        raise ValueError("Pilot did not exercise every configured view count")
    if any(
        not any(r["gradient_norm_" + name] > 0 for r in training)
        for name in group_names
    ):
        raise ValueError(
            "A trainable module had no nonzero gradient throughout the pilot"
        )
    memory = max(r.get("peak_reserved_fraction", 0) for r in training)
    if memory > contract["longrun"]["max_device_memory_fraction"]:
        raise ValueError("Pilot exceeded the device memory margin")
    # Ignore first-use compilation when assessing online read starvation.
    tail = training[max(4, step - 500) :]
    if not tail:
        raise ValueError("Pilot is too short for a steady-state estimate")
    seconds = sum(r["seconds"] for r in tail)
    wait_fraction = sum(r["data_seconds"] for r in tail) / seconds
    report = dict(
        step=step,
        views=sorted(seen_views),
        peak_reserved_fraction=memory,
        data_wait_fraction=wait_fraction,
        weighted_DI_throughput=sum(r["DI_throughput"] * r["seconds"] for r in tail)
        / seconds,
    )
    if step >= 1000:
        if wait_fraction > 0.70:
            raise ValueError(
                f"Online data wait exceeds 70%: {wait_fraction:.1%}; optimize input before the long run"
            )
        quality = {}
        regressions = []
        for phase, quality_names in contract_evaluations(contract):
            starts = [r for r in rows if r.get("phase") == phase and r["step"] == 0]
            ends = [r for r in rows if r.get("phase") == phase and r["step"] == step]
            if len(starts) != 1 or len(ends) != 1:
                raise ValueError(f"Missing initial or soak evaluation: {phase}")
            start, end = starts[0], ends[0]
            for metric in quality_names:
                if not _finite(start.get(metric)) or not _finite(end.get(metric)):
                    raise ValueError(
                        f"Missing/nonfinite soak quality: {phase}/{metric}"
                    )
                if end[metric] > 1.10 * start[metric]:
                    if contract["schema"] not in (
                        "fvtr-training-v11",
                        "fvtr-training-v12",
                    ):
                        raise ValueError(
                            f"Soak quality regressed by over 10%: {phase}/{metric}"
                        )
                    regressions.append(f"{phase}/{metric}")
            quality[phase] = {key: end[key] for key in quality_names}
        remaining = contract["train"]["steps"] - step
        # Elapsed wall includes reload, validation and publication; use a 25% buffer.
        measured_seconds = sum(r["seconds"] for r in training[64:])
        measured_seconds += sum(
            r.get("eval_seconds", 0)
            for r in rows
            if r["step"] == step and r.get("phase", "").startswith("val")
        )
        forecast_days = (
            1.25
            * max(elapsed_seconds, measured_seconds)
            * remaining
            / (step - 64)
            / 86400
        )
        if elapsed_seconds <= 0 or not math.isfinite(forecast_days):
            raise ValueError("Invalid elapsed time for the training forecast")
        report.update(quality=quality, estimated_remaining_days=forecast_days)
        if contract["schema"] in ("fvtr-training-v11", "fvtr-training-v12"):
            report.update(
                quality_status="regressed" if regressions else "within_guard",
                quality_regressions=regressions,
                automatic_model_promotion=False,
            )
    report["estimated_checkpoint_bytes"] = max(
        r["estimated_checkpoint_bytes"] for r in resources
    )
    report["estimated_remote_checkpoint_bytes_per_destination"] = (
        math.ceil(contract["train"]["steps"] / contract["train"]["save_every"]) + 3
    ) * report["estimated_checkpoint_bytes"]
    return report


def read_gate(storage, roots, step, world, elapsed_seconds):
    if len(set(roots)) != 2:
        raise ValueError("Promotion requires two independent output destinations")

    def read(root, name):
        return json.loads(storage.read_control(join(root, name)))

    pointers, contracts, all_resources, metrics = [], [], [], None
    for root in roots:
        pointer = read(root, "latest.json")
        if pointer["step"] != step:
            raise ValueError(f"Checkpoint has not reached gate step {step}: {root}")
        if storage.object_size(join(root, pointer["path"])) != pointer["bytes"]:
            raise ValueError("Published checkpoint object size differs")
        pointers.append(pointer)
        run = read(root, "run.json")
        contracts.append(run["contract_sha256"])
        contract = run["contract"]
        if contract["world_size"] != world or contract["schema"] not in (
            "fvtr-training-v7",
            "fvtr-training-v8",
            "fvtr-training-v9",
            "fvtr-training-v10",
            "fvtr-training-v11",
            "fvtr-training-v12",
        ):
            raise ValueError("Pilot world size or longrun contract differs")
        for rank in range(world):
            prefix = "" if rank == 0 else f"workers/rank{rank}/"
            status = read(root, prefix + "rank_status.json")
            receipt = read(root, prefix + "publication_status.json")
            rank_run = read(root, prefix + "run.json")
            if (
                status["rank"] != rank
                or status["step"] != step
                or status["status"]
                != (
                    "complete"
                    if contract["schema"]
                    in (
                        "fvtr-training-v9",
                        "fvtr-training-v10",
                        "fvtr-training-v11",
                        "fvtr-training-v12",
                    )
                    and step == contract["train"]["steps"]
                    else "paused"
                )
                or receipt["status"] != "synced"
                or receipt.get("errors")
                or receipt["unix_time"] < status["unix_time"]
                or rank_run["contract_sha256"] != run["contract_sha256"]
            ):
                raise ValueError(
                    f"Rank {rank} has no matching completed/published pilot receipt"
                )
            if step >= 1000:
                resume = read(root, prefix + "resume_receipt.json")
                if (
                    not 64
                    <= resume["step"]
                    <= (step - 1 if contract["schema"] == "fvtr-training-v12" else 1000)
                    or resume["contract_sha256"] != run["contract_sha256"]
                ):
                    raise ValueError(
                        f"Rank {rank} did not restore within the pilot/soak sequence"
                    )
            all_resources.append(read(root, prefix + "resources.json"))
        raw_metrics = storage.read_control(join(root, "metrics.jsonl"))
        if metrics is not None and raw_metrics != metrics:
            raise ValueError("Output destinations have different metric histories")
        metrics = raw_metrics
    if pointers[0] != pointers[1] or contracts[0] != contracts[1]:
        raise ValueError("Destinations disagree on the checkpoint to promote")
    rows = [json.loads(line) for line in metrics.splitlines() if line.strip()]
    try:
        assessment = assess_metrics(
            rows, step, contract, all_resources, elapsed_seconds
        )
    except ValueError as exc:
        raise PromotionRejected(str(exc)) from exc
    return dict(
        schema="fvtr-longrun-gate-v1",
        status="passed",
        world=world,
        checkpoint=pointers[0],
        contract_sha256=contracts[0],
        checked_unix=time.time(),
        **assessment,
    )


def exchange_gate(storage, root, report, node_rank, nodes, local, timeout=1800):
    """All nodes finish their read checks before any may start another torchrun."""
    from pathlib import Path
    from fvtr.io.artifacts import atomic_json

    if not 0 <= node_rank < nodes or report["world"] % nodes:
        raise ValueError("Gate topology differs")
    local = Path(local)
    identity = dict(
        step=report["step"],
        nodes=nodes,
        world=report["world"],
        checkpoint=report["checkpoint"],
        contract_sha256=report["contract_sha256"],
    )
    marker = local.with_name(local.stem + "-exchange.json")
    atomic_json(marker, dict(identity, node_rank=node_rank))
    uri = join(root, f"step{report['step']}", f"node{node_rank}.json")
    storage.copy(str(marker), uri)
    if json.loads(storage.read_control(uri)) != dict(identity, node_rank=node_rank):
        raise IOError("Gate exchange readback differs")
    deadline = time.monotonic() + timeout
    while True:
        errors = []
        for rank in range(nodes):
            try:
                other = json.loads(
                    storage.read_control(
                        join(root, f"step{report['step']}", f"node{rank}.json")
                    )
                )
                if other != dict(identity, node_rank=rank):
                    raise ValueError("Gate checkpoint/topology consensus differs")
            except Exception as exc:
                errors.append(str(exc))
        if not errors:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Gate nodes did not all finish: {errors}")
        time.sleep(10)
