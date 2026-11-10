"""Explicit fixed-SP training integration; evaluation is separately declared SP1."""

import contextlib
import os

from fvtr.losses import reconstruction_loss


def scene_parallel_contract(config, runtime):
    size = config["model"].get("scene_parallel_size", 1)
    if type(size) is not int or size < 1 or runtime.world % size:
        raise ValueError("Fixed SP size must divide the global world")
    if size == 1:
        return None
    if config.get("evaluation", {}).get("execution") != "replicated_sp1":
        raise ValueError(
            "SP training requires explicit evaluation.execution=replicated_sp1"
        )
    return dict(
        version=2,
        size=size,
        data_parallel_world=runtime.world // size,
        attention_execution="local_query_global_kv",
        dense_reads="frame_owner_only",
        layout="contiguous_node_local",
        reference="global_frame_zero_owner",
        training_execution="fixed_scene_parallel",
        evaluation_execution="replicated_sp1",
        loss_scaling="scene_sum_backward_sum_then_global_world_ddp_average",
        logical_scenes_per_update=(runtime.world // size)
        * config["train"]["scenes_per_rank"]
        * config["train"].get("accumulation_steps", 1),
    )


def configure_scene_training(model, config, runtime):
    scene_parallel_contract(config, runtime)
    size = config["model"].get("scene_parallel_size", 1)
    if type(size) is not int or size < 1:
        raise ValueError("scene_parallel_size must be a positive integer")
    if size == 1:
        return None
    if config.get("evaluation", {}).get("execution") != "replicated_sp1":
        raise ValueError(
            "SP training requires explicit evaluation.execution=replicated_sp1"
        )
    views = config["data"].get("view_counts") or [config["data"]["views"]]
    if any(v < size or v % size for v in views):
        raise ValueError("Every training view count must be divisible by fixed SP size")
    from fvtr.parallel import create_scene_parallel

    parallel = create_scene_parallel(
        size,
        local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", min(8, runtime.world))),
        rank=runtime.rank,
        world_size=runtime.world,
    )
    model.set_scene_parallel(parallel)
    return parallel


def shard_training_batch(cpu_batch, parallel):
    if parallel is None:
        return cpu_batch
    from fvtr.parallel import shard_scene_batch

    return shard_scene_batch(cpu_batch, parallel)


def training_loss(prediction, batch, weights, *, pose_metrics, parallel):
    if parallel is None:
        return reconstruction_loss(
            prediction, batch, weights, pose_metrics=pose_metrics
        )
    from fvtr.sp_losses import reconstruction_loss_sp

    # The SP loss owns the global-world-DDP correction. Only the caller's usual
    # accumulation divisor is needed; never multiply or divide by SP again.
    return reconstruction_loss_sp(
        prediction, batch, weights, pose_metrics=pose_metrics, parallel=parallel
    )


def evaluation_context(model, parallel):
    return (
        model.scene_parallel_disabled()
        if parallel is not None
        else contextlib.nullcontext()
    )


def scene_execution_report(parallel, runtime):
    return dict(
        scene_parallel_size=parallel.size if parallel else 1,
        scene_parallel_rank=parallel.rank if parallel else 0,
        data_parallel_rank=parallel.scene_rank if parallel else runtime.rank,
        data_parallel_world=parallel.scene_world if parallel else runtime.world,
        reference_owner_rank=parallel.reference_rank if parallel else runtime.rank,
        training_execution="fixed_scene_parallel" if parallel else "replicated_sp1",
        evaluation_execution="replicated_sp1",
        dense_frame_all_gather=False,
    )
