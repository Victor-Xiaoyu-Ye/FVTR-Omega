"""Fixed, contiguous node-local scene parallelism (one scene per SP group)."""

import os
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SceneParallelContext:
    size: int = 1
    rank: int = 0
    scene_rank: int = 0
    scene_world: int = 1
    global_rank: int = 0
    world_size: int = 1
    local_world_size: int = 1
    ranks: tuple[int, ...] = (0,)
    group: Any = field(default=None, repr=False, compare=False)

    @property
    def reference_rank(self):
        """GLOBAL rank owning frame zero of this scene, not always rank zero."""
        return self.ranks[0]

    def frame_slice(self, total_views):
        if type(total_views) is not int or total_views < self.size:
            raise ValueError("Scene views must be a positive integer >= SP size")
        if total_views % self.size:
            raise ValueError("Scene views must divide evenly across fixed SP ranks")
        local = total_views // self.size
        return slice(self.rank * local, (self.rank + 1) * local)


def scene_layout(sp_size, rank, world_size, local_world_size=8):
    """Validate topology without creating communicators (also for preflight)."""
    if any(type(x) is not int for x in (sp_size, rank, world_size, local_world_size)):
        raise ValueError("Parallel layout requires integer sizes and rank")
    if sp_size not in (1, 2, 4, 8):
        raise ValueError("Only fixed SP1/SP2/SP4/SP8 are supported")
    if world_size < 1 or not 0 <= rank < world_size or local_world_size < 1:
        raise ValueError("Invalid distributed world/rank/node size")
    if world_size % local_world_size or local_world_size % sp_size:
        raise ValueError(
            "World must contain complete nodes and SP must divide node size"
        )
    if local_world_size > 8:
        raise ValueError("Scene parallelism supports at most eight ranks per node")
    scene_rank = rank // sp_size
    start = scene_rank * sp_size
    ranks = tuple(range(start, start + sp_size))
    if ranks[0] // local_world_size != ranks[-1] // local_world_size:
        raise ValueError("Scene parallel groups must not cross nodes")
    return SceneParallelContext(
        size=sp_size,
        rank=rank % sp_size,
        scene_rank=scene_rank,
        scene_world=world_size // sp_size,
        global_rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        ranks=ranks,
    )


def create_scene_parallel(sp_size=1, *, local_world_size=8, rank=None, world_size=None):
    """Create SP groups in identical order on EVERY global rank, once at startup.

    DDP remains on the global world: its average combines SP contributions and
    independent data-parallel scenes. Do not wrap DDP on just this SP group.
    CPU fixtures may explicitly use smaller complete nodes (2/4 ranks).
    """
    initialized = dist.is_available() and dist.is_initialized()
    actual_rank = dist.get_rank() if initialized else 0
    actual_world = dist.get_world_size() if initialized else 1
    rank = actual_rank if rank is None else rank
    world_size = actual_world if world_size is None else world_size
    if rank != actual_rank or world_size != actual_world:
        raise ValueError("Requested parallel layout differs from initialized world")
    if not initialized and sp_size != 1:
        raise ValueError("SP>1 requires an initialized distributed process group")
    if not initialized and world_size == 1 and sp_size == 1:
        local_world_size = 1
    layout = scene_layout(sp_size, rank, world_size, local_world_size)
    if initialized:
        # Torchrun's rank layout must really match the requested physical nodes.
        # Do not silently form a cross-node group under a false local-size claim.
        if (
            "LOCAL_WORLD_SIZE" in os.environ
            and int(os.environ["LOCAL_WORLD_SIZE"]) != local_world_size
        ):
            raise ValueError("LOCAL_WORLD_SIZE differs from requested node layout")
        if (
            "LOCAL_RANK" in os.environ
            and int(os.environ["LOCAL_RANK"]) != rank % local_world_size
        ):
            raise ValueError("LOCAL_RANK differs from contiguous node-local layout")
    if sp_size == 1:
        return layout
    group = None
    # Nonmembers also participate in creation, always in the same order.
    for start in range(0, world_size, sp_size):
        ranks = list(range(start, start + sp_size))
        current = dist.new_group(ranks=ranks)
        if rank in ranks:
            group = current
    return SceneParallelContext(**{**layout.__dict__, "group": group})


_FRAME_TENSORS = (
    "images",
    "depth",
    "valid",
    "intrinsics",
    "camera_to_world",
    "frame_indices",
)


def shard_scene_batch(cpu_batch, parallel):
    """Slice collated CPU frames before device transfer, retaining global IDs.

    ``frame_ids`` follows default_collate's frame-major list of batch tuples.
    ``reference_index`` remains GLOBAL frame zero; a non-owner must never relabel
    its first local frame as the reference. No dense global tensor is retained.
    """
    images = cpu_batch["images"]
    if images.ndim != 5 or images.device.type != "cpu":
        raise ValueError("Shard a CPU [batch, views, channels, height, width] batch")
    if "scene_parallel" in cpu_batch:
        raise ValueError("Scene batch has already been sharded")
    batch_size, local_views = images.shape[:2]
    partitioned = "reader_frame_partition" in cpu_batch
    if partitioned:
        expected = torch.tensor([parallel.rank, parallel.size]).expand(batch_size, -1)
        if not torch.equal(cpu_batch["reader_frame_partition"], expected):
            raise ValueError("Reader partition differs from the active scene group")
        views = len(cpu_batch["global_frame_ids"])
    else:
        views = local_views
    selection = parallel.frame_slice(views)
    if partitioned and local_views != selection.stop - selection.start:
        raise ValueError("Owner-only reader returned the wrong local frame count")
    reference = cpu_batch.get("reference_index", 0)
    is_zero = (
        bool(torch.all(reference == 0))
        if torch.is_tensor(reference)
        else reference == 0
    )
    if not is_zero:
        raise ValueError("Fixed scene parallelism requires global reference_index=0")
    result = dict(cpu_batch)
    for key in _FRAME_TENSORS:
        if key not in cpu_batch:
            continue
        value = cpu_batch[key]
        if not torch.is_tensor(value) or value.shape[:2] != (batch_size, local_views):
            raise ValueError(f"Invalid collated per-frame tensor: {key}")
        if value.device.type != "cpu":
            raise ValueError("Shard all dense per-frame tensors before device transfer")
        # Clone releases the full-scene backing storage once the CPU batch dies.
        result[key] = value if partitioned else value[:, selection].clone()
    if "frame_ids" in cpu_batch:
        ids = cpu_batch["global_frame_ids"] if partitioned else cpu_batch["frame_ids"]
        if len(ids) != views:
            raise ValueError("Expected default_collate frame-major frame_ids")
        result["global_frame_ids"] = ids
        result["frame_ids"] = ids[selection]
        result["reference_frame_ids"] = ids[0]
    if "frame_indices" in cpu_batch:
        result["global_frame_indices"] = (
            cpu_batch["global_frame_indices"]
            if partitioned
            else cpu_batch["frame_indices"].clone()
        )
    result["global_frame_positions"] = list(range(views))
    result["local_frame_positions"] = list(range(selection.start, selection.stop))
    result["global_reference_index"] = reference
    result["local_reference_index"] = 0 if parallel.rank == 0 else -1
    result["scene_parallel"] = {
        "size": parallel.size,
        "rank": parallel.rank,
        "scene_rank": parallel.scene_rank,
        "global_views": views,
        "frame_start": selection.start,
        "frame_stop": selection.stop,
        "reference_rank": parallel.reference_rank,
    }
    return result
