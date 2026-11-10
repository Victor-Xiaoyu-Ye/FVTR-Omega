"""Fixed node-local SP and global-world DDP primitives."""

from .collectives import gather_frames, scene_sum, sum_detached
from .scene import (
    SceneParallelContext,
    create_scene_parallel,
    scene_layout,
    shard_scene_batch,
)

__all__ = [
    "SceneParallelContext",
    "create_scene_parallel",
    "gather_frames",
    "scene_layout",
    "scene_sum",
    "shard_scene_batch",
    "sum_detached",
]
