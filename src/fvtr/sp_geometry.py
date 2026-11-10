"""Scene-global first-camera normalization with only local dense geometry."""

import torch
import torch.distributed as dist

from .geometry import count_valid, invert_se3, normalize_targets, unproject
from .parallel import sum_detached


@torch.no_grad()
def normalize_targets_sp(batch, parallel):
    """Match normalize_targets without gathering dense depth, masks or points."""
    if parallel.size == 1:
        return normalize_targets(batch)
    if not dist.is_initialized() or parallel.group is None:
        raise RuntimeError("Scene normalization requires an SP process group")
    metadata = batch.get("scene_parallel")
    if metadata is None or any(
        metadata[key] != expected
        for key, expected in (
            ("size", parallel.size),
            ("rank", parallel.rank),
            ("scene_rank", parallel.scene_rank),
            ("reference_rank", parallel.reference_rank),
        )
    ):
        raise ValueError("Normalize only batches sharded for this scene group")
    c2w, depth, valid = (
        batch["camera_to_world"].float(),
        batch["depth"].float(),
        batch["valid"],
    )
    selection = parallel.frame_slice(metadata["global_views"])
    if (
        c2w.shape[1] != selection.stop - selection.start
        or metadata["frame_start"] != selection.start
        or metadata["frame_stop"] != selection.stop
    ):
        raise ValueError("Local scene frames do not match the contiguous partition")
    # The owner is group rank zero (global 4 for the second SP4 group on node0).
    reference = c2w[:, :1].contiguous().clone()
    dist.broadcast(reference, src=parallel.reference_rank, group=parallel.group)
    relative = invert_se3(reference) @ c2w
    points = unproject(depth, batch["intrinsics"].float())
    points = (
        torch.einsum("bvij,bvhwj->bvhwi", relative[..., :3, :3], points)
        + relative[..., :3, 3][:, :, None, None, :]
    )
    counts = sum_detached(count_valid(valid, (1, 2, 3)), parallel)
    if torch.any(counts < 100):
        raise ValueError(
            "Less than 100 valid points in a scene: "
            f"scene_counts={counts.cpu().tolist()}, scene_id={batch.get('scene_id')}, "
            f"global_frame_ids={batch.get('global_frame_ids')}"
        )
    sums = sum_detached((points.norm(dim=-1) * valid).sum((1, 2, 3)), parallel)
    scale = sums / counts
    if not torch.isfinite(scale).all() or torch.any(scale < 1e-6):
        raise ValueError("Invalid scene scale")
    relative = relative.clone()
    relative[..., :3, 3] /= scale[:, None, None]
    if parallel.rank == 0:
        relative[:, 0] = torch.eye(4, device=relative.device, dtype=relative.dtype)
    return {
        "depth": depth / scale[:, None, None, None],
        "valid": valid,
        "intrinsics": batch["intrinsics"],
        "extrinsics": invert_se3(relative)[..., :3, :],
        "points": points / scale[:, None, None, None, None],
        "scale": scale,
    }
