"""OpenCV cameras, optical-axis depth, first-camera reference, one scene scale."""

import torch


def invert_se3(transform):
    r = transform[..., :3, :3]
    t = transform[..., :3, 3]
    result = (
        torch.eye(4, device=r.device, dtype=r.dtype).expand(*r.shape[:-2], 4, 4).clone()
    )
    result[..., :3, :3] = r.transpose(-1, -2)
    result[..., :3, 3] = -(r.transpose(-1, -2) @ t.unsqueeze(-1)).squeeze(-1)
    return result


def unproject(depth, intrinsics):
    h, w = depth.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    xx = (x - intrinsics[..., 0, 2, None, None]) / intrinsics[..., 0, 0, None, None]
    yy = (y - intrinsics[..., 1, 2, None, None]) / intrinsics[..., 1, 1, None, None]
    return torch.stack([xx * depth, yy * depth, depth], dim=-1)


def matrix_to_quaternion(rotation):
    from fvtr.models import vendor  # noqa: F401 - registers pinned Omega import path
    from vggt_omega.utils.rotation import mat_to_quat

    return mat_to_quat(rotation)


def normalize_targets(batch, parallel=None):
    """Use mean valid world-point distance in the first camera, as Omega does."""
    c2w = batch["camera_to_world"].float()
    depth = batch["depth"].float()
    valid = batch["valid"]
    reference = (
        c2w[:, :1] if parallel is None else parallel.reference_camera(c2w).unsqueeze(1)
    )
    relative = invert_se3(reference) @ c2w
    points = unproject(depth, batch["intrinsics"].float())
    points = (
        torch.einsum("bvij,bvhwj->bvhwi", relative[..., :3, :3], points)
        + relative[..., :3, 3][:, :, None, None, :]
    )
    counts = valid.sum(dim=(1, 2, 3))
    if parallel is not None:
        counts = parallel.sum(counts)
    if torch.any(counts < 100):
        raise ValueError("Less than 100 valid points in a scene")
    total = (points.norm(dim=-1) * valid).sum(dim=(1, 2, 3))
    if parallel is not None:
        total = parallel.sum(total)
    scale = total / counts
    if not torch.isfinite(scale).all() or torch.any(scale < 1e-6):
        raise ValueError("Invalid scene scale")
    relative = relative.clone()
    relative[..., :3, 3] /= scale[:, None, None]
    if parallel is None or 0 in parallel.plan.indices:
        relative[:, 0] = torch.eye(4, device=relative.device)
    return dict(
        depth=depth / scale[:, None, None, None],
        valid=valid,
        intrinsics=batch["intrinsics"],
        extrinsics=invert_se3(relative)[..., :3, :],
        points=points / scale[:, None, None, None, None],
        scale=scale,
    )
