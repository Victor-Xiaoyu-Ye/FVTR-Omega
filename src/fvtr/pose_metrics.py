"""Diagnostic pose metrics in the normalized first-camera coordinate system."""

import torch
import torch.nn.functional as F

METRICS = (
    "camera_rotation_quaternion_l1",
    "camera_fov_l1",
    "camera_reference_rotation_deg",
    "camera_nonreference_rotation_deg",
    "camera_relative_rotation_deg",
    "camera_relative_translation_l1",
)


def quaternion_product(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    av, bv = torch.broadcast_tensors(av, bv)
    return torch.cat(
        (
            aw * bv + bw * av + torch.linalg.cross(av, bv),
            aw * bw - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def rotation_degrees(a, b):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    return 4 * torch.atan2((a - b).norm(dim=-1), (a + b).norm(dim=-1)) * 180 / torch.pi


def relative_pose(pose):
    q = F.normalize(pose[..., 3:7], dim=-1)
    inverse = torch.cat((-q[:, :1, :3], q[:, :1, 3:]), -1)
    rel = quaternion_product(q[:, 1:], inverse)
    xyz, w = rel[..., :3], rel[..., 3:]
    t0 = pose[:, :1, :3].expand_as(xyz)
    uv = torch.linalg.cross(xyz, t0)
    rotated = t0 + 2 * (w * uv + torch.linalg.cross(xyz, uv))
    return rel, pose[:, 1:, :3] - rotated


@torch.no_grad()
def pose_diagnostics(prediction, target):
    if prediction.shape[1] < 2:
        raise ValueError("Relative pose diagnostics require at least two views")
    qp, qt = (
        F.normalize(prediction[..., 3:7], dim=-1),
        F.normalize(target[..., 3:7], dim=-1),
    )
    absolute = rotation_degrees(qp, qt)
    rp, tp = relative_pose(prediction)
    rt, tt = relative_pose(target)
    return dict(
        zip(
            METRICS,
            (
                torch.minimum(
                    (qp - qt).abs().mean(-1), (qp + qt).abs().mean(-1)
                ).mean(),
                (prediction[..., 7:] - target[..., 7:]).abs().mean(),
                absolute[:, 0].mean(),
                absolute[:, 1:].mean(),
                rotation_degrees(rp, rt).mean(),
                (tp - tt).abs().mean(),
            ),
        )
    )
