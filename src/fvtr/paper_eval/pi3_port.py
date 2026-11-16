"""Device-neutral inference port of pinned Pi3X attention and geometry heads.

Equations follow yyfz/Pi3 (BSD-3-Clause), revision pinned in pi3_assets.py. Only device
dispatch changes: automatic PyTorch SDPA, device-correct FP32 head autocast,
and explicit CPU SVD of small 3x3 camera matrices on NPU. No model parameters,
input resolution, attention pattern, confidence filtering or geometry change.
"""

from types import MethodType

import torch
from torch.nn import functional as F


def self_attention(self, x, attn_bias=None, xpos=None):
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    if hasattr(self, "q_norm"):
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
    if getattr(self, "rope", None) is not None:
        q, k = self.rope(q, xpos), self.rope(k, xpos)
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))


def cross_attention(self, query, key, value, attn_bias=None, qpos=None, kpos=None):
    b, n, c = query.shape
    m = key.shape[1]
    q = (
        self.q_proj(query)
        .reshape(b, n, self.num_heads, c // self.num_heads)
        .transpose(1, 2)
    )
    k = (
        self.k_proj(key)
        .reshape(b, m, self.num_heads, c // self.num_heads)
        .transpose(1, 2)
    )
    v = (
        self.v_proj(value)
        .reshape(b, m, self.num_heads, c // self.num_heads)
        .transpose(1, 2)
    )
    q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
    if self.rope is not None:
        q, k = self.rope(q, qpos), self.rope(k, kpos)
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
    return self.proj_drop(self.proj(x.transpose(1, 2).reshape(b, n, c)))


def camera_svd(matrix):
    """Official normalized 9D-to-SO(3), with explicit NPU CPU micro-operation."""
    matrix = matrix.reshape(-1, 3, 3)
    transposed = F.normalize(matrix, p=2, dim=-1).transpose(-2, -1)
    device = transposed.device
    if device.type == "npu":
        transposed = transposed.cpu()
    u, _s, v = torch.svd(transposed)
    determinant = torch.det(v @ u.transpose(-2, -1))
    rotation = torch.cat(
        [v[:, :, :-1], v[:, :, -1:] * determinant[:, None, None]], dim=2
    )
    return (rotation @ u.transpose(-2, -1)).to(device)


def camera_forward(self, feat, patch_h, patch_w):
    bn = feat.shape[0]
    for block in self.res_conv:
        feat = block(feat)
    feat = self.avgpool(
        feat.permute(0, 2, 1).reshape(bn, -1, patch_h, patch_w).contiguous()
    )
    feat = self.more_mlps(feat.reshape(bn, -1))
    with torch.autocast(device_type=feat.device.type, enabled=False):
        translation = self.fc_t(feat.float())
        rotation = camera_svd(self.fc_rot(feat.float()))
        pose = torch.zeros((bn, 4, 4), device=feat.device, dtype=torch.float32)
        pose[:, :3, :3] = rotation
        pose[:, :3, 3] = translation
        pose[:, 3, 3] = 1
    return pose


def forward_head(self, hidden, pos, B, N, H, W, patch_h, patch_w):
    """Upstream forward_head with CUDA autocast changed to hidden.device.type."""
    hw = patch_h * patch_w + self.patch_start_idx
    ret_point = self.point_decoder(hidden, xpos=pos)
    ret_camera = self.camera_decoder(hidden, xpos=pos)
    pos_hw = pos.reshape(B, N * hw, -1)
    ret_metric = self.metric_decoder(
        self.metric_token.repeat(B, 1, 1),
        hidden.reshape(B, N * hw, -1),
        xpos=pos_hw[:, 0:1],
        ypos=pos_hw,
    )
    ret_conf = self.conf_decoder(hidden, xpos=pos)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        point_feat = ret_point[:, self.patch_start_idx :].float()
        xy, z = self._chunked_conv_head(self.point_head, point_feat, patch_h, patch_w)
        del point_feat
        xy = xy.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        z = z.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        z = torch.exp(z.clamp(max=15.0))
        local_points = torch.cat([xy * z, z], dim=-1)
        rays = F.normalize(torch.cat([xy, torch.ones_like(z)], dim=-1), dim=-1)
        camera_poses = self.camera_head(
            ret_camera[:, self.patch_start_idx :].float(), patch_h, patch_w
        ).reshape(B, N, 4, 4)
        metric = self.metric_head(ret_metric.float()).reshape(B).exp()
        conf_feat = ret_conf[:, self.patch_start_idx :].float()
        conf = self._chunked_conv_head(self.conf_head, conf_feat, patch_h, patch_w)[0]
        del conf_feat
        conf = conf.permute(0, 2, 3, 1).reshape(B, N, H, W, -1)
        homogeneous = torch.cat(
            [local_points, torch.ones_like(local_points[..., :1])], dim=-1
        )
        points = torch.einsum("bnij,bnhwj->bnhwi", camera_poses, homogeneous)[..., :3]
        points = points * metric.view(B, 1, 1, 1, 1)
        camera_poses[..., :3, 3] = camera_poses[..., :3, 3] * metric.view(B, 1, 1)
        local_points = local_points * metric.view(B, 1, 1, 1, 1)
    return {
        "points": points,
        "local_points": local_points,
        "rays": rays,
        "conf": conf,
        "camera_poses": camera_poses,
        "metric": metric,
    }


def install_device_port(network):
    """Patch only this verified model instance; leave imported classes intact."""
    if network.use_multimodal:
        raise ValueError("Pi3X evaluation must disable all multimodal priors")
    if type(network.rope).__module__ != "pi3.models.layers.pos_embed":
        raise ValueError("Pi3X requires the portable official PyTorch RoPE")
    counts = {"self_attention": 0, "cross_attention": 0}
    for module in network.modules():
        kind = type(module).__name__
        namespace = type(module).__module__
        if namespace.startswith("pi3.models.") and kind in {
            "FlashAttentionRope",
            "FlashAttention",
            "MemEffAttention",
        }:
            module.forward = MethodType(self_attention, module)
            counts["self_attention"] += 1
        elif (
            namespace == "pi3.models.layers.attention"
            and kind == "FlashCrossAttentionRope"
        ):
            module.forward = MethodType(cross_attention, module)
            counts["cross_attention"] += 1
    if counts != {"self_attention": 75, "cross_attention": 5}:
        raise ValueError(f"Unexpected Pi3X RGB-only attention inventory: {counts}")
    network.camera_head.forward = MethodType(camera_forward, network.camera_head)
    network.forward_head = MethodType(forward_head, network)
    return counts
