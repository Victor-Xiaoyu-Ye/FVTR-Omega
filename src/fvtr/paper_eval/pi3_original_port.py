"""Device-neutral original Pi3 forward (yyfz/Pi3, BSD-3-Clause source).

Preserve its linear point/confidence heads and unbounded exp(z), unlike Pi3X's
convolutional heads, clamped exp and metric-scale prediction. Only the CUDA AMP
device is replaced; the existing Pi3X SDPA and 3x3 camera-SVD ports are shared.
"""

from types import MethodType

import torch

from .pi3_port import camera_forward, self_attention


def forward(self, imgs):
    imgs = (imgs - self.image_mean) / self.image_std
    b, n, channels, h, w = imgs.shape
    hidden = self.encoder(imgs.reshape(b * n, channels, h, w), is_training=True)
    if isinstance(hidden, dict):
        hidden = hidden["x_norm_patchtokens"]
    hidden, pos = self.decode(hidden, n, h, w)
    point_hidden = self.point_decoder(hidden, xpos=pos)
    conf_hidden = self.conf_decoder(hidden, xpos=pos)
    camera_hidden = self.camera_decoder(hidden, xpos=pos)
    with torch.autocast(device_type=imgs.device.type, enabled=False):
        predicted = self.point_head(
            [point_hidden[:, self.patch_start_idx:].float()], (h, w)
        ).reshape(b, n, h, w, -1)
        xy, z = predicted.split([2, 1], dim=-1)
        z = torch.exp(z)
        local_points = torch.cat([xy * z, z], dim=-1)
        conf = self.conf_head(
            [conf_hidden[:, self.patch_start_idx:].float()], (h, w)
        ).reshape(b, n, h, w, -1)
        camera = self.camera_head(
            camera_hidden[:, self.patch_start_idx:].float(), h // 14, w // 14
        ).reshape(b, n, 4, 4)
        homogeneous = torch.cat([local_points, torch.ones_like(local_points[..., :1])], dim=-1)
        points = torch.einsum("bnij,bnhwj->bnhwi", camera, homogeneous)[..., :3]
    return dict(points=points, local_points=local_points, conf=conf, camera_poses=camera)


def install_device_port(network):
    if type(network.rope).__module__ != "pi3.models.layers.pos_embed":
        raise ValueError("Original Pi3 requires the official portable PyTorch RoPE")
    count = 0
    for module in network.modules():
        if (type(module).__module__ == "pi3.models.layers.attention"
                and type(module).__name__ in {"FlashAttention", "FlashAttentionRope"}):
            module.forward = MethodType(self_attention, module)
            count += 1
    if count != 75:
        raise ValueError(f"Unexpected original Pi3 attention inventory: {count}")
    network.camera_head.forward = MethodType(camera_forward, network.camera_head)
    network.forward = MethodType(forward, network)
    return {"self_attention": count, "cross_attention": 0}
