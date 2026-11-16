"""Offline, RGB-only Pi3X geometry adapter for the matched evaluation matrix."""

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .pi3_assets import verify_bundle
from .pi3_port import install_device_port


def recover_centered_intrinsics(local_points):
    """Official example_mm.py ray fit, with principal point at pixel-grid centre.

    No GT focal length or camera prior is used. Downstream common cloud scoring
    unprojects z-depth with this fitted pinhole K, not the native Pi3X point map.
    """
    rays = F.normalize(local_points.float(), dim=-1)
    h, w = rays.shape[-3:-1]
    x = rays[..., 0] / (rays[..., 2].abs() + 1e-10)
    y = rays[..., 1] / (rays[..., 2].abs() + 1e-10)
    u = torch.arange(w, device=rays.device, dtype=rays.dtype) - (w - 1) / 2
    v = torch.arange(h, device=rays.device, dtype=rays.dtype) - (h - 1) / 2
    fx = (x * u).sum(dim=(-2, -1)) / x.square().sum(dim=(-2, -1))
    fy = (y * v[:, None]).sum(dim=(-2, -1)) / y.square().sum(dim=(-2, -1))
    intrinsic = torch.zeros((*rays.shape[:-3], 3, 3), device=rays.device, dtype=rays.dtype)
    intrinsic[..., 0, 0], intrinsic[..., 1, 1] = fx, fy
    intrinsic[..., 0, 2], intrinsic[..., 1, 2] = (w - 1) / 2, (h - 1) / 2
    intrinsic[..., 2, 2] = 1
    return intrinsic


def camera_to_world_inverse(camera):
    rotation = camera[..., :3, :3].transpose(-2, -1)
    translation = -(rotation @ camera[..., :3, 3:4])
    return torch.cat([rotation, translation], dim=-1)


class Pi3XAdapter(nn.Module):
    """Use exactly the supplied patch14-padded RGB frames in their given order.

    Official normalization lives inside Pi3X. All checkpoint keys load strictly
    before unused depth/ray/pose-prior modules are removed. No online downloads,
    official loader resizing, reference selection or confidence masks are used.
    The caller controls encoder/transformer autocast; geometry heads use FP32.
    ``network`` injection is for tiny CPU interface tests only.
    """

    def __init__(self, bundle=None, *, network=None):
        super().__init__()
        self.identity = None
        if network is None:
            root = Path(bundle).resolve()
            self.identity = verify_bundle(root)
            source = root / "source"
            for name, module in tuple(sys.modules.items()):
                if name == "pi3" or name.startswith("pi3."):
                    paths = list(getattr(module, "__path__", []))
                    paths += [module.__file__] if getattr(module, "__file__", None) else []
                    if not paths or any(not Path(p).resolve().is_relative_to(source) for p in paths):
                        raise ValueError("A different Pi3X source is already imported")
            sys.path.insert(0, str(source))
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file

            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if config != {"ckpt": None, "use_multimodal": True}:
                raise ValueError("Unexpected pinned Pi3X configuration")
            # The pinned DINO constructor calls Tensor.item() for drop-path
            # schedules, so it does not support a meta-device constructor.
            network = Pi3X(**config)
            payload = load_file(str(root / "model.safetensors"), device="cpu")
            network.load_state_dict(payload, strict=True, assign=True)
            del payload
            network.disable_multimodal(free_cuda_cache=False)
            install_device_port(network)
        if getattr(network, "use_multimodal", False):
            raise ValueError("Pi3X adapter accepts only RGB-only networks")
        self.network = network.requires_grad_(False).eval()
        self.eval()

    def forward(self, images):
        if (images.ndim != 5 or images.shape[2] != 3 or min(images.shape) < 1
                or any(x % 14 for x in images.shape[-2:]) or not images.is_floating_point()):
            raise ValueError("Pi3X expects floating B,V,3,H,W with explicit patch14 padding")
        output = self.network(images, with_prior=False)
        points = output["local_points"]
        camera = output["camera_poses"]
        expected = (*images.shape[:2], *images.shape[-2:], 3)
        if tuple(points.shape) != expected:
            raise ValueError("Pi3X local-point shape differs; hidden resizing is forbidden")
        if tuple(camera.shape) != (*images.shape[:2], 4, 4):
            raise ValueError("Pi3X must return OpenCV camera-to-world 4x4 poses")
        with torch.autocast(device_type=images.device.type, enabled=False):
            points, camera = points.float(), camera.float()
            intrinsic = recover_centered_intrinsics(points)
            extrinsic = camera_to_world_inverse(camera)
        return {
            "depth": points[..., 2],
            "intrinsics": intrinsic,
            "extrinsics": extrinsic,
            "patch_tokens_per_view": (images.shape[-2] // 14) * (images.shape[-1] // 14),
        }
