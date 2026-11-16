"""Pinned original Pi3, distinct from the later Pi3X engineering update."""

import json
import sys
from pathlib import Path

import torch
from torch import nn

from .pi3_adapter import camera_to_world_inverse, recover_centered_intrinsics
from .pi3_original_assets import verify_bundle
from .pi3_original_port import install_device_port


class Pi3Adapter(nn.Module):
    """RGB-only z-depth + predicted pinhole K + OpenCV world-to-camera poses.

    Input resolution/padding and frame order belong to the common evaluator;
    this adapter never invokes the official resize loader or confidence filter.
    K is fitted to predicted local rays using the official repository's centered
    least-squares fit, shared with Pi3X. Common visible-cloud scoring unprojects
    depth with this K, rather than evaluating the raw non-pinhole point map.
    ``network`` injection is for CPU tests, with no asset downloads involved.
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
                        raise ValueError("A different Pi3 source is already imported")
            sys.path.insert(0, str(source))
            from pi3.models.pi3 import Pi3
            from safetensors.torch import load_file

            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if config != {"decoder_size": "large", "pos_type": "rope100"}:
                raise ValueError("Unexpected original Pi3 configuration")
            network = Pi3(**config)
            payload = load_file(str(root / "model.safetensors"), device="cpu")
            network.load_state_dict(payload, strict=True, assign=True)
            del payload
            install_device_port(network)
        self.network = network.requires_grad_(False).eval()
        self.eval()

    def forward(self, images):
        if (images.ndim != 5 or images.shape[2] != 3 or min(images.shape) < 1
                or any(x % 14 for x in images.shape[-2:]) or not images.is_floating_point()):
            raise ValueError("Pi3 expects floating B,V,3,H,W with explicit patch14 padding")
        output = self.network(images)
        points, camera = output["local_points"], output["camera_poses"]
        if tuple(points.shape) != (*images.shape[:2], *images.shape[-2:], 3):
            raise ValueError("Pi3 local-point shape differs; hidden resizing is forbidden")
        if tuple(camera.shape) != (*images.shape[:2], 4, 4):
            raise ValueError("Pi3 must return OpenCV camera-to-world 4x4 poses")
        with torch.autocast(device_type=images.device.type, enabled=False):
            points, camera = points.float(), camera.float()
            intrinsic = recover_centered_intrinsics(points)
            extrinsic = camera_to_world_inverse(camera)
        return {"depth": points[..., 2], "intrinsics": intrinsic, "extrinsics": extrinsic,
                "patch_tokens_per_view": (images.shape[-2] // 14) * (images.shape[-1] // 14)}
