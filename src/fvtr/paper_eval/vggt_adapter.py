"""Original VGGT-1B depth/camera inference at the caller's explicit resolution."""

import json
import sys
from pathlib import Path

import torch
from torch import nn

from .vggt_assets import verify_bundle


class VGGTAdapter(nn.Module):
    """Use official heads with device-neutral FP32 decoding and no image loader.

    All official weights are loaded strictly, including the unused point/track
    heads. The measured task is depth + camera + common depth-unprojected points;
    direct point-map and tracking inference are not part of that matched task.
    Aggregator normalization and first-frame reference handling remain upstream.
    ``network``/``pose_decoder`` injection is only for small CPU interface tests.
    """

    def __init__(self, bundle=None, *, network=None, pose_decoder=None):
        super().__init__()
        self.identity = None
        if network is None:
            root = Path(bundle).resolve()
            self.identity = verify_bundle(root)
            source = root / "source"
            for name, module in tuple(sys.modules.items()):
                if name == "vggt" or name.startswith("vggt."):
                    paths = list(getattr(module, "__path__", []))
                    paths += (
                        [module.__file__] if getattr(module, "__file__", None) else []
                    )
                    if not paths or any(
                        not Path(p).resolve().is_relative_to(source) for p in paths
                    ):
                        raise ValueError("A different VGGT source is already imported")
            sys.path.insert(0, str(source))
            from safetensors.torch import load_file
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri

            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if config != {"embed_dim": 1024, "img_size": 518, "patch_size": 14}:
                raise ValueError("Unexpected original VGGT-1B model configuration")
            network = VGGT(**config)
            network.load_state_dict(
                load_file(str(root / "model.safetensors"), device="cpu"), strict=True
            )
            pose_decoder = pose_encoding_to_extri_intri
        if pose_decoder is None:
            raise ValueError("VGGT camera pose decoder is required")
        self.network = network.requires_grad_(False).eval()
        self.pose_decoder = pose_decoder
        self.eval()

    def forward(self, images):
        if (
            images.ndim != 5
            or images.shape[2] != 3
            or min(images.shape) < 1
            or any(x % 14 for x in images.shape[-2:])
            or not images.is_floating_point()
        ):
            raise ValueError(
                "VGGT expects floating B,V,3,H,W with explicit patch14 padding"
            )
        tokens, prefix = self.network.aggregator(images)
        # Upstream VGGT.forward disables CUDA autocast around its geometry heads.
        # Match that policy on NPU/CPU as well, without a CUDA-only context.
        with torch.autocast(device_type=images.device.type, enabled=False):
            fp32_tokens = [None if value is None else value.float() for value in tokens]
            pose = self.network.camera_head(fp32_tokens)[-1]
            depth, _confidence = self.network.depth_head(
                fp32_tokens, images=images.float(), patch_start_idx=prefix
            )
            extrinsics, intrinsics = self.pose_decoder(pose.float(), images.shape[-2:])
        expected = (*images.shape[:2], *images.shape[-2:], 1)
        if tuple(depth.shape) != expected:
            raise ValueError("VGGT depth shape differs; hidden resizing is forbidden")
        if tuple(extrinsics.shape) != (*images.shape[:2], 3, 4):
            raise ValueError("VGGT must return OpenCV world-to-camera 3x4 extrinsics")
        if tuple(intrinsics.shape) != (*images.shape[:2], 3, 3):
            raise ValueError("VGGT intrinsics shape differs")
        return {
            "depth": depth[..., 0].float(),
            "extrinsics": extrinsics.float(),
            "intrinsics": intrinsics.float(),
            "patch_tokens_per_view": (images.shape[-2] // 14)
            * (images.shape[-1] // 14),
        }
