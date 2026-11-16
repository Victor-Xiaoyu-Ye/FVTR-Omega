"""Official StreamVGGT causal KV-cache depth/pose inference, without resizing."""

import json
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import torch
from torch import nn

from .streamvggt_assets import verify_bundle


def import_official_source(source):
    """Bind the pinned namespace package; an installed namesake must not win."""
    source = Path(source).resolve()
    for name, module in tuple(sys.modules.items()):
        if name == "streamvggt" or name.startswith("streamvggt."):
            paths = list(getattr(module, "__path__", []))
            if getattr(module, "__file__", None):
                paths.append(module.__file__)
            if not paths or any(
                not Path(p).resolve().is_relative_to(source) for p in paths
            ):
                raise ValueError("A different StreamVGGT source is imported")
    # Official source deliberately has no top-level __init__.py. Merely putting
    # it first in sys.path lets an unrelated regular package override it.
    if "streamvggt" not in sys.modules:
        package = ModuleType("streamvggt")
        package.__path__ = [str(source / "streamvggt")]
        package.__package__ = "streamvggt"
        package.__spec__ = ModuleSpec("streamvggt", loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules["streamvggt"] = package
    from streamvggt.models.streamvggt import StreamVGGT
    from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri

    return StreamVGGT, pose_encoding_to_extri_intri


class StreamVGGTAdapter(nn.Module):
    """Keep upstream streaming semantics, with a fresh cache for every window.

    The complete official network (including point and tracking heads) is loaded
    strictly. Only depth and pose heads run for the matched geometry task. Both
    aggregator and iterative camera KV caches follow official ``inference``;
    replacing this with the batched causal ``forward`` changes camera behavior.
    The upstream cached special-token indexing requires B=1. Caller supplies
    RGB [0,1] and explicit patch14 padding; upstream normalizes each frame.
    ``network``/``pose_decoder`` are dependency injection for CPU tests only.
    """

    def __init__(self, bundle=None, *, network=None, pose_decoder=None):
        super().__init__()
        self.identity = None
        if network is None:
            root = Path(bundle).resolve()
            self.identity = verify_bundle(root)
            source = root / "source"
            from safetensors.torch import load_file

            StreamVGGT, pose_decoder = import_official_source(source)

            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if config != {"embed_dim": 1024, "img_size": 518, "patch_size": 14}:
                raise ValueError("Unexpected official StreamVGGT configuration")
            network = StreamVGGT(**config)
            network.load_state_dict(
                load_file(str(root / "model.safetensors"), device="cpu"), strict=True
            )
        if pose_decoder is None:
            raise ValueError("StreamVGGT camera pose decoder is required")
        self.network = network.requires_grad_(False).eval()
        self.pose_decoder = pose_decoder
        self.eval()

    def forward(self, images):
        if (
            images.ndim != 5
            or images.shape[0] != 1
            or images.shape[2] != 3
            or min(images.shape) < 1
            or any(x % 14 for x in images.shape[-2:])
            or not images.is_floating_point()
        ):
            raise ValueError(
                "StreamVGGT expects floating 1,V,3,H,W with explicit patch14 padding"
            )
        # Local variables prevent a prior scene/timing warmup leaking into a call.
        cache = [None] * self.network.aggregator.depth
        camera_cache = [None] * self.network.camera_head.trunk_depth
        depths, poses = [], []
        for index in range(images.shape[1]):
            frame = images[:, index : index + 1]
            tokens, prefix, cache = self.network.aggregator(
                frame, past_key_values=cache, use_cache=True, past_frame_idx=index
            )
            # Upstream disables CUDA autocast for geometry decoding; preserve the
            # FP32 policy on NPU/CPU too, including the iterative camera cache.
            with torch.autocast(device_type=images.device.type, enabled=False):
                tokens = [None if item is None else item.float() for item in tokens]
                pose_list, camera_cache = self.network.camera_head(
                    tokens, past_key_values_camera=camera_cache, use_cache=True
                )
                depth, _confidence = self.network.depth_head(
                    tokens, images=frame.float(), patch_start_idx=prefix
                )
            if tuple(depth.shape) != (1, 1, *images.shape[-2:], 1):
                raise ValueError("StreamVGGT hidden output resizing is forbidden")
            if tuple(pose_list[-1].shape) != (1, 1, 9):
                raise ValueError("StreamVGGT must return a 9D camera encoding")
            depths.append(depth[..., 0].float())
            poses.append(pose_list[-1].float())
        with torch.autocast(device_type=images.device.type, enabled=False):
            extrinsics, intrinsics = self.pose_decoder(
                torch.cat(poses, dim=1), images.shape[-2:]
            )
        if tuple(extrinsics.shape) != (*images.shape[:2], 3, 4):
            raise ValueError("StreamVGGT must return OpenCV w2c 3x4 extrinsics")
        if tuple(intrinsics.shape) != (*images.shape[:2], 3, 3):
            raise ValueError("StreamVGGT intrinsics shape differs")
        return {
            "depth": torch.cat(depths, dim=1),
            "extrinsics": extrinsics.float(),
            "intrinsics": intrinsics.float(),
            "patch_tokens_per_view": (images.shape[-2] // 14)
            * (images.shape[-1] // 14),
        }
