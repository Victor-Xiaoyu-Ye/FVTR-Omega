"""Pinned DA3-GIANT geometry inference, without the CUDA-oriented public API."""

import json
import sys
from pathlib import Path

import torch
from torch import nn

from .da3_assets import (
    CONFIG_SHA256,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    SOURCE_REVISION,
    WEIGHTS_SHA256,
    file_sha256,
    verify_bundle,
)

__all__ = [
    "CONFIG_SHA256",
    "MODEL_REPOSITORY",
    "MODEL_REVISION",
    "SOURCE_REVISION",
    "WEIGHTS_SHA256",
    "DA3Adapter",
    "file_sha256",
    "load_shared_state_strict",
    "verify_bundle",
]


def load_shared_state_strict(network, payload):
    """Restore only actual shared-Parameter aliases omitted by safetensors.

    Official DualDPT shares the very same LayerNorm object across four auxiliary
    output blocks. Safetensors serializes that storage once. An unrelated missing
    tensor, extra key or wrong shape still fails the final strict load.
    """
    current = network.state_dict(keep_vars=True)
    expanded = dict(payload)
    for missing in set(current) - set(payload):
        aliases = [
            name
            for name in payload
            if name in current and current[name] is current[missing]
        ]
        if not aliases:
            raise ValueError(f"Missing non-shared DA3 parameter: {missing}")
        expanded[missing] = payload[aliases[0]]
    network.load_state_dict(expanded, strict=True)


class DA3Adapter(nn.Module):
    """Return z-depth and world-to-camera geometry at the EXACT input resolution.

    ``network`` is an injected tiny stub only for CPU adapter tests. Production
    requires a local manifest-verified bundle and never contacts Hugging Face.
    The caller controls FP32/BF16 autocast for identical benchmark policy.
    """

    def __init__(self, bundle=None, *, network=None):
        super().__init__()
        self.identity = None
        if network is None:
            root = Path(bundle).resolve()
            self.identity = verify_bundle(root)
            source = str(root / "source/src")
            loaded = sys.modules.get("depth_anything_3")
            if loaded is not None:
                paths = list(getattr(loaded, "__path__", []))
                if not paths or any(
                    not Path(p).resolve().is_relative_to(root / "source") for p in paths
                ):
                    raise ValueError("A different DA3 source is already imported")
            sys.path.insert(0, source)
            # Avoid depth_anything_3.api: its forward probes CUDA BF16 support,
            # and importing its exporters pulls unrelated GUI/3DGS dependencies.
            from depth_anything_3.cfg import create_object
            from omegaconf import OmegaConf
            from safetensors.torch import load_file

            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if config.get("model_name") != "da3-giant":
                raise ValueError("Only the pinned DA3-GIANT checkpoint is supported")
            network = create_object(OmegaConf.create(config["config"]))
            payload = load_file(str(root / "model.safetensors"), device="cpu")
            if not payload or any(not name.startswith("model.") for name in payload):
                raise ValueError("Unexpected official DA3 checkpoint key namespace")
            load_shared_state_strict(
                network,
                {name[len("model.") :]: value for name, value in payload.items()},
            )
            del payload
        self.network = network.requires_grad_(False).eval()
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.eval()

    def forward(self, images):
        if (
            images.ndim != 5
            or images.shape[2] != 3
            or any(x % 14 for x in images.shape[-2:])
        ):
            raise ValueError("DA3 expects B,V,3,H,W with explicit patch14 padding")
        output = self.network(
            (images - self.mean) / self.std,
            extrinsics=None,
            intrinsics=None,
            export_feat_layers=[],
            infer_gs=False,
            use_ray_pose=False,
            ref_view_strategy="first",
        )
        depth = output["depth"]
        if depth.ndim == 5 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if tuple(depth.shape) != (*images.shape[:2], *images.shape[-2:]):
            raise ValueError("DA3 depth shape differs; hidden resize is forbidden")
        return {
            "depth": depth.float(),
            "intrinsics": output["intrinsics"].float(),
            "extrinsics": output["extrinsics"].float(),
            "patch_tokens_per_view": (images.shape[-2] // 14)
            * (images.shape[-1] // 14),
        }
