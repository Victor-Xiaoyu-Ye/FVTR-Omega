"""Original pretrained Omega encoder/backend with device-neutral AMP boundaries."""

import torch
from torch import nn

from . import vendor  # noqa: F401
from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.heads import CameraHead, DenseHead
from vggt_omega.utils.pose_enc import encoding_to_camera


class OmegaReference(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.aggregator = Aggregator(use_checkpoint=False)
        self.camera_head = CameraHead(dim_in=2048)
        self.dense_head = DenseHead(dim_in=2048, patch_size=16)
        state = torch.load(
            str(config["omega_checkpoint"]),
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        state = state.get("model", state)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # The optional text head is outside geometry inference.
        retained = {
            k: v for k, v in state.items() if not k.startswith("text_alignment_head.")
        }
        self.load_state_dict(retained, strict=True)
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        h, w = images.shape[-2:]
        if h % 16 or w % 16:
            raise ValueError("Omega reference requires a patch16-aligned input")
        features, start = self.aggregator(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            pose = self.camera_head(features, patch_token_start=start)
            depth, confidence = self.dense_head(
                features, images=images, patch_token_start=start
            )
            extrinsics, intrinsics = encoding_to_camera(pose, (h, w))
        return dict(
            depth=depth[..., 0],
            confidence=confidence,
            pose_enc=pose,
            extrinsics=extrinsics,
            intrinsics=intrinsics,
            patch_tokens_per_view=(h // 16) * (w // 16),
        )
