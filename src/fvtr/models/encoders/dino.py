"""The local Omega checkpoint's native DINO frontend, with explicit grid pooling."""

import torch
import torch.nn.functional as F
from torch import nn

from fvtr.models import vendor  # noqa: F401 - pinned upstream import path

from vggt_omega.models.aggregator import (  # isort: skip
    _RESNET_MEAN,
    _RESNET_STD,
    _build_patch_embed,
)


class OmegaDinoEncoder(nn.Module):
    """Pool after the complete native encoder; its compute is not compressed.

    Pooling uses contiguous, non-overlapping cells of normalized patch features.
    The resulting regular grid also determines backend RoPE and decoder density.
    No extra adapter or position embedding is introduced.
    """

    channels = 1024

    def __init__(self, checkpoint, pool_factor=1, use_checkpoint=True):
        super().__init__()
        if type(pool_factor) is not int or pool_factor not in (1, 2, 4):
            raise ValueError("DINO pool_factor must be one of 1, 2, 4")
        self.pool_factor = pool_factor
        self.stride = 16 * pool_factor
        self.body = _build_patch_embed(16, self.channels, use_checkpoint)
        state = torch.load(
            str(checkpoint), map_location="cpu", weights_only=True, mmap=True
        )
        state = state.get("model", state)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        prefix = "aggregator.patch_embed."
        retained = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
        self.body.load_state_dict(retained, strict=True)
        self.load_report = {"loaded_tensors": len(retained)}
        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name, torch.tensor(value).view(1, 1, 3, 1, 1), persistent=False
            )

    def forward(self, images):
        if images.ndim != 5:
            raise ValueError("Expected B,V,3,H,W")
        b, v, c, h, w = images.shape
        if c != 3 or h % self.stride or w % self.stride:
            raise ValueError(f"DINO control requires H,W divisible by {self.stride}")
        normalized = (images - self._resnet_mean) / self._resnet_std
        features = self.body(normalized.reshape(b * v, c, h, w))
        tokens = features["x_norm_patchtokens"]
        gh, gw = h // 16, w // 16
        if tuple(tokens.shape) != (b * v, gh * gw, self.channels):
            raise ValueError("Unexpected native DINO token/grid shape")
        if self.pool_factor != 1:
            grid = tokens.transpose(1, 2).reshape(b * v, self.channels, gh, gw)
            grid = F.avg_pool2d(grid, self.pool_factor, self.pool_factor)
            gh, gw = grid.shape[-2:]
            tokens = grid.flatten(2).transpose(1, 2)
        return {
            "tokens": tokens.reshape(b, v, gh * gw, self.channels),
            "grid_hw": (gh, gw),
            "native_patch_tokens_per_view": (h // 16) * (w // 16),
        }
