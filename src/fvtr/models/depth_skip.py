"""Local S2/S3 detail restoration; no extra global attention tokens."""

from torch import nn
from torch.nn import functional as F


CONFIG = {"version": 1, "stages": ["s2", "s3"], "channels": 256}


class DepthSkip(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config != CONFIG:
            raise ValueError("Unsupported depth_skip configuration")
        self.stages = nn.ModuleDict()
        for name, channels in (("s2", 384), ("s3", 768)):
            block = nn.Sequential(
                nn.Conv2d(channels, 256, 1),
                nn.Conv2d(256, 256, 3, padding=1, groups=256),
                nn.GELU(),
                nn.Conv2d(256, 256, 1),
            )
            # Exactly preserve the source prediction; upstream gradients start
            # flowing once this projection receives its first optimizer update.
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
            self.stages[name] = block

    def forward(self, fused, features):
        if features is None or set(features) != {"s2", "s3"}:
            raise ValueError("Depth skip requires explicit S2/S3 feature maps")
        result = fused
        for name, block in self.stages.items():
            value = features[name]
            if value.ndim != 4 or value.shape[0] != fused.shape[0]:
                raise ValueError("Depth skip batch/view layout mismatch")
            residual = block(value.float())
            if residual.shape[-2:] != fused.shape[-2:]:
                residual = F.interpolate(
                    residual,
                    size=fused.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            result = result + residual
        return result
