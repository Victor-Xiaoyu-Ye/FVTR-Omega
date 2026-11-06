"""Local S2/S3 detail restoration; no extra global attention tokens."""

import torch
from torch import nn
from torch.nn import functional as F


CONFIG = {"version": 1, "stages": ["s2", "s3"], "channels": 256}


def skip_placement(config):
    if config == CONFIG:
        return "late"
    for placement in ("late", "pyramid"):
        if config == {**CONFIG, "version": 2, "placement": placement}:
            return placement
    raise ValueError("Unsupported depth_skip configuration")


class DepthSkip(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.placement = skip_placement(config)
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

    def _residual(self, name, base, value, diagnostics):
        if value.ndim != 4 or value.shape[0] != base.shape[0]:
            raise ValueError("Depth skip batch/view layout mismatch")
        residual = self.stages[name](value.float())
        if residual.shape[-2:] != base.shape[-2:]:
            residual = F.interpolate(
                residual, size=base.shape[-2:], mode="bilinear", align_corners=False
            )
        if diagnostics is not None:
            if torch.is_grad_enabled():
                raise ValueError("Refinement diagnostics require no_grad evaluation")
            rms = residual.float().square().mean((1, 2, 3)).sqrt()
            base_rms = base.float().square().mean((1, 2, 3)).sqrt()
            diagnostics[f"{name}_residual_rms"] = rms
            diagnostics[f"{name}_base_rms"] = base_rms
            diagnostics[f"{name}_relative_rms"] = rms / base_rms.clamp_min(1e-8)
        return residual

    @staticmethod
    def _validate(features):
        if features is None or set(features) not in ({"s2", "s3"}, {"s1", "s2", "s3"}):
            raise ValueError("Depth skip requires explicit S2/S3 feature maps")

    def forward(self, fused, features, diagnostics=None):
        self._validate(features)
        if self.placement != "late":
            raise ValueError("Pyramid skip must enter scratch levels before fusion")
        result = fused
        for name in self.stages:
            result = result + self._residual(name, fused, features[name], diagnostics)
        return result

    def pyramid(self, levels, features, diagnostics=None):
        self._validate(features)
        if self.placement != "pyramid" or len(levels) != 4:
            raise ValueError("Pyramid skip requires four scratch levels")
        refined = list(levels)
        for level, name in enumerate(("s2", "s3")):
            base = levels[level]
            if base.ndim != 4 or base.shape[1] != 256:
                raise ValueError("Pyramid skip requires 256-channel scratch levels")
            refined[level] = base + self._residual(
                name, base, features[name], diagnostics
            )
        return refined
