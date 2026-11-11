"""Learn spatial restoration on DPT features before the pretrained depth projection."""

import torch
from torch import nn


class DepthFeatureUpsampler(nn.Module):
    """A separable subpixel decoder with a zero-initialized residual refinement.

    Initialization repeats each feature spatially, preserving the feature channels
    expected by Omega's projection. It does not reproduce legacy interpolation
    of the already exponentiated depth. Both resolutions use these same weights.
    """

    def __init__(self, channels=256, scale=4):
        super().__init__()
        if (
            type(channels) is not int
            or channels < 1
            or type(scale) is not int
            or scale != 4
        ):
            raise ValueError(
                "Depth feature upsampling requires positive channels and scale=4"
            )
        self.channels, self.scale = channels, scale
        self.spatial = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.subpixels = nn.Conv2d(channels, channels * scale**2, 1)
        self.shuffle = nn.PixelShuffle(scale)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.spatial.weight.zero_()
            self.spatial.weight[:, 0, 1, 1] = 1
            self.spatial.bias.zero_()
            self.subpixels.weight.zero_()
            indices = torch.arange(self.channels * self.scale**2)
            self.subpixels.weight[indices, indices // self.scale**2, 0, 0] = 1
            self.subpixels.bias.zero_()
            self.refine[-1].weight.zero_()
            self.refine[-1].bias.zero_()

    def forward(self, features):
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError("Depth feature upsampler channel/layout mismatch")
        restored = self.shuffle(self.subpixels(self.spatial(features)))
        return restored + self.refine(restored)


def build_depth_upsampler(config, *, seed=None):
    if (
        config != {"type": "pixelshuffle", "scale": 4}
        or type(config.get("scale")) is not int
    ):
        raise ValueError(
            "depth_upsampler requires exactly {type: pixelshuffle, scale: 4}"
        )
    if seed is None:
        return DepthFeatureUpsampler()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("depth_upsampler_seed must be an integer in [0, 2**32)")
    # Matched encoder controls must not inherit different constructor RNG draws.
    # Old configurations retain their exact initialization behavior.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return DepthFeatureUpsampler()
