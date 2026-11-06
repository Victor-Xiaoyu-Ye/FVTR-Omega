"""Scene-conditioned /16 -> /8 -> /4 residual restoration, without extra tokens."""

import torch
from torch import nn

CONFIG = {"version": 1, "channels": 128}


def residual_block(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(channels, channels, 3, padding=1),
    )


class DetailRecovery(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config != CONFIG:
            raise ValueError("Unsupported detail recovery configuration")
        c = config["channels"]
        self.context = nn.Conv2d(256, c, 1)
        self.s2 = nn.Conv2d(384, c, 1)
        self.s1 = nn.Conv2d(192, c, 1)
        self.fuse16 = nn.Conv2d(c * 2, c, 1)
        self.refine16 = residual_block(c)
        self.up8 = nn.Sequential(nn.Conv2d(c, c * 4, 1), nn.PixelShuffle(2))
        self.fuse8 = nn.Conv2d(c * 2, c, 1)
        self.refine8 = residual_block(c)
        self.up4 = nn.Sequential(nn.Conv2d(c, c * 4, 1), nn.PixelShuffle(2))
        self.output = nn.Conv2d(c, 256, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, context, restored, features):
        s1, s2 = features["s1"].float(), features["s2"].float()
        if (
            s2.shape[1] != 384
            or s1.shape[1] != 192
            or s2.shape[-2:] != context.shape[-2:]
            or s1.shape[-2:] != tuple(2 * x for x in context.shape[-2:])
            or restored.shape[-2:] != tuple(4 * x for x in context.shape[-2:])
        ):
            raise ValueError("Detail recovery requires native /8, /16 and /4 grids")
        x = self.fuse16(torch.cat((self.context(context), self.s2(s2)), dim=1))
        x = x + self.refine16(x)
        x = self.fuse8(torch.cat((self.up8(x), self.s1(s1)), dim=1))
        x = x + self.refine8(x)
        return restored + self.output(self.up4(x))
