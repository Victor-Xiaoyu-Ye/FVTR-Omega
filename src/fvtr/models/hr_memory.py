"""Bounded native S2/S3 memory for frame-local DPT feature restoration."""

import torch
from torch import nn

CONFIG = {"version": 2, "tokens_per_frame": 64, "channels": 128, "heads": 4}
QUERY_CHUNK_SIZE = 1024


def spatial_encoding(height, width, device):
    """Fixed normalized Fourier coordinates, shared by memory and depth queries."""
    y = (torch.arange(height, device=device).float() + 0.5) / height
    x = (torch.arange(width, device=device).float() + 0.5) / width
    y, x = torch.meshgrid(y, x, indexing="ij")
    frequencies = torch.arange(1, 33, device=device).float() * torch.pi
    x, y = x.reshape(-1, 1) * frequencies, y.reshape(-1, 1) * frequencies
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1)[None]


class HighResMemory(nn.Module):
    """Keep dense features local; expose only 64 compact tokens per local frame.

    ``encode`` preserves [scene, frame] axes for the caller's differentiable
    scene-parallel gather. ``forward`` operates on a DPT frame chunk flattened in
    exactly the same scene-major order as its memory and scene-token inputs. No
    global dense maps or frame permutations are created here. The query encoder
    reads native S2/S3 samples; dense decoding reads 64 local + 8 scene keys.
    """

    def __init__(self, config):
        super().__init__()
        if config != CONFIG or any(type(config[key]) is not int for key in CONFIG):
            raise ValueError("Unsupported high_res_memory configuration")
        c = config["channels"]
        self.s2 = nn.Linear(384, c)
        self.s3 = nn.Linear(768, c)
        self.position = nn.Parameter(torch.empty(1, 64, c))
        nn.init.normal_(self.position, std=0.02)
        self.encode_norm = nn.LayerNorm(c)
        self.encoder_attention = nn.MultiheadAttention(
            c, config["heads"], batch_first=True
        )
        self.query = nn.Conv2d(256, c, 1)
        self.query_norm = nn.LayerNorm(c)
        self.memory_norm = nn.LayerNorm(c)
        self.attention = nn.MultiheadAttention(c, config["heads"], batch_first=True)
        self.output = nn.Conv2d(c, 256, 1)
        # The entire new branch is initially an exact identity. Gradients first
        # train this projection, then reach memory/scene/query paths next update.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, features):
        if not isinstance(features, dict) or not {"s2", "s3"}.issubset(features):
            raise ValueError("High-res memory requires native S2/S3 feature maps")
        s2, s3 = features["s2"], features["s3"]
        if (
            s2.ndim != 5
            or s3.ndim != 5
            or s2.shape[:2] != s3.shape[:2]
            or s2.shape[2] != 384
            or s3.shape[2] != 768
            or s2.shape[-2:] != tuple(2 * size for size in s3.shape[-2:])
            or any(size == 0 for size in (*s2.shape, *s3.shape))
            or s2.device != s3.device
        ):
            raise ValueError(
                "High-res memory requires aligned [B,V,384,H/16,W/16] "
                "and [B,V,768,H/32,W/32]"
            )
        b, v = s2.shape[:2]
        with torch.autocast(device_type=s2.device.type, enabled=False):
            native = []
            for value, projection in ((s2, self.s2), (s3, self.s3)):
                h, w = value.shape[-2:]
                value = (
                    value.reshape(b * v, *value.shape[2:])
                    .flatten(2)
                    .transpose(1, 2)
                    .float()
                )
                native.append(projection(value) + spatial_encoding(h, w, value.device))
            # Learned queries attend the ORIGINAL spatial samples. Do not average
            # to 8x8 before querying: that would discard thin structures upfront.
            keys = self.encode_norm(torch.cat(native, dim=1))
            queries = self.position.expand(b * v, -1, -1)
            update, _ = self.encoder_attention(
                self.encode_norm(queries), keys, keys, need_weights=False
            )
            memory = self.encode_norm(queries + update)
            return memory.reshape(b, v, 64, 128)

    def forward(self, fused, memory, scene_context):
        local_only = getattr(self, "local_context_only", False)
        valid_context = (
            scene_context is None
            if local_only
            else (
                isinstance(scene_context, torch.Tensor)
                and fused.ndim == 4
                and scene_context.shape == (fused.shape[0], 8, 128)
                and scene_context.device == fused.device
            )
        )
        if (
            fused.ndim != 4
            or fused.shape[1] != 256
            or any(size == 0 for size in fused.shape)
            or memory.shape != (fused.shape[0], 64, 128)
            or not valid_context
            or memory.device != fused.device
        ):
            raise ValueError(
                "High-res memory requires aligned local DPT frames, "
                "64 memory tokens and the declared scene context policy"
            )
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            context = None if local_only else scene_context.float()
            query = self.query(fused).flatten(2).transpose(1, 2)
            if local_only:
                query = self.query_norm(
                    query + spatial_encoding(*fused.shape[-2:], fused.device)
                )
                keys = self.memory_norm(memory.float())
            else:
                query = self.query_norm(
                    query
                    + context.mean(dim=1, keepdim=True)
                    + spatial_encoding(*fused.shape[-2:], fused.device)
                )
                keys = self.memory_norm(torch.cat((memory.float(), context), dim=1))
            updates = []
            # Bound each attention workspace even if SDPA selects a math kernel.
            # Training DPT checkpointing belongs to the caller and recomputes the
            # complete frame branch; chunking alone is not activation checkpointing.
            for chunk in query.split(QUERY_CHUNK_SIZE, dim=1):
                update, _ = self.attention(chunk, keys, keys, need_weights=False)
                updates.append(update)
            update = torch.cat(updates, dim=1).transpose(1, 2)
            update = update.reshape(fused.shape[0], 128, *fused.shape[-2:])
            return fused + self.output(update)
