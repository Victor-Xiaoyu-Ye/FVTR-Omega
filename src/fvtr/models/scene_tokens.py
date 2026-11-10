"""Independent scene summaries conditioning geometry and dense restoration."""

import torch
from torch import nn

CONFIG = {"version": 2, "tokens": 8, "channels": 128, "heads": 4}


class SceneTokens(nn.Module):
    """Update eight learned queries from one scene's gathered S2/S3 memory.

    The leading batch dimension always identifies independent scenes. The caller
    may differentiably gather compact memory across frame owners, but must never
    concatenate different scenes along the memory dimension. These queries are
    unrelated to Omega's camera/register prefix and do not alter its RoPE grid.
    """

    def __init__(self, config):
        super().__init__()
        if config != CONFIG or any(type(config[key]) is not int for key in CONFIG):
            raise ValueError("Unsupported scene_tokens configuration")
        c = config["channels"]
        self.tokens = nn.Parameter(torch.empty(1, config["tokens"], c))
        nn.init.normal_(self.tokens, std=0.02)
        self.query_norm = nn.LayerNorm(c)
        self.memory_norm = nn.LayerNorm(c)
        self.attention = nn.MultiheadAttention(c, config["heads"], batch_first=True)
        self.ffn_norm = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, c * 2), nn.GELU(), nn.Linear(c * 2, c))
        self.output_norm = nn.LayerNorm(c)
        self.injection_layers = (4, 11, 17)
        self.geometry_query = nn.Linear(1024, c)
        self.geometry_attention = nn.MultiheadAttention(
            c, config["heads"], batch_first=True
        )
        self.geometry_output = nn.Linear(c, 1024)
        nn.init.zeros_(self.geometry_output.weight)
        nn.init.zeros_(self.geometry_output.bias)

    def inject(self, tokens, scene_context):
        """Eight scene keys condition local camera/register/patch tokens.

        This residual preserves the parent's initial forward and its 17-prefix
        and RoPE identities. It augments the retained Omega attention schedule;
        it does not claim to have replaced its pretrained global layers.
        """
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            query = self.query_norm(self.geometry_query(tokens.float()))
            context = self.output_norm(scene_context.float())
            update, _ = self.geometry_attention(
                query, context, context, need_weights=False
            )
            return tokens + self.geometry_output(update).to(tokens.dtype)

    def forward(self, global_memory):
        if global_memory.ndim not in (3, 4) or global_memory.shape[-1] != 128:
            raise ValueError("Scene tokens require [B,M,128] or [B,V,64,128] memory")
        if global_memory.ndim == 4 and global_memory.shape[-2] != 64:
            raise ValueError("Scene memory must contain exactly 64 tokens per frame")
        if any(size == 0 for size in global_memory.shape):
            raise ValueError("Scene tokens require nonempty scenes and memory")
        count = global_memory.shape[1]
        if global_memory.ndim == 4:
            count *= global_memory.shape[2]
        if count > 16 * 64:
            raise ValueError(
                "Scene memory exceeds the sixteen-frame compact-token budget"
            )
        with torch.autocast(device_type=global_memory.device.type, enabled=False):
            memory = global_memory.float().reshape(global_memory.shape[0], -1, 128)
            memory = self.memory_norm(memory)
            tokens = self.tokens.expand(memory.shape[0], -1, -1)
            update, _ = self.attention(
                self.query_norm(tokens), memory, memory, need_weights=False
            )
            tokens = tokens + update
            tokens = tokens + self.ffn(self.ffn_norm(tokens))
            return self.output_norm(tokens)
