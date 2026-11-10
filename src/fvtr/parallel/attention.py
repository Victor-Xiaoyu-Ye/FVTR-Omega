"""Exact Omega attention with local queries/MLPs and scene-global K/V."""

import torch
from torch.nn import functional as F

from .collectives import gather_frames


def scene_attention_block(block, tokens, parallel):
    """Preserve pretrained weights, Q/K norm, masked K bias and LayerScale.

    No global dense token output is built. Only K/V cross frame owners; their
    autograd SUM returns all local-query contributions to the owning rank.
    Caller owns non-reentrant checkpointing, including these collectives.
    """
    if parallel is None or parallel.size == 1:
        return block(tokens, None)
    if block.sample_drop_ratio or block.attn.proj_drop.p:
        raise ValueError("SP attention requires deterministic pretrained blocks")
    attention = block.attn
    b, n, c = tokens.shape
    qkv = attention.qkv(block.norm1(tokens))
    qkv = qkv.reshape(b, n, 3, attention.num_heads, c // attention.num_heads)
    q, k, v = (item.transpose(1, 2) for item in qkv.unbind(2))
    if attention.use_qk_norm:
        q, k = attention.q_norm(q), attention.k_norm(k)
    # Stack to issue one collective per block, rather than one for each K and V.
    kv = gather_frames(torch.stack((k, v), dim=0), parallel, dim=3)
    attended = F.scaled_dot_product_attention(q, kv[0], kv[1])
    attended = attended.transpose(1, 2).reshape(b, n, c)
    residual = attention.proj_drop(attention.proj(attended))
    tokens = tokens + block.ls1(residual)
    return tokens + block.ls2(block.mlp(block.norm2(tokens)))
