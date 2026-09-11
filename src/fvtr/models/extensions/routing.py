"""Reuse every Omega block's weights with explicit time/camera attention routes."""

import torch
import torch.nn.functional as F


def metadata_for(images, metadata=None, context=None):
    b, v = images.shape[:2]
    if metadata is None:
        if context is not None and context.plan.size > 1:
            raise ValueError("SP requires global sequence metadata")
        indices = torch.arange(v, device=images.device).expand(b, -1)
        return dict(
            sequence_indices=indices,
            time_ids=indices,
            camera_ids=torch.zeros_like(indices),
        )
    result = {}
    for key in ("sequence_indices", "time_ids", "camera_ids"):
        value = metadata[key].to(images.device)
        if value.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError(f"{key} must contain integer IDs")
        if value.shape != (b, v) or value.min() < 0:
            raise ValueError(f"Invalid {key} metadata")
        result[key] = value
    shape = None
    for row in range(b):
        pairs = list(
            zip(result["time_ids"][row].tolist(), result["camera_ids"][row].tolist())
        )
        if pairs != sorted(set(pairs)):
            raise ValueError(
                "Frames must be unique and ordered by global time then camera"
            )
        dimensions = (len({p[0] for p in pairs}), len({p[1] for p in pairs}))
        if dimensions[0] * dimensions[1] != v or (
            shape is not None and dimensions != shape
        ):
            raise ValueError(
                "Every batch scene must have the same rectangular time/camera layout"
            )
        shape = dimensions
        indices = result["sequence_indices"][row].tolist()
        if indices != sorted(set(indices)):
            raise ValueError("Global sequence indices must be strictly increasing")
        if context is None and indices.count(0) != 1:
            raise ValueError(
                "A full scene/window must include its unique first reference frame"
            )
    return result


def camera_roles(parameter, sequence_indices):
    roles = (sequence_indices != 0).long()
    return parameter[0, roles]


def context_block(block, tokens, context=None):
    if context is None or context.plan.size == 1:
        return block(tokens, None)
    if block.sample_drop_ratio:
        raise ValueError("Context attention does not support stochastic depth")
    attention = block.attn
    b, n, c = tokens.shape
    qkv = attention.qkv(block.norm1(tokens)).reshape(
        b, n, 3, attention.num_heads, c // attention.num_heads
    )
    q, k, v = [value.transpose(1, 2) for value in qkv.unbind(2)]
    if attention.use_qk_norm:
        q, k = attention.q_norm(q), attention.k_norm(k)
    # FastViT/FFN/DPT remain local. Exchange projected attention K/V only.
    kv = context.gather(torch.stack([k, v], 0), dim=3)
    out = (
        F.scaled_dot_product_attention(q, kv[0], kv[1]).transpose(1, 2).reshape(b, n, c)
    )
    out = attention.proj_drop(attention.proj(out))
    tokens = tokens + block.ls1(out)
    return tokens + block.ls2(block.mlp(block.norm2(tokens)))


def route_block(block, tokens, route, prefix, metadata, context=None, scene_count=0):
    b, views, n, c = tokens.shape
    if route == "local":
        return block(tokens.reshape(b * views, n, c), None).reshape_as(tokens)
    selected = None
    if route == "register":
        selected = torch.arange(prefix, device=tokens.device)
    elif route == "scene":
        if scene_count < 1:
            raise ValueError("Scene attention requires explicit new scene tokens")
        selected = torch.tensor(
            [0] + list(range(17, 17 + scene_count)), device=tokens.device
        )
    if selected is not None:
        x = tokens.index_select(2, selected)
        out = context_block(block, x.reshape(b, -1, c), context).reshape_as(x)
        return tokens.index_copy(2, selected, out)
    if route == "global":
        return context_block(
            block, tokens.reshape(b, views * n, c), context
        ).reshape_as(tokens)
    if route not in ("cross_view", "temporal"):
        raise ValueError(f"Unknown attention route: {route}")
    if context is not None:
        t, cams = context.plan.local_times, context.plan.local_cameras
    else:
        t = len(torch.unique(metadata["time_ids"][0]))
        cams = len(torch.unique(metadata["camera_ids"][0]))
    if t * cams != views:
        raise ValueError("FVTR attention requires a rectangular time-major camera grid")
    x = tokens.reshape(b, t, cams, n, c)
    if route == "cross_view":
        x = x.reshape(b * t, cams * n, c)
        comm = (
            context
            if context is not None and context.plan.layout.axis == "camera"
            else None
        )
        return context_block(block, x, comm).reshape_as(tokens)
    x = x.permute(0, 2, 1, 3, 4).reshape(b * cams, t * n, c)
    comm = (
        context if context is not None and context.plan.layout.axis == "time" else None
    )
    out = context_block(block, x, comm).reshape(b, cams, t, n, c)
    return out.permute(0, 2, 1, 3, 4).reshape_as(tokens)


def run_aggregator(
    aggregator,
    tokens,
    grid_hw,
    prefix,
    metadata,
    context=None,
    fvtr=None,
    scene_count=0,
    start=0,
    stop=None,
):
    """Front groups are cacheable; tail still consumes the current complete window."""
    b, v, n, c = tokens.shape
    sin, cos = aggregator.rope_embed(H=grid_hw[0], W=grid_hw[1])
    rope = (
        sin.to(tokens.device, dtype=torch.float32),
        cos.to(tokens.device, dtype=torch.float32),
    )
    outputs = [None] * aggregator.depth
    stop = aggregator.depth if stop is None else stop
    for i in range(start, stop):
        frame = aggregator._run_block(
            aggregator.frame_blocks[i], tokens.reshape(b * v, n, c), rope
        ).reshape_as(tokens)
        route = aggregator.inter_frame_attention_types[i]
        if fvtr and fvtr.get("enabled", False):
            if i < fvtr.get("front_layers", 4):
                route = "cross_view"
            elif route != "register":
                route = fvtr.get("tail_attention", "temporal")
        tokens = route_block(
            aggregator.inter_frame_blocks[i],
            frame,
            route,
            prefix,
            metadata,
            context,
            scene_count,
        )
        if i in aggregator.cached_layer_indices:
            outputs[i] = torch.cat([frame, tokens], -1)
    return tokens, outputs


def geometry_heads(backend, features, prefix, grid_hw, images, context=None):
    with torch.autocast(device_type=images.device.type, enabled=False):
        camera_features = features
        if context is not None and context.plan.size > 1:
            camera_features = [None] * len(features)
            camera_features[-1] = context.gather_frames(features[-1][:, :, :17])
        pose = backend.camera_head(camera_features, patch_token_start=17)
        if context is not None and context.plan.size > 1:
            pose = pose.index_select(
                1, torch.tensor(context.plan.indices, device=pose.device)
            )
        depth, confidence = backend.dense_head(
            features, images=images, patch_token_start=prefix, grid_hw=grid_hw
        )
    return dict(pose_enc=pose, depth_coarse=depth[..., 0], confidence_coarse=confidence)
