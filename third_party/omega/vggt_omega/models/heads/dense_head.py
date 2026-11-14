# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Inspired by https://github.com/DepthAnything/Depth-Anything-V2

import math
from functools import partial
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .utils import create_uv_grid, position_grid_to_embed


class DenseHead(nn.Module):
    """Dense prediction head used by the released VGGT-Omega checkpoints."""

    def __init__(
        self,
        dim_in: int = 2048,
        patch_size: int = 16,
        features: int = 256,
        out_channels: list[int] = [256, 512, 1024, 1024],
        intermediate_layer_idx: list[int] = [4, 11, 17, 23],
    ) -> None:
        super().__init__()

        if patch_size % 4 != 0:
            raise ValueError(
                "DenseHead expects patch_size divisible by 4 because the fused feature is decoded "
                f"from 1/4 scale. Got patch_size={patch_size}."
            )

        self.patch_size = patch_size
        self.intermediate_layer_idx = intermediate_layer_idx
        self.final_shuffle_factor = patch_size // 4
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)

        self.projects = nn.ModuleList(
            [nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0) for oc in out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                _make_dense_resize_layer(channels=out_channels[0], resize_scale=4.0),
                _make_dense_resize_layer(channels=out_channels[1], resize_scale=2.0),
                _make_dense_resize_layer(channels=out_channels[2], resize_scale=1.0),
                _make_dense_resize_layer(channels=out_channels[3], resize_scale=0.5),
            ]
        )

        self.scratch = _make_scratch(out_channels, features)
        self.scratch.stem_transpose = None
        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        self.proj = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        self.proj_conf = _make_prediction_head(
            features,
            self.final_shuffle_factor**2,
        )
        _init_small_conf_prediction_head(self.proj_conf)

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_chunk_size: int | None = 8,
        grid_hw: tuple[int, int] | None = None,
        depth_feature_upsampler: nn.Module | None = None,
        depth_feature_refiner: nn.Module | None = None,
        encoder_features: dict | None = None,
        diagnostics: dict | None = None,
        checkpoint_frames: bool = False,
        detail_recovery: nn.Module | None = None,
        quality_outputs: bool = False,
        hr_memory: nn.Module | None = None,
        frame_memory: torch.Tensor | None = None,
        scene_context: torch.Tensor | None = None,
        identity_detail: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patch_token_start is None:
            raise ValueError("patch_token_start is required for DenseHead")
        if type(identity_detail) is not bool or (
            identity_detail and (detail_recovery is not None or depth_feature_refiner is not None)
        ):
            raise ValueError("Identity detail requires both spatial residual paths disabled")

        _, num_frames, _, _, _ = images.shape

        # Each frame is decoded independently after scene attention. Bound the
        # recomputation region as well as the forward chunk: chunking alone still
        # retains every chunk's dense activations until the shared loss backward.
        run = self._forward_impl
        if checkpoint_frames and self.training and torch.is_grad_enabled():
            run = partial(checkpoint, run, use_reentrant=False)

        if frames_chunk_size is None or frames_chunk_size >= num_frames:
            return run(aggregated_tokens_list, images, patch_token_start, grid_hw=grid_hw,
                                      depth_feature_upsampler=depth_feature_upsampler,
                                      depth_feature_refiner=depth_feature_refiner, encoder_features=encoder_features,
                                      diagnostics=diagnostics, detail_recovery=detail_recovery,
                                      quality_outputs=quality_outputs, hr_memory=hr_memory,
                                      frame_memory=frame_memory, scene_context=scene_context,
                                      identity_detail=identity_detail)

        assert frames_chunk_size > 0

        depth_chunks = []
        depth_conf_chunks = []
        coarse_chunks = []
        diagnostic_chunks = []
        for frames_start_idx in range(0, num_frames, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, num_frames)
            chunk_diagnostics = {} if diagnostics is not None else None
            result = run(
                aggregated_tokens_list,
                images,
                patch_token_start,
                frames_start_idx,
                frames_end_idx,
                grid_hw=grid_hw,
                depth_feature_upsampler=depth_feature_upsampler,
                depth_feature_refiner=depth_feature_refiner, encoder_features=encoder_features,
                diagnostics=chunk_diagnostics,
                detail_recovery=detail_recovery, quality_outputs=quality_outputs,
                hr_memory=hr_memory, frame_memory=frame_memory, scene_context=scene_context,
                identity_detail=identity_detail,
            )
            depth_chunk, depth_conf_chunk = result[:2]
            if quality_outputs:
                coarse_chunks.append(result[2])
            depth_chunks.append(depth_chunk)
            depth_conf_chunks.append(depth_conf_chunk)
            if chunk_diagnostics is not None:
                diagnostic_chunks.append(chunk_diagnostics)

        if diagnostics is not None:
            diagnostics.update({k: torch.cat([chunk[k] for chunk in diagnostic_chunks], dim=1)
                                for k in diagnostic_chunks[0]})
        result = (torch.cat(depth_chunks, dim=1), torch.cat(depth_conf_chunks, dim=1))
        return (*result, torch.cat(coarse_chunks, dim=1)) if quality_outputs else result

    def _forward_impl(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        images: torch.Tensor,
        patch_token_start: int,
        frames_start_idx: int | None = None,
        frames_end_idx: int | None = None,
        grid_hw: tuple[int, int] | None = None,
        depth_feature_upsampler: nn.Module | None = None,
        depth_feature_refiner: nn.Module | None = None,
        encoder_features: dict | None = None,
        diagnostics: dict | None = None,
        detail_recovery: nn.Module | None = None,
        quality_outputs: bool = False,
        hr_memory: nn.Module | None = None,
        frame_memory: torch.Tensor | None = None,
        scene_context: torch.Tensor | None = None,
        identity_detail: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        batch_size, num_frames, _, height, width = images.shape
        patch_h, patch_w = grid_hw if grid_hw is not None else (height // self.patch_size, width // self.patch_size)

        multi_scale_features = []
        for feature_idx, layer_idx in enumerate(self.intermediate_layer_idx):
            x = aggregated_tokens_list[layer_idx]
            if x is None:
                raise ValueError(f"Aggregator did not cache layer {layer_idx}, which DenseHead needs.")
            x = x[:, :, patch_token_start:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            if x.dtype != torch.float32:
                x = x.float()

            x = x.reshape(batch_size * num_frames, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[feature_idx](x)
            x = self._apply_pos_embed(x, width, height)
            x = self.resize_layers[feature_idx](x)
            multi_scale_features.append(x)

        if diagnostics is not None and (torch.is_grad_enabled() or depth_feature_refiner is None):
            raise ValueError("Refinement diagnostics require a skip and no_grad evaluation")
        branch_stats = {} if diagnostics is not None else None
        local_features = None
        if depth_feature_refiner is not None or detail_recovery is not None:
            if encoder_features is None:
                raise ValueError("Encoder features required by depth refiner")
            local_features = {}
            for name, value in encoder_features.items():
                if frames_start_idx is not None:
                    value = value[:, frames_start_idx:frames_end_idx]
                local_features[name] = value.reshape(batch_size * num_frames, *value.shape[2:])
        pyramid = getattr(depth_feature_refiner, "placement", "late") == "pyramid"
        if pyramid:
            levels = self.scratch_project(multi_scale_features)
            fused = self.scratch_fuse(levels)
            depth_features = self.scratch_fuse(depth_feature_refiner.pyramid(levels, local_features, branch_stats))
            depth_features = self._apply_pos_embed(depth_features, width, height)
        else:
            fused = self.scratch_forward(multi_scale_features)
        fused = self._apply_pos_embed(fused, width, height)
        if not pyramid:
            depth_features = fused
            if depth_feature_refiner is not None:
                depth_features = depth_feature_refiner(fused, local_features, diagnostics=branch_stats)
        if hr_memory is not None:
            local_only = getattr(hr_memory, "local_context_only", False)
            if frame_memory is None or (scene_context is None and not local_only):
                raise ValueError("HR memory requires frame memory and independent scene context")
            local_memory = frame_memory
            if frames_start_idx is not None:
                local_memory = local_memory[:, frames_start_idx:frames_end_idx]
            local_memory = local_memory.reshape(batch_size * num_frames, 64, 128)
            local_context = None
            if scene_context is not None:
                local_context = scene_context[:, None].expand(-1, num_frames, -1, -1)
                local_context = local_context.reshape(batch_size * num_frames, 8, 128)
            # Keep the original fused path for confidence and detail context.
            # Only the depth feature path receives the new zero-start residual.
            depth_features = hr_memory(depth_features, local_memory, local_context)
        depth_features = depth_feature_upsampler(depth_features) if depth_feature_upsampler is not None else depth_features
        coarse = None
        if quality_outputs:
            if detail_recovery is None and not identity_detail:
                raise ValueError("Quality outputs require detail recovery")
            coarse = F.pixel_shuffle(self.proj(depth_features), self.final_shuffle_factor)
            coarse = coarse.permute(0, 2, 3, 1).exp()
            coarse = coarse.view(batch_size, num_frames, *coarse.shape[1:])
        if detail_recovery is not None:
            depth_features = detail_recovery(fused, depth_features, local_features)
        depth_logits = self.proj(depth_features)
        depth_logits = F.pixel_shuffle(depth_logits, self.final_shuffle_factor)
        depth_logits = depth_logits.permute(0, 2, 3, 1)

        confidence_logits = self.proj_conf(fused)
        confidence_logits = F.pixel_shuffle(confidence_logits, self.final_shuffle_factor)
        confidence_logits = confidence_logits.permute(0, 2, 3, 1).squeeze(-1)

        depth = torch.exp(depth_logits)
        depth_conf = 1.0 + torch.exp(confidence_logits)

        depth = depth.view(batch_size, num_frames, *depth.shape[1:])
        depth_conf = depth_conf.view(batch_size, num_frames, *depth_conf.shape[1:])
        if diagnostics is not None:
            off_features = depth_feature_upsampler(fused) if depth_feature_upsampler is not None else fused
            off = F.pixel_shuffle(self.proj(off_features), self.final_shuffle_factor).exp()
            diagnostics["depth_skip_off"] = off[:, 0].reshape(batch_size, num_frames, *off.shape[-2:])
            diagnostics.update({k: value.reshape(batch_size, num_frames) for k, value in branch_stats.items()})

        if depth.dtype != torch.float32 or depth_conf.dtype != torch.float32:
            raise TypeError(f"DenseHead outputs must be fp32, got depth={depth.dtype}, conf={depth_conf.dtype}")

        return (depth, depth_conf, coarse) if quality_outputs else (depth, depth_conf)

    def _apply_pos_embed(self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1) -> torch.Tensor:
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=width / height, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def scratch_forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        return self.scratch_fuse(self.scratch_project(features))

    def scratch_project(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        return [layer_1_rn, layer_2_rn, layer_3_rn, layer_4_rn]

    def scratch_fuse(self, levels: list[torch.Tensor]) -> torch.Tensor:
        layer_1_rn, layer_2_rn, layer_3_rn, layer_4_rn = levels
        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        return self.scratch.refinenet1(out, layer_1_rn, size=layer_1_rn.shape[2:])


def _make_dense_resize_layer(channels: int, resize_scale: float) -> nn.Module:
    if resize_scale == 1.0:
        return nn.Identity()

    if resize_scale == 0.5:
        return nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    upsample_scale = int(resize_scale)
    return nn.ConvTranspose2d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=upsample_scale,
        stride=upsample_scale,
        padding=0,
    )


def _make_prediction_head(in_channels: int, out_channels: int) -> nn.Module:
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)


def _init_small_conf_prediction_head(proj: nn.Module) -> None:
    if not isinstance(proj, nn.Conv2d):
        raise TypeError(f"Unsupported confidence projection layer: {type(proj)}")

    nn.init.zeros_(proj.weight)
    if proj.bias is None:
        raise ValueError("Small confidence init requires a bias term for proj_conf")

    # With expp1 confidence activation this starts from conf ~= 1.05.
    nn.init.constant_(proj.bias, math.log(1.05 - 1.0))


def _make_fusion_block(features: int, has_residual: bool = True) -> nn.Module:
    return FeatureFusionBlock(
        features,
        nn.ReLU(inplace=False),
        has_residual=has_residual,
    )


def _make_scratch(in_shape: list[int], out_shape: int) -> nn.Module:
    scratch = nn.Module()
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape, kernel_size=3, stride=1, padding=1, bias=False)
    return scratch


class ResidualConvUnit(nn.Module):
    def __init__(self, features: int, activation: nn.Module) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1, bias=True)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, activation: nn.Module, has_residual: bool = True) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, kernel_size=1, stride=1, padding=0, bias=True)
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = ResidualConvUnit(features, activation)
        self.resConfUnit2 = ResidualConvUnit(features, activation)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, size: Tuple[int, int] | None = None) -> torch.Tensor:
        output = x
        if self.has_residual:
            if residual is None:
                raise ValueError("FeatureFusionBlock requires a residual tensor when has_residual=True")
            output = output + self.resConfUnit1(residual)

        output = self.resConfUnit2(output)
        output = custom_interpolate(output, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(output)


def custom_interpolate(
    x: torch.Tensor,
    size: Tuple[int, int] | None = None,
    scale_factor: float | None = None,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> torch.Tensor:
    if size is None:
        if scale_factor is None:
            raise ValueError("custom_interpolate requires either size or scale_factor")
        size = (
            int(x.shape[-2] * scale_factor),
            int(x.shape[-1] * scale_factor),
        )

    if tuple(x.shape[-2:]) == tuple(size):
        return x

    int_max = 1610612736
    input_elements = size[0] * size[1] * x.shape[0] * x.shape[1]
    if input_elements <= int_max:
        return F.interpolate(x, size=size, mode=mode, align_corners=align_corners)

    chunks = torch.chunk(x, chunks=(input_elements // int_max) + 1, dim=0)
    interpolated_chunks = [
        F.interpolate(
            chunk,
            size=size,
            mode=mode,
            align_corners=align_corners,
        )
        for chunk in chunks
    ]
    return torch.cat(interpolated_chunks, dim=0).contiguous()
