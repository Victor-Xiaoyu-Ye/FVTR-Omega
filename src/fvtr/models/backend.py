"""Reuse Omega weights and attention order with externally supplied patch tokens."""

import torch
from torch import nn

from . import vendor  # noqa: F401 - registers pinned Omega import path
from .depth_upsampler import build_depth_upsampler
from .depth_skip import DepthSkip
from .detail_recovery import DetailRecovery
from vggt_omega.models.aggregator import Aggregator, slice_expand_and_flatten
from vggt_omega.models.heads import CameraHead, DenseHead


class TokenAggregator(Aggregator):
    def __init__(self, use_checkpoint=True):
        super().__init__(patch_embed=nn.Identity(), use_checkpoint=use_checkpoint)

    def _run_block(self, block, tokens, rope_sincos):
        if not getattr(self, "checkpoint_trainable_blocks_only", False):
            return super()._run_block(block, tokens, rope_sincos)
        if self.use_checkpoint and block.training and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                block, tokens, rope_sincos, use_reentrant=False
            )
        return block(tokens, rope_sincos)

    def forward(
        self,
        patch_tokens,
        grid_hw,
        parallel=None,
        scene_module=None,
        scene_context=None,
    ):
        b, v, n, c = patch_tokens.shape
        if n != grid_hw[0] * grid_hw[1] or c != self.camera_token.shape[-1]:
            raise ValueError("Patch token/grid mismatch")
        size = parallel.size if parallel is not None else 1
        total_views = v * size

        def prefix(value):
            expanded = slice_expand_and_flatten(value, b, total_views)
            expanded = expanded.reshape(b, total_views, -1, c)
            if size > 1:
                expanded = expanded[:, parallel.frame_slice(total_views)]
            return expanded.reshape(b * v, -1, c)

        cameras, registers = prefix(self.camera_token), prefix(self.register_token)
        tokens = torch.cat(
            [cameras, registers, patch_tokens.reshape(b * v, n, c)], dim=1
        )
        count = tokens.shape[1]
        with torch.no_grad():
            sin, cos = self.rope_embed(H=grid_hw[0], W=grid_hw[1])
            rope = (
                sin.to(tokens.device, dtype=torch.float32),
                cos.to(tokens.device, dtype=torch.float32),
            )
        outputs = []
        for i in range(self.depth):
            tokens, frame = self._run_frame_block(tokens, b, v, count, c, i, rope)
            if scene_module is not None and i in scene_module.injection_layers:
                tokens = scene_module.inject(
                    tokens.reshape(b, v * count, c), scene_context
                )
            if size > 1:
                from fvtr.parallel.attention import scene_attention_block

                block = self.inter_frame_blocks[i]
                local = tokens.reshape(b, v, count, c)
                register_only = self.inter_frame_attention_types[i] == "register"
                selected = (
                    local[:, :, : self.patch_token_start] if register_only else local
                )
                selected = selected.reshape(b, -1, c)

                def apply(value, current=block):
                    return scene_attention_block(current, value, parallel)

                if self.use_checkpoint and self.training and torch.is_grad_enabled():
                    selected = torch.utils.checkpoint.checkpoint(
                        apply, selected, use_reentrant=False
                    )
                else:
                    selected = apply(selected)
                selected = selected.reshape(b, v, -1, c)
                tokens = (
                    torch.cat((selected, local[:, :, self.patch_token_start :]), 2)
                    if register_only
                    else selected
                )
            else:
                tokens = self._run_inter_frame_attention_block(
                    tokens, b, v, count, c, i, self.inter_frame_attention_types[i]
                )
            outputs.append(
                torch.cat([frame, tokens], dim=-1)
                if i in self.cached_layer_indices
                else None
            )
        return outputs, self.patch_token_start


class GeometryBackend(nn.Module):
    def __init__(
        self,
        checkpoint,
        use_checkpoint=True,
        depth_upsampler=None,
        depth_skip=None,
        detail_recovery=None,
        high_res_memory=None,
        scene_tokens=None,
        depth_upsampler_seed=None,
    ):
        super().__init__()
        self.aggregator = TokenAggregator(use_checkpoint)
        self.camera_head = CameraHead(dim_in=2048)
        self.dense_head = DenseHead(dim_in=2048, patch_size=16)
        state = torch.load(
            str(checkpoint), map_location="cpu", weights_only=True, mmap=True
        )
        if "model" in state:
            state = state["model"]
        if "state_dict" in state:
            state = state["state_dict"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        allowed = ("aggregator.patch_embed.", "text_alignment_head.")
        retained = {k: v for k, v in state.items() if not k.startswith(allowed)}
        self.load_state_dict(retained, strict=True)
        self.load_report = dict(
            loaded_tensors=len(retained),
            omitted_frontend_tensors=len(state) - len(retained),
        )
        # Load every pretrained tensor strictly before registering new parameters.
        self.depth_upsampler = (
            build_depth_upsampler(depth_upsampler, seed=depth_upsampler_seed)
            if depth_upsampler is not None
            else None
        )
        self.depth_skip = None
        if depth_skip is not None:
            # Adding the ablation branch must not shift the original training RNG.
            with torch.random.fork_rng(devices=[]):
                self.depth_skip = DepthSkip(depth_skip)
        self.detail_recovery = None
        if detail_recovery is not None:
            with torch.random.fork_rng(devices=[]):
                self.detail_recovery = DetailRecovery(detail_recovery)
        self.hr_memory = None
        self.scene_tokens = None
        if (high_res_memory is None) != (scene_tokens is None):
            raise ValueError("High-Res Memory and Scene Tokens form one explicit path")
        if high_res_memory is not None:
            from .hr_memory import HighResMemory
            from .scene_tokens import SceneTokens

            with torch.random.fork_rng(devices=[]):
                self.hr_memory = HighResMemory(high_res_memory)
                self.scene_tokens = SceneTokens(scene_tokens)

    def forward(
        self,
        tokens,
        grid_hw,
        images,
        encoder_features=None,
        refinement_diagnostics=False,
        quality_auxiliary=False,
        scene_parallel=None,
    ):
        from fvtr.parallel import gather_frames

        # Dense encoder/decoder tensors stay local. Only compact tokens cross SP.
        local_views = tokens.shape[1]
        frame_memory, scene_context = None, None
        ablation = getattr(self, "module_ablation_mode", "full")
        hr_memory = getattr(self, "hr_memory", None)
        scene_module = getattr(self, "scene_tokens", None)
        if ablation == "no_query_context":
            hr_memory, scene_module = None, None
        elif ablation == "no_scene_context":
            scene_module = None
        if hr_memory is not None:
            frame_memory = hr_memory.encode(encoder_features)
            if scene_module is not None:
                global_memory = (
                    gather_frames(frame_memory, scene_parallel, dim=1)
                    if scene_parallel is not None
                    else frame_memory
                )
                scene_context = scene_module(global_memory)
        if scene_parallel is not None or hr_memory is not None:
            features, start = self.aggregator(
                tokens,
                grid_hw,
                scene_parallel,
                scene_module,
                scene_context,
            )
        else:
            features, start = self.aggregator(tokens, grid_hw)
        diagnostics = {} if refinement_diagnostics else None
        checkpoint_depth = (
            getattr(self, "depth_head_activation_checkpointing", False)
            and self.training
            and torch.is_grad_enabled()
        )
        # Preserve pretrained FP32 heads; only the external grid is new.
        with torch.autocast(device_type=images.device.type, enabled=False):
            if scene_parallel is not None and scene_parallel.size > 1:
                # CameraHead mixes only the 17 prefix tokens, never dense patches.
                prefixes = gather_frames(
                    features[-1][:, :, :start], scene_parallel, dim=1
                )
                pose = self.camera_head([prefixes], patch_token_start=start)
                pose = pose[
                    :, scene_parallel.frame_slice(local_views * scene_parallel.size)
                ]
                if pose.shape[1] != local_views:
                    raise ValueError("SP camera/frame partition mismatch")
            else:
                pose = self.camera_head(features, patch_token_start=start)
            detail_recovery = getattr(self, "detail_recovery", None)
            quality_outputs = detail_recovery is not None and (
                self.training or quality_auxiliary
            )
            spatial_disabled = ablation == "no_spatial_recovery"
            # Preserve the pre-detail coarse objective when the residual becomes
            # identity. Do not remove its loss merely because the branch is off.
            ablation_options = {"identity_detail": True} if spatial_disabled else {}
            dense = self.dense_head(
                features,
                images=images,
                patch_token_start=start,
                grid_hw=grid_hw,
                depth_feature_upsampler=getattr(self, "depth_upsampler", None),
                depth_feature_refiner=(
                    None if spatial_disabled else getattr(self, "depth_skip", None)
                ),
                encoder_features=encoder_features,
                diagnostics=diagnostics,
                frames_chunk_size=1 if checkpoint_depth else 8,
                checkpoint_frames=checkpoint_depth,
                detail_recovery=None if spatial_disabled else detail_recovery,
                quality_outputs=quality_outputs,
                hr_memory=hr_memory,
                frame_memory=frame_memory,
                scene_context=scene_context,
                **ablation_options,
            )
            depth, conf = dense[:2]
        depth_key = (
            "depth"
            if getattr(self, "depth_upsampler", None) is not None
            else "depth_coarse"
        )
        result = dict(
            pose_enc=pose, confidence_coarse=conf, **{depth_key: depth[..., 0]}
        )
        if quality_outputs:
            result["quality_coarse_depth"] = dense[2][..., 0]
        if diagnostics is not None:
            result["refinement"] = diagnostics
        return result
