"""Trainable native/pool-only Omega controls sharing the hybrid's geometry backend."""

from pathlib import Path

import torch.nn.functional as F
from torch import nn

from .backend import GeometryBackend
from .encoders.dino import OmegaDinoEncoder
from .trainability import configure_joint, joint_train_mode

from vggt_omega.utils.pose_enc import encoding_to_camera  # isort: skip


class OmegaTokenControl(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("scene_parallel_size", 1) != 1 or config.get(
            "high_res_memory", False
        ):
            raise ValueError("Token controls require SP=1 and no high-res memory")
        if config.get("partial_unfreeze") is not None:
            raise ValueError(
                "Token controls support joint or explicit encoder/backend freezing"
            )
        checkpoint = config["omega_checkpoint"]
        encoder_checkpoint = config.get("encoder_checkpoint", checkpoint)
        if Path(encoder_checkpoint).resolve() != Path(checkpoint).resolve():
            raise ValueError(
                "DINO controls require the same encoder and Omega checkpoint"
            )
        use_checkpoint = config.get("activation_checkpointing", True)
        self.depth_upsampler_config = config.get("depth_upsampler")
        options = {}
        if self.depth_upsampler_config is not None:
            if config.get("pool_factor", 1) != 4 or config.get("freeze_backend", False):
                raise ValueError(
                    "Learned DINO restoration requires pool_factor=4 and a trainable depth head"
                )
            options["depth_upsampler"] = self.depth_upsampler_config
        if "depth_upsampler_seed" in config:
            if self.depth_upsampler_config is None:
                raise ValueError("depth_upsampler_seed requires learned restoration")
            options["depth_upsampler_seed"] = config["depth_upsampler_seed"]
        self.encoder = OmegaDinoEncoder(
            encoder_checkpoint, config.get("pool_factor", 1), use_checkpoint
        )
        self.backend = GeometryBackend(checkpoint, use_checkpoint, **options)
        self.freeze_encoder = config.get("freeze_encoder", False)
        self.freeze_backend = config.get("freeze_backend", False)
        self.encoder.requires_grad_(not self.freeze_encoder)
        self.backend.requires_grad_(not self.freeze_backend)
        self.backend.dense_head.proj_conf.requires_grad_(False)
        self.partial_unfreeze = None
        self.joint_finetune = config.get("joint_finetune")
        if self.joint_finetune is not None:
            configure_joint(self, self.joint_finetune)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        if self.freeze_backend:
            self.backend.eval()
        if self.joint_finetune is not None:
            joint_train_mode(self, self.joint_finetune)
        return self

    def forward(self, images):
        encoded = self.encoder(images)
        tokens = encoded["tokens"]
        output = self.backend(tokens, encoded["grid_hw"], images)
        b, v, _, h, w = images.shape
        if self.depth_upsampler_config is not None and output["depth"].shape != (
            b,
            v,
            h,
            w,
        ):
            raise ValueError(
                "Learned DINO depth decoder must produce the exact input resolution"
            )
        for source, target in (
            ("depth_coarse", "depth"),
            ("confidence_coarse", "confidence"),
        ):
            if target == "depth" and self.depth_upsampler_config is not None:
                continue
            value = output[source]
            # Native factor=1 retains the exact official output without resampling.
            if value.shape[-2:] != (h, w):
                value = F.interpolate(
                    value.reshape(b * v, 1, *value.shape[-2:]),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(b, v, h, w)
            output[target] = value
        output["extrinsics"], output["intrinsics"] = encoding_to_camera(
            output["pose_enc"], (h, w)
        )
        output["grid_hw"] = encoded["grid_hw"]
        output["patch_tokens_per_view"] = tokens.shape[2]
        output["native_encoder_patch_tokens_per_view"] = encoded[
            "native_patch_tokens_per_view"
        ]
        return output
