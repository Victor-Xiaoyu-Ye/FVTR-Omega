"""FastViTHD + unchanged Omega attention, with optional dense-frame SP."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from . import vendor  # noqa: F401 - registers pinned Omega import path
from .backend import GeometryBackend
from .encoders.fastvithd import FastViTHDEncoder
from .module_ablation import apply_module_ablation, validate_policy
from .trainability import (
    configure_joint,
    configure_partial,
    joint_train_mode,
    partial_train_mode,
)
from vggt_omega.utils.pose_enc import encoding_to_camera  # isort: skip


class FastViTHDOmega(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.module_ablation = config.get("module_ablation")
        validate_policy(self.module_ablation)
        if self.module_ablation is not None and not config.get("joint_finetune"):
            raise ValueError("Module ablation requires explicit joint tuning")
        self.scene_parallel_size = config.get("scene_parallel_size", 1)
        if type(self.scene_parallel_size) is not int or self.scene_parallel_size not in (1, 2, 4, 8):
            raise ValueError("scene_parallel_size must be 1, 2, 4 or 8")
        self.scene_parallel = None
        self._scene_parallel_disabled = False
        memory = config.get("high_res_memory")
        scene_tokens = config.get("scene_tokens")
        if bool(memory) != bool(scene_tokens):
            raise ValueError("High-Res Memory and independent Scene Tokens must be enabled together")
        if memory and not config.get("joint_finetune"):
            raise ValueError("High-Res Memory requires joint tuning")
        self.encoder = FastViTHDEncoder(config["encoder_checkpoint"])
        self.encoder.return_s1 = "detail_recovery" in config
        self.adapter = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
        )
        self.depth_upsampler_config = config.get("depth_upsampler")
        if self.depth_upsampler_config is not None and (
            config.get("freeze_backend", True)
            or config.get("partial_unfreeze") is not None
        ):
            raise ValueError(
                "Learned upsampling requires the full depth head to be trainable"
            )
        backend_options = (
            {"depth_upsampler": self.depth_upsampler_config}
            if self.depth_upsampler_config is not None
            else {}
        )
        if "depth_upsampler_seed" in config:
            if self.depth_upsampler_config is None:
                raise ValueError("depth_upsampler_seed requires learned restoration")
            backend_options["depth_upsampler_seed"] = config["depth_upsampler_seed"]
        if "depth_skip" in config:
            if not self.depth_upsampler_config or not config.get("joint_finetune"):
                raise ValueError(
                    "Depth skip requires learned upsampling and joint tuning"
                )
            backend_options["depth_skip"] = config["depth_skip"]
        if "detail_recovery" in config:
            if (
                not self.depth_upsampler_config
                or not config.get("joint_finetune")
                or not config.get("depth_skip")
            ):
                raise ValueError(
                    "Detail recovery requires joint tuning, upsampler and retained skip"
                )
            backend_options["detail_recovery"] = config["detail_recovery"]
        if memory:
            backend_options.update(high_res_memory=memory, scene_tokens=scene_tokens)
        self.backend = GeometryBackend(
            config["omega_checkpoint"],
            config.get("activation_checkpointing", True),
            **backend_options,
        )
        self.freeze_encoder = config.get("freeze_encoder", True)
        self.freeze_backend = config.get("freeze_backend", True)
        self.encoder.requires_grad_(not self.freeze_encoder)
        self.backend.requires_grad_(not self.freeze_backend)
        # The pilot loss does not calibrate confidence; avoid unused DDP parameters.
        self.backend.dense_head.proj_conf.requires_grad_(False)
        self.partial_unfreeze = config.get("partial_unfreeze")
        self.joint_finetune = config.get("joint_finetune")
        if self.partial_unfreeze is not None and self.joint_finetune is not None:
            raise ValueError("Partial and joint tuning policies are mutually exclusive")
        if self.partial_unfreeze is not None:
            configure_partial(self, self.partial_unfreeze)
        if self.joint_finetune is not None:
            configure_joint(self, self.joint_finetune)
        apply_module_ablation(self)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        if self.freeze_backend:
            self.backend.eval()
        if self.partial_unfreeze is not None:
            partial_train_mode(self, self.partial_unfreeze, mode)
        if self.joint_finetune is not None:
            joint_train_mode(self, self.joint_finetune)
        if getattr(self, "quality_warmup", False):
            self.encoder.eval()
            self.adapter.eval()
            self.backend.aggregator.eval()
            self.backend.camera_head.eval()
        return self

    def set_scene_parallel(self, context):
        if context.size != self.scene_parallel_size:
            raise ValueError("SP context differs from the model's fixed training topology")
        if context.size > 1:
            # Query owners must implement the same deterministic unsharded model.
            # Do not silently alter dropout to make the equivalence gate pass.
            for name, module in self.named_modules():
                if isinstance(module, nn.modules.dropout._DropoutNd) and module.p:
                    raise ValueError(f"SP requires deterministic modules; active dropout: {name}")
                for attr in ("drop_prob", "sample_drop_ratio", "attn_drop", "dropout"):
                    value = getattr(module, attr, 0)
                    if isinstance(value, (int, float)) and value != 0:
                        raise ValueError(f"SP requires zero stochastic rate: {name}.{attr}")
        self.scene_parallel = context
        return self

    @contextmanager
    def scene_parallel_disabled(self):
        """Explicit replicated-SP1 evaluation; never a training failure fallback."""
        previous = self.scene_parallel, self._scene_parallel_disabled
        self.scene_parallel, self._scene_parallel_disabled = None, True
        try:
            yield self
        finally:
            self.scene_parallel, self._scene_parallel_disabled = previous

    def forward(self, images, *, refinement_diagnostics=False, quality_auxiliary=False):
        if (getattr(self, "scene_parallel_size", 1) > 1
                and self.scene_parallel is None and not self._scene_parallel_disabled):
            raise RuntimeError("Fixed SP model requires an initialized scene-parallel context")
        if refinement_diagnostics and (self.training or torch.is_grad_enabled()):
            raise ValueError("Refinement diagnostics are evaluation-only")
        encoded = self.encoder(images)
        tokens = self.adapter(encoded["tokens"])
        if (getattr(self.backend, "depth_skip", None) is not None
                or getattr(self.backend, "hr_memory", None) is not None):
            b, v = images.shape[:2]
            features = {
                name: value.reshape(b, v, *value.shape[1:])
                for name, value in encoded["features"].items()
                if name
                in (
                    ("s1", "s2", "s3")
                    if getattr(self.encoder, "return_s1", False)
                    else ("s2", "s3")
                )
            }
            output = self.backend(
                tokens,
                encoded["grid_hw"],
                images,
                encoder_features=features,
                refinement_diagnostics=refinement_diagnostics,
                quality_auxiliary=quality_auxiliary,
                scene_parallel=getattr(self, "scene_parallel", None),
            )
        else:
            if refinement_diagnostics:
                raise ValueError("Refinement diagnostics require depth_skip")
            output = self.backend(
                tokens, encoded["grid_hw"], images,
                scene_parallel=getattr(self, "scene_parallel", None),
            )
        b, v, _, h, w = images.shape
        if self.depth_upsampler_config is not None and output["depth"].shape != (
            b,
            v,
            h,
            w,
        ):
            raise ValueError(
                "Learned depth decoder must produce the exact input resolution"
            )
        for source, target in [
            ("depth_coarse", "depth"),
            ("confidence_coarse", "confidence"),
        ]:
            if target == "depth" and self.depth_upsampler_config is not None:
                continue
            x = output[source]
            output[target] = F.interpolate(
                x.reshape(b * v, 1, *x.shape[-2:]),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, v, h, w)
        output["extrinsics"], output["intrinsics"] = encoding_to_camera(
            output["pose_enc"], (h, w)
        )
        output["grid_hw"] = encoded["grid_hw"]
        output["patch_tokens_per_view"] = tokens.shape[2]
        return output

    @staticmethod
    def as_views(prediction):
        """List[dict] adapter compatible with the source repository's geometry I/O."""
        from fvtr.geometry import invert_se3, matrix_to_quaternion, unproject

        depth = prediction["depth"]
        k = prediction["intrinsics"]
        w2c = prediction["extrinsics"]
        c2w = invert_se3(w2c)
        camera_points = unproject(depth, k)
        world = (
            torch.einsum("bvij,bvhwj->bvhwi", c2w[..., :3, :3], camera_points)
            + c2w[..., :3, 3][:, :, None, None, :]
        )
        ray = F.normalize(camera_points, dim=-1)
        distance = camera_points.norm(dim=-1)
        return [
            dict(
                pts3d=world[:, i],
                pts3d_cam=camera_points[:, i],
                ray_directions=ray[:, i],
                depth_along_ray=distance[:, i],
                depth_z=depth[:, i],
                cam_trans=c2w[:, i, :3, 3],
                cam_quats=matrix_to_quaternion(c2w[:, i, :3, :3]),
                conf=prediction["confidence"][:, i],
            )
            for i in range(depth.shape[1])
        ]
