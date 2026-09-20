"""Low-resolution/SP=1 baseline. High-resolution memory is a later experiment."""

import torch
from torch import nn
import torch.nn.functional as F

from .encoders.fastvithd import FastViTHDEncoder
from .backend import GeometryBackend
from .trainability import configure_partial, partial_train_mode
from . import vendor  # noqa: F401 - registers pinned Omega import path
from vggt_omega.utils.pose_enc import encoding_to_camera


class FastViTHDOmega(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.get("scene_parallel_size", 1) != 1 or config.get(
            "high_res_memory", False
        ):
            raise ValueError("The first baseline supports SP=1 and no high-res memory")
        self.encoder = FastViTHDEncoder(config["encoder_checkpoint"])
        self.adapter = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
        )
        self.backend = GeometryBackend(
            config["omega_checkpoint"], config.get("activation_checkpointing", True)
        )
        self.freeze_encoder = config.get("freeze_encoder", True)
        self.freeze_backend = config.get("freeze_backend", True)
        self.encoder.requires_grad_(not self.freeze_encoder)
        self.backend.requires_grad_(not self.freeze_backend)
        # The pilot loss does not calibrate confidence; avoid unused DDP parameters.
        self.backend.dense_head.proj_conf.requires_grad_(False)
        self.partial_unfreeze = config.get("partial_unfreeze")
        if self.partial_unfreeze is not None:
            configure_partial(self, self.partial_unfreeze)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        if self.freeze_backend:
            self.backend.eval()
        if self.partial_unfreeze is not None:
            partial_train_mode(self, self.partial_unfreeze, mode)
        return self

    def forward(self, images):
        encoded = self.encoder(images)
        tokens = self.adapter(encoded["tokens"])
        output = self.backend(tokens, encoded["grid_hw"], images)
        b, v, _, h, w = images.shape
        for source, target in [
            ("depth_coarse", "depth"),
            ("confidence_coarse", "confidence"),
        ]:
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
        from fvtr.geometry import unproject, invert_se3, matrix_to_quaternion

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
