"""Small inputs through the real geometry, query, scene and restoration paths."""

import torch
from torch import nn
from torch.nn import functional as F

from fvtr.models.backend import GeometryBackend, TokenAggregator
from fvtr.models.depth_skip import CONFIG as SKIP
from fvtr.models.depth_skip import DepthSkip
from fvtr.models.depth_upsampler import build_depth_upsampler
from fvtr.models.detail_recovery import CONFIG as DETAIL
from fvtr.models.detail_recovery import DetailRecovery
from fvtr.models.hr_memory import CONFIG as MEMORY
from fvtr.models.hr_memory import HighResMemory
from fvtr.models.module_ablation import apply_module_ablation
from fvtr.models.scene_tokens import CONFIG as SCENE
from fvtr.models.scene_tokens import SceneTokens
from vggt_omega.models.aggregator import Aggregator  # isort: skip
from vggt_omega.models.heads import CameraHead, DenseHead  # isort: skip


class TinyGeometry(nn.Module):
    """Only encoder/token width is reduced; backend routing is production code."""

    def __init__(self, mode=None):
        super().__init__()
        self.module_ablation = None if mode is None else dict(version=1, mode=mode)
        self.encoder = nn.Conv2d(3, 3, 1)
        self.adapter = nn.Linear(3, 32)
        self.backend = GeometryBackend.__new__(GeometryBackend)
        nn.Module.__init__(self.backend)
        a = TokenAggregator.__new__(TokenAggregator)
        Aggregator.__init__(
            a,
            embed_dim=32,
            num_heads=4,
            depth=4,
            register_attention_block_indices=[1],
            cached_layer_indices=(0, 1, 2, 3),
            patch_embed=nn.Identity(),
            use_checkpoint=True,
        )
        self.backend.aggregator = a
        self.backend.camera_head = CameraHead(dim_in=64)
        self.backend.dense_head = DenseHead(
            dim_in=64,
            features=256,
            out_channels=[8] * 4,
            intermediate_layer_idx=[0, 1, 2, 3],
        )
        self.backend.dense_head.proj_conf.requires_grad_(False)
        self.backend.depth_upsampler = build_depth_upsampler(
            dict(type="pixelshuffle", scale=4)
        )
        self.backend.depth_skip = DepthSkip(SKIP)
        self.backend.detail_recovery = DetailRecovery(DETAIL)
        self.backend.hr_memory = HighResMemory(MEMORY)
        self.backend.scene_tokens = SceneTokens(SCENE)
        scene = self.backend.scene_tokens
        scene.injection_layers = (1, 2)
        scene.geometry_query = nn.Linear(32, 128)
        scene.geometry_output = nn.Linear(128, 32)
        # Exercise trained residuals, rather than comparing identical zero starts.
        for layer in (
            self.backend.hr_memory.output,
            scene.geometry_output,
            self.backend.detail_recovery.output,
            *[block[-1] for block in self.backend.depth_skip.stages.values()],
        ):
            nn.init.normal_(layer.weight, std=0.002)
            nn.init.zeros_(layer.bias)
        self.backend.depth_head_activation_checkpointing = True
        apply_module_ablation(self)

    def forward(self, images, parallel=None):
        b, v = images.shape[:2]
        shared = self.encoder(images.reshape(b * v, 3, 64, 128))
        tokens = self.adapter(
            F.adaptive_avg_pool2d(shared, (1, 2)).flatten(2).transpose(1, 2)
        )
        maps = {
            name: F.adaptive_avg_pool2d(shared, shape)
            .repeat(1, repeat, 1, 1)
            .reshape(b, v, 3 * repeat, *shape)
            for name, repeat, shape in (
                ("s1", 64, (8, 16)),
                ("s2", 128, (4, 8)),
                ("s3", 256, (2, 4)),
            )
        }
        return self.backend(
            tokens.reshape(b, v, 2, 32),
            (1, 2),
            images,
            encoder_features=maps,
            scene_parallel=parallel,
        )


def objective(result):
    return (
        result["depth"].log().square().mean()
        + result["quality_coarse_depth"].log().square().mean() * 0.2
        + result["pose_enc"].square().mean()
    )


def assert_gradients(model):
    gradients = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            assert param.grad is None, name
            continue
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        gradients[name] = param.grad
    return gradients
