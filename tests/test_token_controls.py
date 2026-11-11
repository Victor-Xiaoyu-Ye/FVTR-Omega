"""Native parity, regular-grid compression and trainability of the DINO controls."""

import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from fvtr.models import build_model, vendor  # noqa: F401
from fvtr.models.backend import GeometryBackend, TokenAggregator
from fvtr.models.encoders.dino import OmegaDinoEncoder
from fvtr.models.omega_reference import OmegaReference
from fvtr.models.omega_token_control import OmegaTokenControl

from vggt_omega.models.aggregator import Aggregator  # isort: skip
from vggt_omega.models.heads import CameraHead, DenseHead  # isort: skip
from vggt_omega.models.layers.vision_transformer import DinoVisionTransformer  # isort: skip


def small_dino(*args):
    # Actual upstream operations at the required 1024 channels, with fewer blocks.
    model = DinoVisionTransformer(
        patch_size=16,
        embed_dim=1024,
        depth=1,
        num_heads=16,
        n_storage_tokens=4,
        norm_layer="layernormbf16",
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
    )
    model.init_weights()
    return model


class SmallCamera(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = CameraHead(dim_in=64)

    def forward(self, features, patch_token_start):
        return self.head(
            [None if x is None else x[..., :64] for x in features], patch_token_start
        )


class NativeAggregatorView(nn.Module):
    def __init__(self, aggregator):
        super().__init__()
        self.aggregator = aggregator

    def forward(self, images):
        return Aggregator.forward(self.aggregator, images)


def small_backend(*args, **kwargs):
    backend = GeometryBackend.__new__(GeometryBackend)
    nn.Module.__init__(backend)
    backend.aggregator = Aggregator(
        depth=2,
        cached_layer_indices=(0, 1),
        register_attention_block_indices=[1],
        patch_embed=nn.Identity(),
    )
    backend.aggregator.forward = types.MethodType(
        TokenAggregator.forward, backend.aggregator
    )
    backend.camera_head = SmallCamera()
    backend.dense_head = DenseHead(
        dim_in=2048,
        features=8,
        out_channels=[8, 8, 8, 8],
        intermediate_layer_idx=[0, 1, 0, 1],
    )
    if kwargs.get("depth_upsampler") is not None:
        from fvtr.models.depth_upsampler import DepthFeatureUpsampler
        backend.depth_upsampler = DepthFeatureUpsampler(channels=8)
    return backend


class TokenControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.old_threads))
        cls.temporary = tempfile.TemporaryDirectory()
        cls.checkpoint = Path(cls.temporary.name) / "omega.pt"
        torch.manual_seed(21)
        cls.encoder_template = small_dino()
        torch.save(
            {
                "aggregator.patch_embed." + k: v
                for k, v in cls.encoder_template.state_dict().items()
            },
            cls.checkpoint,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()
        torch.set_num_threads(cls.old_threads)

    def encoder(self, factor=1):
        with patch("fvtr.models.encoders.dino._build_patch_embed", small_dino):
            return OmegaDinoEncoder(self.checkpoint, factor, False)

    def model(self, factor=1, **policy):
        config = dict(
            name="omega_token_control",
            encoder_checkpoint=str(self.checkpoint),
            omega_checkpoint=str(self.checkpoint),
            pool_factor=factor,
            activation_checkpointing=False,
            **policy,
        )
        with (
            patch("fvtr.models.encoders.dino._build_patch_embed", small_dino),
            patch("fvtr.models.omega_token_control.GeometryBackend", small_backend),
        ):
            return build_model(config)

    def test_native_output_matches_official_reference_path(self):
        model = self.model().eval()
        model.backend.aggregator.patch_embed = model.encoder.body
        reference = OmegaReference.__new__(OmegaReference)
        nn.Module.__init__(reference)
        reference.aggregator = NativeAggregatorView(model.backend.aggregator)
        reference.camera_head = model.backend.camera_head
        reference.dense_head = model.backend.dense_head
        reference.eval()
        images = torch.rand(1, 2, 3, 64, 128)
        with torch.no_grad():
            actual, expected = model(images), reference(images)
        for key in ("depth", "confidence", "pose_enc", "extrinsics", "intrinsics"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        self.assertEqual(actual["grid_hw"], (4, 8))
        self.assertEqual(actual["patch_tokens_per_view"], 32)

    def test_pooling_preserves_regular_order_and_gradients(self):
        images = torch.rand(1, 2, 3, 64, 128)
        native = self.encoder().eval()(images)["tokens"]
        for factor in (2, 4):
            model = self.encoder(factor).eval()
            output = model(images)
            expected = F.avg_pool2d(
                native.reshape(2, 4, 8, 1024).permute(0, 3, 1, 2), factor
            )
            expected = expected.flatten(2).transpose(1, 2).reshape(1, 2, -1, 1024)
            torch.testing.assert_close(output["tokens"], expected, rtol=0, atol=0)
            self.assertEqual(output["grid_hw"], (4 // factor, 8 // factor))
            self.assertEqual(output["native_patch_tokens_per_view"], 32)
            output["tokens"].square().mean().backward()
            self.assertGreater(model.body.patch_embed.proj.weight.grad.abs().sum(), 0)

    def test_joint_geometry_gradients_and_frozen_confidence(self):
        model = self.model(4, joint_finetune={"encoder_norm": "frozen_stats"})
        result = model(torch.rand(1, 2, 3, 64, 128))
        self.assertEqual(result["depth"].shape, (1, 2, 64, 128))
        self.assertEqual(result["depth_coarse"].shape, (1, 2, 16, 32))
        self.assertEqual(result["patch_tokens_per_view"], 2)
        self.assertEqual(result["native_encoder_patch_tokens_per_view"], 32)
        (result["depth"].mean() + result["pose_enc"].square().mean()).backward()
        for name, parameter in model.named_parameters():
            if name.startswith("backend.dense_head.proj_conf."):
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(
            model.encoder.body.patch_embed.proj.weight.grad.abs().sum(), 0
        )

    def test_encoder_frozen_mode_does_not_freeze_backend(self):
        model = self.model(freeze_encoder=True)
        for mode in (False, True):
            model.train(mode)
            self.assertFalse(model.encoder.training)
            self.assertEqual(model.backend.training, mode)
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(model.backend.dense_head.proj.weight.requires_grad)

    def test_learned_pooled_restoration_uses_features_and_backpropagates(self):
        model = self.model(4, joint_finetune={"encoder_norm": "frozen_stats"},
                           depth_upsampler={"type": "pixelshuffle", "scale": 4},
                           depth_upsampler_seed=3407)
        result = model(torch.rand(1, 2, 3, 64, 128))
        self.assertEqual(result["depth"].shape, (1, 2, 64, 128))
        self.assertNotIn("depth_coarse", result)
        result["depth"].square().mean().backward()
        self.assertGreater(model.backend.depth_upsampler.subpixels.weight.grad.abs().sum(), 0)
        self.assertGreater(model.encoder.body.patch_embed.proj.weight.grad.abs().sum(), 0)
        self.assertFalse(any(p.requires_grad for p in model.backend.dense_head.proj_conf.parameters()))

    def test_reject_recovery_on_native_grid_or_frozen_backend(self):
        for factor, freeze in ((1, False), (4, True)):
            with self.assertRaisesRegex(ValueError, "pool_factor=4"):
                self.model(factor, freeze_backend=freeze,
                           depth_upsampler={"type": "pixelshuffle", "scale": 4})

    def test_reject_bad_configuration_shape_and_missing_checkpoint_weights(self):
        for factor in (0, 3, True, 1.0):
            with self.assertRaisesRegex(ValueError, "pool_factor"):
                OmegaDinoEncoder(self.checkpoint, factor)
        model = self.encoder(4)
        with self.assertRaisesRegex(ValueError, "divisible by 64"):
            model(torch.rand(1, 2, 3, 64, 96))
        with self.assertRaisesRegex(ValueError, "same encoder"):
            OmegaTokenControl(
                {"omega_checkpoint": "a.pt", "encoder_checkpoint": "b.pt"}
            )
        with self.assertRaisesRegex(ValueError, "joint or explicit"):
            OmegaTokenControl({"partial_unfreeze": {}})
        bad = Path(self.temporary.name) / "bad.pt"
        torch.save({}, bad)
        with (
            patch("fvtr.models.encoders.dino._build_patch_embed", small_dino),
            self.assertRaisesRegex(RuntimeError, "Missing key"),
        ):
            OmegaDinoEncoder(bad)


if __name__ == "__main__":
    unittest.main()
