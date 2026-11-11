"""Feature restoration, pretrained compatibility and fully trainable DPT path."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from fvtr.io.artifacts import sha256
from fvtr.models.backend import GeometryBackend
from fvtr.models.backend import TokenAggregator
from fvtr.models.depth_upsampler import DepthFeatureUpsampler, build_depth_upsampler
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.models.stage_initialization import (
    export_stage,
    initialize_stage,
    stage_tensor_names,
)
from fvtr.models.trainability import configure_joint
from fvtr.models.vendor import apple_module
from fvtr.training.optimizer import build_optimizer
from test_joint_tuning import POLICY, joint_fixture
from vggt_omega.models.heads import CameraHead, DenseHead


CONFIG = {"type": "pixelshuffle", "scale": 4}


class DepthUpsamplerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def head_inputs(self, height=256, width=448, views=2):
        head = DenseHead(dim_in=32, features=8, out_channels=[8] * 4)
        features = [None] * 24
        for index in (4, 11, 17, 23):
            features[index] = torch.randn(
                1, views, 17 + (height // 64) * (width // 64), 32, requires_grad=True
            )
        return head, features, torch.zeros(1, views, 3, height, width)

    def test_identity_initialization_and_a_learnable_spatial_mapping(self):
        torch.manual_seed(41)
        module = DepthFeatureUpsampler(8)
        features = torch.randn(2, 8, 4, 7, requires_grad=True)
        expected = F.interpolate(features, scale_factor=4, mode="nearest")
        torch.testing.assert_close(module(features), expected, rtol=0, atol=0)
        optimizer = torch.optim.SGD(module.parameters(), lr=0.03)
        target = torch.randn_like(expected)
        initial = (module(features) - target).square().mean()
        initial.backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        for parameter in module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()
        self.assertLess((module(features) - target).square().mean(), initial)
        self.assertFalse(torch.equal(module(features), expected))

    def test_shared_seed_is_independent_of_encoder_constructor_rng(self):
        torch.manual_seed(19)
        before = torch.get_rng_state()
        first = build_depth_upsampler(CONFIG, seed=3407)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.rand(10000)
        second = build_depth_upsampler(CONFIG, seed=3407)
        for key, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
        different = build_depth_upsampler(CONFIG, seed=3408)
        self.assertFalse(torch.equal(first.refine[0].weight, different.refine[0].weight))

    def test_parameter_budget_and_closed_configuration(self):
        module = build_depth_upsampler(CONFIG)
        self.assertEqual(sum(p.numel() for p in module.parameters()), 1123584)
        for config in (
            {},
            "pixelshuffle",
            {**CONFIG, "scale": 2},
            {**CONFIG, "scale": 4.0},
            {**CONFIG, "channels": 64},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_depth_upsampler(config)
        with self.assertRaisesRegex(ValueError, "layout"):
            module(torch.zeros(1, 8, 4, 7))

    def test_actual_meta_model_matches_all_six_groups_in_every_experiment(self):
        apple = apple_module()
        with torch.device("meta"):
            model = nn.Module()
            model.encoder = nn.Module()
            model.encoder.body = apple.fastvithd()
            model.encoder.body.conv_exp = nn.Identity()
            model.encoder.body.head = nn.Identity()
            model.adapter = nn.Sequential(
                nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
            )
            model.backend = nn.Module()
            model.backend.aggregator = TokenAggregator()
            model.backend.camera_head = CameraHead(dim_in=2048)
            model.backend.dense_head = DenseHead(dim_in=2048, patch_size=16)
            model.backend.depth_upsampler = build_depth_upsampler(CONFIG)
        model.freeze_encoder = model.freeze_backend = False
        model.partial_unfreeze = None
        configure_joint(model, POLICY)
        configs = Path(__file__).resolve().parents[1] / "configs"
        for setting in ("lr2", "lr_multi", "hr1", "hr2"):
            with self.subTest(setting=setting):
                config = yaml.safe_load(
                    (configs / f"dl3dv_upsampling_v10_{setting}.yaml").read_text()
                )
                self.assertEqual(config["model"]["depth_upsampler"], CONFIG)
                optimizer, report = build_optimizer(model, config["train"])
                self.assertEqual(report["trainable_parameters"], 964859065)
                self.assertEqual(report["frozen_parameters"], 4112)
                self.assertEqual(len(optimizer.param_groups), 6)
                self.assertFalse(optimizer.state)

    def test_backend_heads_and_upsampler_keep_fp32_under_bf16_autocast(self):
        head, features, images = self.head_inputs(128, 192, 2)
        features = [
            None if value is None else value.to(torch.bfloat16) for value in features
        ]

        class Aggregator(nn.Module):
            def forward(self, *args):
                return features, 17

        class Camera(nn.Module):
            def forward(self, *args, **kwargs):
                return torch.zeros(1, 2, 9)

        backend = GeometryBackend.__new__(GeometryBackend)
        nn.Module.__init__(backend)
        backend.aggregator = Aggregator()
        backend.camera_head = Camera()
        backend.dense_head = head
        backend.depth_upsampler = DepthFeatureUpsampler(8)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = backend(torch.zeros(1, 2, 6, 1024), (2, 3), images)
        self.assertEqual(output["depth"].dtype, torch.float32)
        self.assertEqual(output["confidence_coarse"].dtype, torch.float32)
        self.assertEqual(output["depth"].shape, (1, 2, 128, 192))
        self.assertTrue(
            all(
                parameter.dtype == torch.float32
                for parameter in backend.depth_upsampler.parameters()
            )
        )

    def test_lr_hr_single_pair_and_sixteen_frames_share_decoder_and_exact_output(self):
        module = DepthFeatureUpsampler(8)
        for height, width, views in (
            (256, 448, 2),
            (256, 448, 16),
            (448, 768, 1),
            (448, 768, 2),
            (512, 896, 2),
        ):
            with self.subTest(resolution=(height, width), views=views), torch.no_grad():
                head, features, images = self.head_inputs(height, width, views)
                depth, confidence = head(
                    features,
                    images,
                    17,
                    grid_hw=(height // 64, width // 64),
                    depth_feature_upsampler=module,
                )
                self.assertEqual(depth.shape, (1, views, height, width, 1))
                self.assertEqual(confidence.shape, (1, views, height // 4, width // 4))
                self.assertTrue(torch.isfinite(depth).all())
                self.assertTrue((depth > 0).all())

    def test_legacy_forward_weights_and_confidence_are_unchanged(self):
        head, features, images = self.head_inputs(256, 448, 3)
        before = copy.deepcopy(head.state_dict())
        legacy = head(features, images, 17, grid_hw=(4, 7))
        explicit = head(
            features, images, 17, grid_hw=(4, 7), depth_feature_upsampler=None
        )
        learned = head(
            features,
            images,
            17,
            grid_hw=(4, 7),
            depth_feature_upsampler=DepthFeatureUpsampler(8),
        )
        for a, b in zip(legacy, explicit):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(legacy[1], learned[1], rtol=0, atol=0)
        self.assertEqual(set(before), set(head.state_dict()))
        for name, value in head.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_chunked_outputs_and_gradients_match_unchunked(self):
        head, features, images = self.head_inputs(128, 192, 3)
        module = DepthFeatureUpsampler(8)
        args = dict(grid_hw=(2, 3), depth_feature_upsampler=module)
        full = head(features, images, 17, frames_chunk_size=None, **args)
        chunked = head(features, images, 17, frames_chunk_size=1, **args)
        for a, b in zip(full, chunked):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        parameters = list(head.parameters()) + list(module.parameters())
        gradients = []
        for depth in (full[0], chunked[0]):
            gradients.append(
                torch.autograd.grad(depth.mean(), parameters, allow_unused=True)
            )
        for a, b in zip(*gradients):
            if a is None:
                self.assertIsNone(b)
            else:
                torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6)

    def test_all_depth_head_parameters_receive_gradients_confidence_frozen(self):
        model, _ = joint_fixture()
        head, features, images = self.head_inputs(128, 192, 2)
        model.backend.dense_head = head
        model.backend.depth_upsampler = DepthFeatureUpsampler(8)
        configure_joint(model, POLICY)
        depth, _ = head(
            features,
            images,
            17,
            grid_hw=(2, 3),
            depth_feature_upsampler=model.backend.depth_upsampler,
        )
        depth.log().square().mean().backward()
        for name, parameter in head.named_parameters():
            if name.startswith("proj_conf."):
                self.assertFalse(parameter.requires_grad)
                self.assertIsNone(parameter.grad)
            else:
                self.assertTrue(parameter.requires_grad)
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        for parameter in model.backend.depth_upsampler.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        for index in (4, 11, 17, 23):
            self.assertGreater(features[index].grad.abs().sum(), 0)

    def test_pretrained_strict_load_happens_before_new_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "base.pt"
            template = nn.Module()
            template.aggregator = nn.Linear(2, 2)
            template.camera_head = nn.Linear(2, 2)
            template.dense_head = nn.Linear(2, 2)
            torch.save(template.state_dict(), checkpoint)
            with (
                patch(
                    "fvtr.models.backend.TokenAggregator",
                    side_effect=lambda *args: nn.Linear(2, 2),
                ),
                patch(
                    "fvtr.models.backend.CameraHead",
                    side_effect=lambda **kwargs: nn.Linear(2, 2),
                ),
                patch(
                    "fvtr.models.backend.DenseHead",
                    side_effect=lambda **kwargs: nn.Linear(2, 2),
                ),
            ):
                default = GeometryBackend(checkpoint)
                learned = GeometryBackend(checkpoint, depth_upsampler=CONFIG)
                self.assertEqual(set(default.state_dict()), set(template.state_dict()))
                for name, tensor in template.state_dict().items():
                    torch.testing.assert_close(
                        learned.state_dict()[name], tensor, rtol=0, atol=0
                    )
                broken = dict(template.state_dict())
                broken.pop("dense_head.weight")
                torch.save(broken, checkpoint)
                with self.assertRaisesRegex(RuntimeError, "Missing key"):
                    GeometryBackend(checkpoint, depth_upsampler=CONFIG)

    def test_v8_stage_initialization_preserves_new_decoder_and_every_old_adapted_tensor(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, source_config = joint_fixture()
            source = copy.deepcopy(model)
            names = stage_tensor_names(source.state_dict(), source_config)
            for name, tensor in source.state_dict().items():
                if name in names:
                    tensor.add_(0.125)
            model.backend.depth_upsampler = DepthFeatureUpsampler(8)
            initial = copy.deepcopy(model.state_dict())
            identity = root / "base.bin"
            identity.write_bytes(b"test pinned base")
            hashes = {f"{key}_sha256": sha256(identity) for key in ("encoder", "omega")}
            contract = dict(
                model=source_config,
                train=dict(sample_offset=120000, scenes_per_rank=1),
                world_size=24,
                **hashes,
            )
            state = dict(
                model=source.state_dict(),
                step=5750,
                consumed_microbatches=5750,
                contract=contract,
                contract_sha256="test",
            )
            export_stage(
                state, dict(step=5750, contract_sha256="test"), "v8", root / "export"
            )
            initialize_stage(
                model, root / "export/stage.json", {"depth_upsampler": CONFIG}, hashes
            )
            for name, tensor in model.state_dict().items():
                expected = source.state_dict()[name] if name in names else initial[name]
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0)

    def test_hybrid_preserves_full_resolution_prediction_without_depth_interpolation(
        self,
    ):
        model = FastViTHDOmega.__new__(FastViTHDOmega)
        nn.Module.__init__(model)
        model.depth_upsampler_config = CONFIG

        class Encoder(nn.Module):
            def forward(self, images):
                return dict(tokens=torch.zeros(1, 2, 28, 4), grid_hw=(4, 7))

        class Backend(nn.Module):
            def __init__(self):
                super().__init__()
                self.predicted = torch.rand(1, 2, 256, 448)

            def forward(self, *args, scene_parallel=None):
                assert scene_parallel is None
                return dict(
                    depth=self.predicted,
                    confidence_coarse=torch.ones(1, 2, 64, 112),
                    pose_enc=torch.ones(1, 2, 9),
                )

        model.encoder, model.adapter, model.backend = (
            Encoder(),
            nn.Identity(),
            Backend(),
        )
        with patch("fvtr.models.hybrid.encoding_to_camera", return_value=(None, None)):
            prediction = model(torch.zeros(1, 2, 3, 256, 448))
            self.assertIs(prediction["depth"], model.backend.predicted)
            self.assertEqual(prediction["confidence"].shape, (1, 2, 256, 448))
            model.backend.predicted = torch.zeros(1, 2, 64, 112)
            with self.assertRaisesRegex(ValueError, "exact input resolution"):
                model(torch.zeros(1, 2, 3, 256, 448))


if __name__ == "__main__":
    unittest.main()
