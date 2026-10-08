"""Joint geometry tuning preserves BN statistics and v8 stage initialization."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_scene_training import partial_fixture
from torch import nn

from fvtr.io.artifacts import sha256
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.models.stage_initialization import (
    export_stage,
    initialize_stage,
    stage_tensor_names,
)
from fvtr.models.trainability import configure_joint, joint_train_mode

POLICY = {"encoder_norm": "frozen_stats"}


def joint_fixture():
    model, source_config = partial_fixture()
    model.encoder = nn.Sequential(nn.Linear(1, 2), nn.BatchNorm1d(2), nn.Linear(2, 1))
    model.backend.dense_head = nn.Module()
    model.backend.dense_head.proj = nn.Linear(1, 1)
    model.backend.dense_head.proj_conf = nn.Linear(1, 1)
    model.freeze_encoder = model.freeze_backend = False
    model.partial_unfreeze = None
    return model, source_config


class JointTuningTest(unittest.TestCase):
    def test_bn_statistics_stay_fixed_but_affine_and_encoder_receive_gradients(self):
        model, _ = joint_fixture()
        configure_joint(model, POLICY)
        model.train()
        joint_train_mode(model, POLICY)
        norm = model.encoder[1]
        before = {k: v.clone() for k, v in norm.named_buffers()}
        model.encoder(torch.arange(4.0).reshape(4, 1)).square().sum().backward()
        for name, value in norm.named_buffers():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        for parameter in model.encoder.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum(), 0)
        self.assertTrue(model.backend.aggregator.checkpoint_trainable_blocks_only)
        for name, parameter in model.named_parameters():
            self.assertEqual(
                parameter.requires_grad,
                not name.startswith("backend.dense_head.proj_conf."),
            )

    def test_hybrid_train_eval_roundtrip_and_old_defaults(self):
        fixture, _ = joint_fixture()
        config = dict(
            encoder_checkpoint="unused",
            omega_checkpoint="unused",
            freeze_encoder=False,
            freeze_backend=False,
            joint_finetune=POLICY,
        )
        with (
            patch(
                "fvtr.models.hybrid.FastViTHDEncoder",
                side_effect=lambda path: copy.deepcopy(fixture.encoder),
            ),
            patch(
                "fvtr.models.hybrid.GeometryBackend",
                side_effect=lambda *args: copy.deepcopy(fixture.backend),
            ),
        ):
            model = FastViTHDOmega(config)
            for mode in (False, True, True, False, True):
                model.train(mode)
                self.assertEqual(model.backend.training, mode)
                self.assertEqual(model.encoder[0].training, mode)
                self.assertFalse(model.encoder[1].training)
            default = FastViTHDOmega(
                dict(encoder_checkpoint="unused", omega_checkpoint="unused")
            )
            default.train()
            self.assertFalse(default.encoder.training)
            self.assertFalse(default.backend.training)
            self.assertTrue(all(p.requires_grad for p in default.adapter.parameters()))
            self.assertFalse(any(p.requires_grad for p in default.encoder.parameters()))
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                FastViTHDOmega(dict(config, partial_unfreeze={}))

    def test_joint_policy_rejects_ambiguous_or_incompatible_configuration(self):
        model, _ = joint_fixture()
        for policy in ({}, {"encoder_norm": "train"}, {**POLICY, "unknown": True}):
            with self.assertRaisesRegex(ValueError, "encoder_norm"):
                configure_joint(model, policy)
        for encoder, backend in ((True, False), (False, True), (True, True)):
            model.freeze_encoder, model.freeze_backend = encoder, backend
            with self.assertRaisesRegex(ValueError, "freeze_encoder"):
                configure_joint(model, POLICY)

    def test_v8_stage_restores_every_adapted_tensor_without_resetting_joint_base(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, source_config = joint_fixture()
            source = copy.deepcopy(base)
            names = set(stage_tensor_names(source.state_dict(), source_config))
            with torch.no_grad():
                for name, tensor in source.state_dict().items():
                    if name in names:
                        tensor.add_(2)
            identity = root / "base.pt"
            identity.write_bytes(b"joint test pinned base identity")
            hashes = {f"{key}_sha256": sha256(identity) for key in ("encoder", "omega")}
            contract = dict(
                model=source_config,
                train=dict(sample_offset=120000, scenes_per_rank=1),
                world_size=24,
                **hashes,
            )
            state = dict(
                model=source.state_dict(),
                step=6000,
                consumed_microbatches=6000,
                consumed_samples=264000,
                contract=contract,
                contract_sha256="contract",
            )
            export_stage(
                state,
                dict(step=6000, contract_sha256="contract"),
                "v8-test",
                root / "export",
            )
            configure_joint(base, POLICY)
            initial = {name: value.clone() for name, value in base.state_dict().items()}
            metadata = initialize_stage(
                base,
                root / "export/stage.json",
                dict(freeze_encoder=False, freeze_backend=False, joint_finetune=POLICY),
                hashes,
            )
            self.assertEqual(metadata["source_consumed_samples"], 264000)
            for name, value in base.state_dict().items():
                expected = source.state_dict()[name] if name in names else initial[name]
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
            self.assertTrue(base.encoder[0].weight.requires_grad)
            self.assertTrue(
                base.backend.aggregator.frame_blocks[0].weight.requires_grad
            )
            self.assertTrue(base.backend.dense_head.proj.weight.requires_grad)
            self.assertFalse(base.backend.dense_head.proj_conf.weight.requires_grad)


if __name__ == "__main__":
    unittest.main()
