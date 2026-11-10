"""Full-source initialization preserves every trained tensor and fresh run state."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.inference_checkpoint import prepare_inference_checkpoint
from fvtr.io.storage import Storage
from fvtr.models.full_initialization import (
    full_model_metadata,
    initialize_full_model,
    validate_full_model_source,
)
from fvtr.training.evaluation_protocol import dataset_contract
from fvtr.training.evaluation_specs import contract_evaluations, evaluation_at_steps


def full_model():
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    model.adapter = torch.nn.Linear(2, 2)
    model.backend = torch.nn.Module()
    model.backend.depth_upsampler = torch.nn.Linear(2, 2)
    model.backend.dense_head = torch.nn.Linear(2, 1)
    model.backend.camera_head = torch.nn.Linear(2, 1)
    return model


class FullInitializationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="fvtr-full-init-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = dict(
            name="test_geometry",
            joint_finetune=dict(encoder_norm="frozen_stats"),
            depth_upsampler=dict(type="pixelshuffle", scale=4),
            encoder_checkpoint="relocated_encoder",
            omega_checkpoint="relocated_omega",
        )
        self.hashes = dict(encoder_sha256="1" * 64, omega_sha256="2" * 64)
        self.source = full_model()
        with torch.no_grad():
            for i, value in enumerate(self.source.state_dict().values()):
                value.fill_(i + 5)

    def prepare(self, model=None, mutate=None):
        source = model if model is not None else self.source
        contract = dict(
            schema="fvtr-training-v8",
            model={
                k: v for k, v in self.config.items() if not k.endswith("_checkpoint")
            },
            train=dict(steps=6000, sample_offset=0),
            **self.hashes,
        )
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        state = dict(
            step=6000,
            model=copy.deepcopy(source.state_dict()),
            optimizer={"state": {"must_not_restore": 1}},
            scheduler={"last_epoch": 6000},
            rng_by_rank=[{"must_not_restore": 1}],
            contract=contract,
            contract_sha256=digest,
        )
        if mutate:
            mutate(state)
        source_path = self.root / "source/checkpoints/step_00006000_full.pt"
        source_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, source_path)
        pointer = dict(
            schema="fvtr-checkpoint-v1",
            step=6000,
            sha256=sha256(source_path),
            bytes=source_path.stat().st_size,
            path="checkpoints/step_00006000_full.pt",
            contract_sha256=digest,
        )
        atomic_json(self.root / "source/final.json", pointer)
        receipt = prepare_inference_checkpoint(
            Storage("local"),
            [str(self.root / "source")],
            "final",
            self.root / "cache",
            pointer["sha256"],
        )
        receipt_path = self.root / "receipt.json"
        atomic_json(receipt_path, receipt)
        return receipt_path, receipt

    def test_all_encoder_upsampler_and_persistent_buffers_with_fresh_optimizer_rng(
        self,
    ):
        path, receipt = self.prepare()
        target = full_model()
        optimizer = torch.optim.AdamW(target.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1)
        before_optimizer = copy.deepcopy(optimizer.state_dict())
        before_scheduler = copy.deepcopy(scheduler.state_dict())
        rng = torch.get_rng_state().clone()
        meta, _ = full_model_metadata(path)
        validate_full_model_source(
            meta, dict(expected_source_sha256=receipt["pointer"]["sha256"])
        )
        result = initialize_full_model(
            target, path, self.config, dict(self.hashes, initialization=meta)
        )
        for name, value in self.source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(optimizer.state_dict(), before_optimizer)
        self.assertEqual(scheduler.state_dict(), before_scheduler)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertEqual(result["verified_source"]["step"], 6000)

    def test_metadata_is_cache_independent_and_resume_needs_no_source_payload(self):
        path, receipt = self.prepare()
        original, _ = full_model_metadata(path)
        Path(receipt["path"]).unlink()
        receipt["path"] = str(self.root / "different_node/missing.pt")
        atomic_json(path, receipt)
        with patch(
            "fvtr.io.npu_checkpoint.load_trusted_cpu",
            side_effect=AssertionError("must not load"),
        ):
            moved, _ = full_model_metadata(path)
        self.assertEqual(original, moved)
        self.assertNotIn(receipt["path"], json.dumps(moved))

    def test_pinned_source_and_metadata_fail_before_model_load(self):
        path, receipt = self.prepare()
        meta, _ = full_model_metadata(path)
        correct = dict(expected_source_sha256=receipt["pointer"]["sha256"])
        for changes in (
            {},
            dict(expected_source_sha256="0" * 64),
            dict(correct, expected_source_step=5999),
            dict(correct, expected_source_contract_sha256="0" * 64),
            dict(correct, continue_sample_stream=True),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_full_model_source(meta, changes)
        receipt["pointer"]["contract_sha256"] = "bad"
        atomic_json(path, receipt)
        with self.assertRaisesRegex(ValueError, "contract SHA256"):
            full_model_metadata(path)

    def test_wrong_base_config_hash_shape_and_missing_buffer_fail(self):
        for kind in ("base", "config", "hash", "shape", "buffer", "step", "contract"):
            with self.subTest(kind=kind):

                def mutate(state):
                    if kind == "shape":
                        state["model"]["backend.depth_upsampler.weight"] = torch.ones(
                            3, 3
                        )
                    elif kind == "buffer":
                        del state["model"]["encoder.1.running_mean"]
                    elif kind == "step":
                        state["step"] = 5999
                    elif kind == "contract":
                        state["contract"]["model"]["depth_upsampler"]["scale"] = 2

                path, receipt = self.prepare(mutate=mutate)
                config, hashes = copy.deepcopy(self.config), dict(self.hashes)
                if kind == "base":
                    hashes["omega_sha256"] = "0" * 64
                elif kind == "config":
                    config["joint_finetune"]["encoder_norm"] = "train"
                elif kind == "hash":
                    Path(receipt["path"]).write_bytes(b"corrupted")
                with self.assertRaises((ValueError, RuntimeError)):
                    initialize_full_model(full_model(), path, config, hashes)

    def test_dtype_mismatch_in_parameter_or_buffer_fails_before_any_mutation(self):
        for name in ("backend.camera_head.weight", "encoder.1.num_batches_tracked"):
            with self.subTest(name=name):

                def mutate(state):
                    state["model"][name] = state["model"][name].double()

                path, _ = self.prepare(mutate=mutate)
                target = full_model()
                before = copy.deepcopy(target.state_dict())
                with self.assertRaisesRegex(ValueError, "shape/dtype/layout"):
                    initialize_full_model(target, path, self.config, self.hashes)
                for key, tensor in before.items():
                    torch.testing.assert_close(
                        target.state_dict()[key], tensor, rtol=0, atol=0
                    )

    def test_verified_inventory_includes_persistent_buffers(self):
        path, _ = self.prepare()
        result = initialize_full_model(full_model(), path, self.config, self.hashes)
        inventory = result["verified_source"]["tensor_validation"]
        self.assertEqual(inventory["tensors"], len(self.source.state_dict()))
        self.assertEqual(inventory["persistent_buffers"], 3)
        self.assertEqual(inventory["initialized_tensors"], [])
        self.assertEqual(len(inventory["inventory_sha256"]), 64)

    def test_changed_receipt_after_contract_creation_fails(self):
        path, receipt = self.prepare()
        meta, _ = full_model_metadata(path)
        receipt["pointer"]["step"] = 5999
        atomic_json(path, receipt)
        with self.assertRaisesRegex(ValueError, "changed after"):
            initialize_full_model(
                full_model(), path, self.config, dict(self.hashes, initialization=meta)
            )

    def test_dataset_contract_is_opt_in_and_pins_transform(self):
        ds = SimpleNamespace(
            data_transform={
                "content_resolution": [1080, 1920],
                "padding_tblr": [4, 4, 0, 0],
            },
            data_transform_fingerprint="d" * 64,
        )
        self.assertEqual(dataset_contract(ds, {}), {})
        self.assertEqual(dataset_contract(ds, dict(data={})), {})
        for name in ("mvs_synth", "scannetpp"):
            with self.subTest(dataset=name):
                actual = dataset_contract(ds, dict(data=dict(dataset=name)))
                self.assertEqual(actual["dataset"], name)
                self.assertEqual(actual["data_transform"], ds.data_transform)
                self.assertEqual(actual["data_transform_sha256"], "d" * 64)
                with self.assertRaises(ValueError):
                    dataset_contract(SimpleNamespace(), dict(data=dict(dataset=name)))
        cfg = dict(
            schema="fvtr-training-v9",
            views=2,
            train=dict(pose_metrics=True),
            evaluation=dict(protocol_version=2),
        )
        self.assertEqual(
            contract_evaluations(cfg),
            [("val", ("depth_absrel", "camera_relative_rotation_deg"))],
        )

    def test_trainer_full_source_resume_ignores_deleted_initial_payload(self):
        from fvtr.training.trainer import train
        from test_scene_training import SceneData
        from test_training_resume import TinyModel

        base = self.root / "base.pt"
        base.write_bytes(b"base identity")
        self.config = dict(
            name="test_geometry",
            encoder_checkpoint=str(base),
            omega_checkpoint=str(base),
        )
        self.hashes = dict(encoder_sha256=sha256(base), omega_sha256=sha256(base))
        source = TinyModel()
        source.value.data.fill_(0.6)
        path, receipt = self.prepare(model=source)
        config = dict(
            model=self.config,
            initialization=dict(
                full_model_receipt=str(path),
                expected_source_sha256=receipt["pointer"]["sha256"],
            ),
            data=dict(
                manifest="unused",
                dataset="dl3dv",
                resolution=[16, 16],
                views=2,
                seed=42,
                max_stride=1,
                backend="local",
            ),
            evaluation=dict(
                protocol_version=2,
                at_start=True,
                at_steps=[1, 2],
                additional=[dict(name="1v", views=1, windows="unused", every=2)],
            ),
            train=dict(
                seed=42,
                steps=2,
                warmup_steps=1,
                learning_rate=0.01,
                weight_decay=0,
                accumulation_steps=1,
                scenes_per_rank=1,
                workers=0,
                bf16=False,
                gradient_clip=1,
                save_every=1,
                eval_every=2,
                loss_weights=dict(depth=1, camera=1, gradient=0.1, point=0.5),
                sample_offset=0,
            ),
            longrun=dict(
                version=1,
                local_keep_last=2,
                minimum_free_gib=0,
                publication_timeout_seconds=60,
                max_device_memory_fraction=0.85,
            ),
            runtime=dict(
                device="cpu",
                output_dir=str(self.root / "run"),
                destinations=[str(self.root / "a"), str(self.root / "b")],
                sync_seconds=60,
                resume=False,
            ),
        )
        with (
            patch("fvtr.training.trainer.create_dataset", SceneData),
            patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train(config, stop_after=1)
            Path(receipt["path"]).unlink()
            config["runtime"]["resume"] = True
            with patch(
                "fvtr.training.trainer.initialize_full_model",
                side_effect=AssertionError("resume must not initialize"),
            ):
                train(config)
        pointer = json.loads((self.root / "run/final.json").read_text())
        state = torch.load(self.root / "run" / pointer["path"], weights_only=False)
        self.assertEqual(state["step"], 2)
        self.assertEqual(state["consumed_samples"], 2)
        self.assertEqual(state["contract"]["schema"], "fvtr-training-v9")
        self.assertEqual(
            state["contract"]["initialization"]["source_pointer"], receipt["pointer"]
        )
        self.assertEqual(state["contract"]["dataset"], "dl3dv")
        self.assertEqual(state["scheduler"]["last_epoch"], 2)
        self.assertEqual(len(state["optimizer"]["state"]), 1)
        self.assertEqual(state["contract"]["evaluation"]["at_steps"], [1, 2])
        history = [json.loads(line) for line in state["metrics_history"].splitlines()]
        for phase in ("val", "val_1v"):
            self.assertEqual(
                [row["step"] for row in history if row["phase"] == phase],
                [0, 1, 2],
            )

    def test_optional_evaluation_steps_validate_before_training(self):
        self.assertEqual(evaluation_at_steps(dict(train=dict(steps=2))), ())
        self.assertEqual(
            evaluation_at_steps(
                dict(train=dict(steps=2), evaluation=dict(at_steps=[1, 2]))
            ),
            (1, 2),
        )
        for values in ([0], [-1], [3], [True], [1, 1], [1.0], "1", None):
            with self.subTest(values=values), self.assertRaises(ValueError):
                evaluation_at_steps(
                    dict(train=dict(steps=2), evaluation=dict(at_steps=values))
                )


if __name__ == "__main__":
    unittest.main()
