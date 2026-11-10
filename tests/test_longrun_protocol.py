"""Pinned v9 model/data protocol, portable source identity and resource gates."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from test_joint_tuning import joint_fixture
from torch import nn
from vggt_omega.models.heads import CameraHead, DenseHead

from fvtr.models.backend import TokenAggregator
from fvtr.models.stage_initialization import export_stage, initialize_stage
from fvtr.models.trainability import configure_joint
from fvtr.models.vendor import apple_module
from fvtr.training.longrun import loader_options, resource_report, source_fingerprint
from fvtr.training.optimizer import build_optimizer

ROOT = Path(__file__).resolve().parents[1]


def configurations():
    config = yaml.safe_load((ROOT / "configs/dl3dv_joint_v9.yaml").read_text())
    recipe = json.loads((ROOT / "configs/dl3dv_joint_v9_inputs.json").read_text())
    source = yaml.safe_load((ROOT / "configs/dl3dv_scene_v8.yaml").read_text())
    return config, recipe, source


class LongrunProtocolTest(unittest.TestCase):
    def test_v9_recipe_pins_v8_best_and_continues_its_exact_sample_offset(self):
        config, recipe, source = configurations()
        self.assertEqual(recipe["source_step"], 5750)
        self.assertEqual(
            recipe["source_checkpoint_sha256"],
            "706656491672d975fb4697a875ced9d521959122950f9c0c6bdbccbe6e889355",
        )
        self.assertEqual(
            recipe["source_checkpoint_sha256"],
            config["initialization"]["expected_source_sha256"],
        )
        consumed = (
            source["train"]["sample_offset"]
            + recipe["source_step"]
            * source["train"]["accumulation_steps"]
            * 24
            * source["train"]["scenes_per_rank"]
        )
        self.assertEqual(consumed, 258000)
        self.assertEqual(recipe["source_consumed_samples"], consumed)
        self.assertEqual(config["train"]["sample_offset"], consumed)
        self.assertTrue(config["initialization"]["continue_sample_stream"])
        self.assertEqual(config["data"]["view_counts"], [2, 4, 8, 16])
        for key in ("resolution", "views", "seed", "max_stride"):
            self.assertEqual(config["data"][key], recipe[key])
        extra = config["evaluation"]["additional"][0]
        self.assertEqual(extra["views"], recipe["multiview_evaluation"]["views"])
        self.assertEqual(config["train"]["steps"], 6000)
        self.assertEqual(config["train"]["warmup_steps"], 300)
        self.assertEqual(config["model"]["scene_parallel_size"], 1)
        self.assertFalse(config["model"]["high_res_memory"])
        self.assertNotIn("partial_unfreeze", config["model"])
        self.assertEqual(
            config["model"]["joint_finetune"], {"encoder_norm": "frozen_stats"}
        )

    def test_official_meta_model_matches_all_five_optimizer_group_counts(self):
        config, _, _ = configurations()
        # Import timm/torchvision before entering the meta-device context: their
        # registration-time probes require ordinary CPU tensor construction.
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
        model.freeze_encoder = config["model"]["freeze_encoder"]
        model.freeze_backend = config["model"]["freeze_backend"]
        model.partial_unfreeze = None
        configure_joint(model, config["model"]["joint_finetune"])
        optimizer, audit = build_optimizer(model, config["train"])
        self.assertEqual(audit["trainable_parameters"], 963735481)
        self.assertEqual(audit["frozen_parameters"], 4112)
        self.assertEqual(
            {group["name"]: group["parameters"] for group in audit["groups"]},
            dict(
                adapter=1579008,
                encoder=121500576,
                aggregator=604764160,
                camera=203565065,
                depth=32326672,
            ),
        )
        self.assertFalse(optimizer.state)
        changed = copy.deepcopy(config["train"])
        changed["parameter_groups"][0]["expected_parameters"] += 1
        with self.assertRaisesRegex(ValueError, "parameter count"):
            build_optimizer(model, changed)

    def test_pinned_partial_stage_initializes_joint_without_losing_other_base_tensors(
        self,
    ):
        config, recipe, source_config = configurations()
        model, _ = joint_fixture()
        source = copy.deepcopy(model)
        with torch.no_grad():
            source.adapter.weight.add_(3)
            source.backend.aggregator.frame_blocks[23].weight.add_(4)
        hashes = {key: recipe[key] for key in ("encoder_sha256", "omega_sha256")}
        state = dict(
            step=recipe["source_step"],
            contract_sha256="source-contract",
            consumed_microbatches=recipe["source_step"],
            consumed_samples=recipe["source_consumed_samples"],
            model=source.state_dict(),
            contract=dict(
                model=source_config["model"],
                train=source_config["train"],
                world_size=24,
                **hashes,
            ),
        )
        pointer = dict(
            step=recipe["source_step"],
            contract_sha256="source-contract",
            sha256=recipe["source_checkpoint_sha256"],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = export_stage(state, pointer, recipe["source_run"], root)
            self.assertEqual(
                metadata["source_consumed_samples"], config["train"]["sample_offset"]
            )
            configure_joint(model, config["model"]["joint_finetune"])
            unchanged = {
                name: value.clone() for name, value in model.state_dict().items()
            }
            initialize_stage(model, root / "stage.json", config["model"], hashes)
            for name, tensor in model.state_dict().items():
                expected = (
                    source.state_dict()[name]
                    if name in metadata["tensor_names"]
                    else unchanged[name]
                )
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
            self.assertTrue(model.encoder[0].weight.requires_grad)
            self.assertTrue(
                model.backend.aggregator.frame_blocks[0].weight.requires_grad
            )

    def test_source_identity_normalizes_line_endings_but_detects_code_and_config_edits(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = {
                "requirements.txt": b"torch\n",
                "pyproject.toml": b"[project]\nname='test'\n",
                "src/fvtr/entry.py": b"value = 1\n",
                "scripts/start.sh": b"#!/bin/bash\nexit 0\n",
                "configs/run.yaml": b"rate: 0.001\n",
                "third_party/vendor.py": b"version = 1\n",
            }
            for name, payload in inputs.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            first = source_fingerprint(root)
            self.assertEqual(first["files"], len(inputs))
            detailed = source_fingerprint(root, include_inventory=True)
            self.assertEqual(detailed["sha256"], first["sha256"])
            self.assertEqual(
                {item["path"] for item in detailed["inventory"]}, set(inputs)
            )
            for item in detailed["inventory"]:
                self.assertEqual(
                    item["sha256"], hashlib.sha256(inputs[item["path"]]).hexdigest()
                )
                self.assertEqual(item["normalized_bytes"], len(inputs[item["path"]]))
            for name, payload in inputs.items():
                (root / name).write_bytes(payload.replace(b"\n", b"\r\n"))
            self.assertEqual(source_fingerprint(root), first)
            for name, payload in inputs.items():
                (root / name).write_bytes(payload + b"# changed\n")
                self.assertNotEqual(source_fingerprint(root)["sha256"], first["sha256"])
                (root / name).write_bytes(payload)
            self.assertEqual(source_fingerprint(root), first)
            (root / "src/fvtr/weights.pt").write_bytes(b"excluded model artifact")
            self.assertEqual(source_fingerprint(root), first)
            (root / "src/fvtr/entry.py").rename(root / "src/fvtr/renamed.py")
            self.assertNotEqual(source_fingerprint(root)["sha256"], first["sha256"])

    def test_loader_options_preserve_workerless_mode_and_validate_accelerator_context(
        self,
    ):
        self.assertEqual(loader_options(dict(workers=0)), {})
        self.assertEqual(
            loader_options(
                dict(workers=4, loader_context="spawn", loader_timeout_seconds=300)
            ),
            dict(
                prefetch_factor=2,
                persistent_workers=True,
                timeout=300,
                multiprocessing_context="spawn",
            ),
        )
        for bad in (
            dict(workers=0, loader_timeout_seconds=1),
            dict(workers=-1),
            dict(workers=True),
            dict(workers=1, prefetch_factor=0),
            dict(workers=1, prefetch_factor=1.5),
            dict(workers=1, loader_context="fork"),
            dict(workers=1, loader_timeout_seconds=-1),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                loader_options(bad)

    def test_resource_estimate_includes_adam_states_and_independent_rank_margin(self):
        model = nn.Linear(3, 2)
        model.bias.requires_grad_(False)
        runtime = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"))
        config = dict(local_keep_last=3, minimum_free_gib=0)
        state_bytes = 4 * (8 + 2 * 6)
        with patch(
            "fvtr.training.longrun.shutil.disk_usage",
            return_value=SimpleNamespace(free=10000),
        ):
            report = resource_report(model, "unused", runtime, config)
            self.assertEqual(report["estimated_checkpoint_bytes"], state_bytes)
            self.assertEqual(report["required_free_bytes"], state_bytes * 12)
            self.assertEqual(report["free_bytes"], 10000)
            runtime.rank = 1
            report = resource_report(model, "unused", runtime, config)
            self.assertEqual(report["required_free_bytes"], state_bytes * 4)
        with (
            patch(
                "fvtr.training.longrun.shutil.disk_usage",
                return_value=SimpleNamespace(free=1),
            ),
            self.assertRaisesRegex(OSError, "checkpoint space"),
        ):
            resource_report(model, "unused", runtime, config)

    def test_resource_gate_covers_max_view_prefetch_across_all_local_workers(self):
        model = nn.Linear(3, 2)
        runtime = SimpleNamespace(rank=0, device=SimpleNamespace(type="cpu"))
        config = dict(local_keep_last=3, minimum_free_gib=0)
        data = dict(resolution=[8, 8], views=2, view_counts=[2, 4])
        training = dict(workers=4, prefetch_factor=2)
        expected = int(8 * (4 * 2 + 2) * 4 * 8 * 8 * 17 * 1.5)
        with (
            patch.dict("os.environ", {"LOCAL_WORLD_SIZE": "8"}),
            patch("fvtr.training.longrun.Path.is_dir", return_value=True),
            patch(
                "fvtr.training.longrun.shutil.disk_usage",
                return_value=SimpleNamespace(free=10**9),
            ),
        ):
            report = resource_report(model, "unused", runtime, config, data, training)
            self.assertEqual(report["shared_memory_required_bytes"], expected)
            self.assertEqual(report["shared_memory_free_bytes"], 10**9)
        with (
            patch.dict("os.environ", {"LOCAL_WORLD_SIZE": "8"}),
            patch("fvtr.training.longrun.Path.is_dir", return_value=True),
            patch(
                "fvtr.training.longrun.shutil.disk_usage",
                side_effect=[SimpleNamespace(free=10**9), SimpleNamespace(free=1)],
            ),
            self.assertRaisesRegex(OSError, "/dev/shm"),
        ):
            resource_report(model, "unused", runtime, config, data, training)


if __name__ == "__main__":
    unittest.main()
