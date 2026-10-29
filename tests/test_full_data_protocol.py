import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
from safetensors.torch import save_file

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.io.artifacts import Publisher, atomic_json, sha256
from fvtr.io.storage import Storage
from fvtr.io.npu_checkpoint import rebuild_cpu, load_trusted_cpu
from fvtr.models.initialization import initialize_adapter
from fvtr.training.evaluation import evaluate, evaluation_indices
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import move, train
from test_training_resume import TinyData, TinyModel


class FixedTinyData(TinyData):
    windows = list(range(5))
    window_fingerprint = "fixed-five"

    def __len__(self):
        return 5


class WarmTinyModel(TinyModel):
    def __init__(self):
        super().__init__()
        self.value.requires_grad_(False)
        self.adapter = torch.nn.Linear(1, 1, bias=False)

    def forward(self, images):
        result = super().forward(images)
        result["depth"] = result["depth"] + self.adapter.weight.reshape(1, 1, 1, 1)
        return result


def eval_worker(rank, world, port, root):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    torch.set_num_threads(1)
    rt = Runtime("cpu")
    rt.seed(71)
    pub = Publisher(Path(root) / f"rank{rank}", [], Storage("local"))
    cfg = dict(
        train=dict(bf16=False, loss_weights={"depth": 1, "camera": 1, "gradient": 0.1})
    )
    rng = rt.rng_state()["torch"].clone()
    model = TinyModel()
    # Constructor consumes no RNG; evaluation must restore the previous RNG and mode.
    result = evaluate(model, FixedTinyData(), cfg, rt, pub, 0, move)
    torch.testing.assert_close(rng, rt.rng_state()["torch"], rtol=0, atol=0)
    assert model.training
    atomic_json(Path(root) / f"result{rank}.json", result)
    rt.close()


class FullDataProtocolTest(unittest.TestCase):
    def test_audit_io_failure_does_not_publish_partial_manifest(self):
        path = Path(__file__).resolve().parents[1] / "scripts/audit_dl3dv.py"
        spec = importlib.util.spec_from_file_location("audit_dl3dv", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "manifest.json"
            argv = [
                str(path),
                "--rgb-cam-root",
                "rgb",
                "--depth-root",
                "depth",
                "--groups",
                "1K",
                "--output",
                str(out),
                "--workers",
                "1",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(module, "Storage") as storage,
                patch.object(
                    module, "audit_scene", side_effect=OSError("test-only read timeout")
                ),
            ):
                storage.return_value.list.return_value = [
                    {"uri": "rgb/1K/scene", "directory": True}
                ]
                with self.assertRaisesRegex(RuntimeError, "no manifest published"):
                    module.main()
            self.assertFalse(out.exists())
            report = json.loads(out.with_suffix(".failed.json").read_text())
            self.assertEqual(report["errors"][0]["kind"], "io_or_unexpected")

    def test_fixed_windows_are_stable_and_reject_training_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = dict(
                schema="fvtr-dl3dv-v1",
                roots={},
                scenes=[
                    dict(id="train", split="train", frames=["a", "b"]),
                    dict(id="val", split="val", frames=["a", "b", "c"]),
                ],
            )
            atomic_json(root / "data.json", manifest)
            protocol = dict(
                schema="fvtr-eval-windows-v1",
                manifest_sha256=sha256(root / "data.json"),
                views=2,
                resolution=[16, 16],
                windows=[dict(scene_id="val", frame_ids=["a", "c"])],
            )
            atomic_json(root / "eval.json", protocol)
            dataset = DL3DVOnline(
                root / "data.json",
                "val",
                resolution=[16, 16],
                backend="local",
                window_manifest=root / "eval.json",
            )
            with patch.object(
                dataset,
                "_load_window",
                side_effect=lambda scene, ids, index: (scene["id"], ids, index),
            ):
                self.assertEqual(dataset[0], ("val", [0, 2], 0))
            protocol["windows"][0]["scene_id"] = "train"
            atomic_json(root / "eval.json", protocol)
            with self.assertRaisesRegex(ValueError, "Invalid"):
                DL3DVOnline(
                    root / "data.json",
                    "val",
                    resolution=[16, 16],
                    backend="local",
                    window_manifest=root / "eval.json",
                )

    def test_balanced_builder_is_deterministic(self):
        path = Path(__file__).resolve().parents[1] / "scripts/build_eval_windows.py"
        spec = importlib.util.spec_from_file_location("build_windows", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        manifest = dict(
            scenes=[
                dict(id=x, split="val", frames=[f"f{i}" for i in range(50)])
                for x in ["b", "a"]
            ]
        )
        first = module.make_windows(manifest)
        manifest["scenes"].reverse()
        self.assertEqual(first, module.make_windows(manifest))
        self.assertEqual(len(first), 8)
        self.assertEqual({w["scene_id"] for w in first[:4]}, {"a"})

    def test_sharding_including_empty_ranks_has_no_duplicates(self):
        for world in [1, 2, 3, 8]:
            ids = [
                i
                for rank in range(world)
                for i in evaluation_indices(FixedTinyData(), rank, world)
            ]
            self.assertEqual(sorted(ids), list(range(5)))

    def test_gloo_uneven_evaluation_matches_single_rank(self):
        # Windows directory watchers may briefly retain just-written preview files.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            # Real collectives: rank workloads 2,2,1 and 1,1,1,1,1,0.
            results = []
            for world in [1, 3, 6]:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                root = str(Path(temp) / str(world))
                mp.spawn(eval_worker, args=(world, port, root), nprocs=world, join=True)
                result = json.loads((Path(root) / "result0.json").read_text())
                self.assertEqual(result["eval_samples"], 5)
                results.append(result)
            for key in ["loss", "depth_absrel", "depth_delta1"]:
                for result in results[1:]:
                    self.assertAlmostEqual(results[0][key], result[key], places=6)

    def test_adapter_initialization_checks_frozen_base_and_shape(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for key in ["encoder", "omega"]:
                (root / key).write_bytes(key.encode())
            config = {
                f"{key}_checkpoint": str(root / key) for key in ["encoder", "omega"]
            }
            source = torch.nn.Linear(2, 3)
            target = torch.nn.Module()
            target.adapter = torch.nn.Linear(2, 3)
            save_file(source.state_dict(), str(root / "adapter.safetensors"))
            meta = dict(
                schema="fvtr-adapter-init-v1",
                weights="adapter.safetensors",
                sha256=sha256(root / "adapter.safetensors"),
                **{f"{key}_sha256": sha256(root / key) for key in ["encoder", "omega"]},
            )
            atomic_json(root / "adapter.json", meta)
            initialize_adapter(target, root / "adapter.json", config)
            torch.testing.assert_close(
                source.weight, target.adapter.weight, rtol=0, atol=0
            )
            (root / "omega").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "different omega"):
                initialize_adapter(target, root / "adapter.json", config)

    def test_cpu_npu_storage_rebuild_preserves_offset_and_stride(self):
        x = torch.arange(60.0).reshape(6, 10)[1:5, ::2]
        y = rebuild_cpu(
            x._typed_storage(), x.storage_offset(), x.size(), x.stride(), False, {}, 29
        )
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cpu.pt"
            torch.save({"x": x}, path)
            torch.testing.assert_close(load_trusted_cpu(path)["x"], x, rtol=0, atol=0)

    def test_new_stage_starts_at_zero_with_only_adapter_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base.pt"
            base.write_bytes(b"test-only-base")
            weights = root / "adapter.safetensors"
            save_file({"weight": torch.tensor([[0.8]])}, str(weights))
            metadata = root / "adapter.json"
            atomic_json(
                metadata,
                dict(
                    schema="fvtr-adapter-init-v1",
                    weights=weights.name,
                    sha256=sha256(weights),
                    encoder_sha256=sha256(base),
                    omega_sha256=sha256(base),
                    source_pointer={"step": 200},
                ),
            )
            cfg = dict(
                model=dict(
                    name="test-only",
                    encoder_checkpoint=str(base),
                    omega_checkpoint=str(base),
                ),
                initialization=dict(adapter_metadata=str(metadata)),
                data=dict(
                    manifest="unused",
                    resolution=[16, 16],
                    views=2,
                    seed=42,
                    max_stride=1,
                    backend="local",
                ),
                evaluation=dict(windows="unused", at_start=True),
                train=dict(
                    seed=42,
                    steps=2,
                    warmup_steps=1,
                    learning_rate=0.01,
                    weight_decay=0.0,
                    accumulation_steps=1,
                    scenes_per_rank=1,
                    workers=0,
                    bf16=False,
                    gradient_clip=1.0,
                    save_every=2,
                    eval_every=2,
                    loss_weights={"depth": 1.0, "camera": 1.0, "gradient": 0.1},
                ),
                runtime=dict(
                    device="cpu",
                    output_dir=str(root / "run"),
                    destinations=[str(root / "a"), str(root / "b")],
                    require_dual_write=True,
                    sync_seconds=60,
                    resume=False,
                ),
            )
            with (
                patch("fvtr.training.trainer.create_dataset", FixedTinyData),
                patch(
                    "fvtr.training.trainer.build_model", lambda config: WarmTinyModel()
                ),
            ):
                train(cfg)
            rows = [
                json.loads(line)
                for line in (root / "run/metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [(r["phase"], r["step"]) for r in rows],
                [("val", 0), ("train", 1), ("train", 2), ("val", 2)],
            )
            checkpoints = list((root / "run/checkpoints").glob("*.pt"))
            self.assertEqual(len(checkpoints), 2)
            initial = torch.load(
                next(p for p in checkpoints if "00000000" in p.name), weights_only=False
            )
            self.assertEqual(initial["step"], 0)
            self.assertEqual(initial["consumed_microbatches"], 0)
            self.assertEqual(initial["optimizer"]["state"], {})
            self.assertEqual(initial["contract"]["schema"], "fvtr-training-v2")
            torch.testing.assert_close(
                initial["model"]["adapter.weight"],
                torch.tensor([[0.8]]),
                rtol=0,
                atol=0,
            )


if __name__ == "__main__":
    unittest.main()
