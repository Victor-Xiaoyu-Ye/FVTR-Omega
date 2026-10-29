"""Real tiny-model continuation and promotion failures, without an NPU dependency."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.campaign import assess_metrics, read_gate, exchange_gate
from fvtr.training.longrun import next_batch
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import train
from test_scene_training import SceneData
from test_training_resume import TinyModel


def contract():
    return dict(
        schema="fvtr-training-v7",
        world_size=1,
        view_counts=[2, 4, 8, 16],
        longrun=dict(max_device_memory_fraction=0.85),
        train=dict(
            steps=60000, save_every=1000, parameter_groups=[dict(name="adapter")]
        ),
    )


def rows(count):
    result = [
        dict(
            step=i,
            phase="train",
            loss=1.0,
            gradient_norm=1.0,
            DI_throughput=56.0,
            seconds=1.0,
            data_seconds=0.1,
            depth_absrel=0.2,
            camera_relative_rotation_deg=1.0,
            scene_point_l1=0.1,
            gradient_norm_adapter=1.0,
            views_per_scene=[2, 4, 8, 16][(i - 1) % 4],
        )
        for i in range(1, count + 1)
    ]
    for step in (0, count):
        for phase in ("val", "val_8v"):
            result.append(
                dict(
                    step=step,
                    phase=phase,
                    depth_absrel=0.2,
                    camera_relative_rotation_deg=1.0,
                    scene_point_l1=0.1,
                )
            )
    return result


class CampaignTest(unittest.TestCase):
    def test_metrics_block_faults_and_report_time_without_a_calendar_limit(
        self,
    ):
        data = rows(1000)
        cfg = contract()
        resources = [dict(estimated_checkpoint_bytes=100)]
        report = assess_metrics(data, 1000, cfg, resources, 1000)
        self.assertLess(report["estimated_remaining_days"], 1)
        for mutation in (
            "missing",
            "nonfinite",
            "drift",
            "data",
            "memory",
            "no_gradient",
        ):
            changed = copy.deepcopy(data)
            if mutation == "missing":
                changed.pop(4)
            elif mutation == "nonfinite":
                changed[25]["loss"] = float("nan")
            elif mutation == "drift":
                changed[-1]["camera_relative_rotation_deg"] = 1.2
            elif mutation == "memory":
                changed[4]["peak_reserved_fraction"] = 0.95
            else:
                for row in changed[:1000]:
                    row[
                        "data_seconds"
                        if mutation == "data"
                        else "gradient_norm_adapter"
                    ] = 0.9 if mutation == "data" else 0.0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                assess_metrics(changed, 1000, cfg, resources, 1000)
        # Time is reported for a user decision, not an assumed fifteen-day slot.
        slow = assess_metrics(data, 1000, cfg, resources, 100000)
        self.assertGreater(slow["estimated_remaining_days"], 9)
        with self.assertRaisesRegex(ValueError, "elapsed time"):
            assess_metrics(data, 1000, cfg, resources, 0)

    def test_two_destinations_and_all_ranks_must_have_finished_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            roots = [str(root / name) for name in ("a", "b")]
            pointer = dict(
                step=64,
                path="checkpoints/test.pt",
                bytes=4,
                sha256="test",
                contract_sha256="test",
            )
            for destination in roots:
                folder = Path(destination)
                atomic_json(folder / "latest.json", pointer)
                (folder / "checkpoints").mkdir()
                (folder / "checkpoints/test.pt").write_bytes(b"test")
                atomic_json(
                    folder / "run.json",
                    dict(contract_sha256="test", contract=contract()),
                )
                atomic_json(
                    folder / "rank_status.json",
                    dict(rank=0, step=64, status="paused", unix_time=1),
                )
                atomic_json(
                    folder / "publication_status.json",
                    dict(status="synced", errors=[], unix_time=2),
                )
                atomic_json(
                    folder / "resources.json", dict(estimated_checkpoint_bytes=100)
                )
                (folder / "metrics.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows(64))
                )
            storage = Storage("local", retries=1)
            report = read_gate(storage, roots, 64, 1, 100)
            self.assertEqual(report["status"], "passed")
            exchange_gate(
                storage,
                str(root / "exchange"),
                report,
                0,
                1,
                root / "report.json",
                timeout=0,
            )
            with self.assertRaisesRegex(TimeoutError, "did not all"):
                exchange_gate(
                    storage,
                    str(root / "exchange2"),
                    dict(report, world=2),
                    0,
                    2,
                    root / "report2.json",
                    timeout=0,
                )
            atomic_json(
                Path(roots[1]) / "publication_status.json",
                dict(status="failed", errors=["offline"], unix_time=2),
            )
            with self.assertRaisesRegex(ValueError, "published pilot"):
                read_gate(storage, roots, 64, 1, 100)

    def test_batch_failure_is_collective_before_forward(self):
        runtime = Runtime("cpu")
        self.assertEqual(next_batch(iter([42]), runtime), 42)
        with self.assertRaisesRegex(RuntimeError, "StopIteration"):
            next_batch(iter([]), runtime)
        with (
            patch.object(runtime, "reduce", return_value=torch.tensor(1)),
            patch.object(
                runtime, "all_objects", return_value=[None, "other rank failed"]
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "other rank failed"):
                next_batch(iter([42]), runtime)

    def test_longrun_uses_pinned_node_cache_and_restores_rng_optimizer_and_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weight = root / "base.pt"
            weight.write_bytes(b"placeholder")
            cfg = dict(
                model=dict(
                    encoder_checkpoint=str(weight), omega_checkpoint=str(weight)
                ),
                data=dict(
                    manifest="unused",
                    resolution=[16, 16],
                    views=2,
                    view_counts=[2, 4, 8, 16],
                    seed=42,
                    max_stride=1,
                    backend="local",
                ),
                evaluation=dict(
                    at_start=True,
                    pose_selection=dict(
                        metric="camera_relative_rotation_deg", max_depth_absrel=10.0
                    ),
                ),
                train=dict(
                    seed=42,
                    steps=6,
                    warmup_steps=1,
                    learning_rate=0.01,
                    weight_decay=0,
                    accumulation_steps=1,
                    scenes_per_rank=1,
                    workers=0,
                    bf16=False,
                    gradient_clip=1,
                    save_every=2,
                    eval_every=2,
                    loss_weights=dict(depth=1, camera=1, gradient=0.1, point=0.5),
                    sample_offset=100,
                    pose_metrics=True,
                    parameter_groups=[
                        dict(
                            name="adapter",
                            prefixes=["value"],
                            expected_parameters=1,
                            learning_rate=0.01,
                        )
                    ],
                ),
                longrun=dict(
                    version=1,
                    local_keep_last=2,
                    minimum_free_gib=0,
                    publication_timeout_seconds=60,
                    max_device_memory_fraction=0.85,
                ),
                runtime=dict(
                    device="cpu", require_dual_write=True, sync_seconds=60, resume=False
                ),
            )

            def setup(name):
                result = copy.deepcopy(cfg)
                result["runtime"].update(
                    output_dir=str(root / name),
                    destinations=[str(root / (name + suffix)) for suffix in ("a", "b")],
                )
                return result

            def load(name):
                pointer = json.loads((root / name / "latest.json").read_text())
                return torch.load(
                    str(root / name / pointer["path"]), weights_only=False
                )

            with (
                patch("fvtr.training.trainer.create_dataset", SceneData),
                patch("fvtr.training.trainer.build_model", lambda config: TinyModel()),
                patch(
                    "fvtr.training.longrun.source_fingerprint",
                    return_value=dict(sha256="unchanged", files=1),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(setup("full"))
                split = setup("split")
                train(split, stop_after=2)
                split["runtime"]["resume"] = True
                train(split, stop_after=2)
                self.assertEqual(load("split")["step"], 2)
                train(split)
                first, second = load("full"), load("split")
                torch.testing.assert_close(
                    first["model"], second["model"], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    first["optimizer"]["state"],
                    second["optimizer"]["state"],
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(
                    first["optimizer"]["param_groups"],
                    second["optimizer"]["param_groups"],
                )
                self.assertEqual(first["scheduler"], second["scheduler"])
                self.assertEqual(second["consumed_samples"], 106)
                self.assertEqual(second["contract"]["schema"], "fvtr-training-v7")
                self.assertEqual(
                    len(list((root / "split/.checkpoint-cache").glob("*.pt"))), 1
                )
                receipt = json.loads((root / "split/resume_receipt.json").read_text())
                self.assertEqual(receipt["step"], 2)
                self.assertEqual(len(receipt["checkpoint_sha256"]), 64)
                # A new process with an elastic restart flag must resume, never fresh-start.
                elastic = setup("elastic")
                train(elastic, stop_after=2)
                with patch.dict("os.environ", TORCHELASTIC_RESTART_COUNT="1"):
                    train(elastic)
                torch.testing.assert_close(
                    first["model"], load("elastic")["model"], rtol=0, atol=0
                )


if __name__ == "__main__":
    unittest.main()
