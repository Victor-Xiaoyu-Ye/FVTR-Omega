"""Native MVS adaptation uses paused 64-step and complete 1000-step receipts."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.campaign import PromotionRejected, read_gate
from fvtr.training.completion import read_complete


class MVSGateTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="fvtr-mvs-gate-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.roots = [str(self.directory / name) for name in ("primary", "mirror")]
        self.storage = Storage("local", retries=1)
        self.contract = dict(
            schema="fvtr-training-v9",
            dataset="mvs_synth",
            world_size=4,
            views=2,
            view_counts=[],
            resolution=[1088, 1920],
            evaluation=dict(protocol_version=2, additional=[dict(name="1v", views=1)]),
            train=dict(
                steps=1000,
                save_every=250,
                pose_metrics=True,
                loss_weights=dict(point=0.5),
                parameter_groups=[dict(name="adapter")],
            ),
            longrun=dict(max_device_memory_fraction=0.85),
        )
        self.digest = hashlib.sha256(
            json.dumps(self.contract, sort_keys=True).encode()
        ).hexdigest()

    def write_run(self, step, status):
        pointer = dict(
            schema="fvtr-checkpoint-v1",
            path=f"checkpoints/step_{step:08d}.pt",
            step=step,
            bytes=4,
            sha256=hashlib.sha256(b"data").hexdigest(),
            contract_sha256=self.digest,
        )
        rows = [
            dict(
                phase="train",
                step=i,
                loss=1.0,
                gradient_norm=0.5,
                gradient_norm_adapter=0.5,
                DI_throughput=510.0,
                seconds=2.0,
                data_seconds=0.1,
                depth_absrel=0.2,
                camera_relative_rotation_deg=2.0,
                scene_point_l1=0.1,
                views_per_scene=2,
                peak_reserved_fraction=0.6,
            )
            for i in range(1, step + 1)
        ]
        for evaluation_step in (0, step):
            rows.extend(
                [
                    dict(
                        phase="val",
                        step=evaluation_step,
                        depth_absrel=0.2,
                        camera_relative_rotation_deg=2.0,
                        scene_point_l1=0.1,
                    ),
                    dict(
                        phase="val_1v",
                        step=evaluation_step,
                        depth_absrel=0.2,
                        scene_point_l1=0.1,
                    ),
                ]
            )
        for root in self.roots:
            directory = Path(root)
            for alias in ("latest", "final"):
                atomic_json(directory / (alias + ".json"), pointer)
            checkpoint = directory / pointer["path"]
            checkpoint.parent.mkdir(exist_ok=True)
            checkpoint.write_bytes(b"data")
            for rank in range(4):
                base = directory / (f"workers/rank{rank}" if rank else "")
                atomic_json(
                    base / "run.json",
                    dict(
                        rank=rank,
                        world=4,
                        contract=self.contract,
                        contract_sha256=self.digest,
                        source_tree=dict(version=1, files=20, sha256="e" * 64),
                        session_started_unix=100,
                    ),
                )
                atomic_json(
                    base / "rank_status.json",
                    dict(
                        rank=rank,
                        step=step,
                        status=status,
                        unix_time=200,
                    ),
                )
                atomic_json(
                    base / "publication_status.json",
                    dict(
                        status="synced",
                        errors=[],
                        unix_time=201,
                        verification="checkpoint bytes and SHA256 verified after copy; pointers published last",
                    ),
                )
                atomic_json(
                    base / "resources.json", dict(estimated_checkpoint_bytes=100)
                )
                if step >= 1000:
                    atomic_json(
                        base / "resume_receipt.json",
                        dict(
                            step=64,
                            contract_sha256=self.digest,
                        ),
                    )
            for node in range(2):
                atomic_json(
                    directory / f"launcher/node{node}/exit.json",
                    dict(
                        exit_code=0,
                        unix_time=202,
                    ),
                )
        self.rows = rows
        self.write_metrics()

    def write_metrics(self):
        raw = "".join(json.dumps(row) + "\n" for row in self.rows)
        for root in self.roots:
            (Path(root) / "metrics.jsonl").write_text(raw, encoding="utf-8")

    def mutate(self, name, values):
        path = Path(self.roots[1]) / name
        row = json.loads(path.read_text(encoding="utf-8"))
        row.update(values)
        atomic_json(path, row)

    def gate(self, step):
        return read_gate(self.storage, self.roots, step, world=4, elapsed_seconds=100)

    def complete(self):
        return read_complete(self.storage, self.roots, world=4, nodes=2)

    def test_64_requires_paused_and_1000_requires_complete_with_exact_resume(self):
        self.write_run(64, "paused")
        self.assertEqual(self.gate(64)["status"], "passed")
        with self.assertRaisesRegex(ValueError, "configured steps"):
            self.complete()
        self.mutate("workers/rank3/rank_status.json", dict(status="complete"))
        with self.assertRaisesRegex(ValueError, "Rank 3"):
            self.gate(64)

        self.write_run(1000, "complete")
        report = self.gate(1000)
        self.assertEqual(set(report["quality"]), {"val", "val_1v"})
        self.assertNotIn("camera_relative_rotation_deg", report["quality"]["val_1v"])
        self.assertEqual(self.complete()["status"], "passed")
        self.mutate("workers/rank3/rank_status.json", dict(status="paused"))
        with self.assertRaisesRegex(ValueError, "Rank 3"):
            self.gate(1000)
        self.mutate("workers/rank3/rank_status.json", dict(status="complete"))
        self.mutate("workers/rank2/resume_receipt.json", dict(step=0))
        with self.assertRaisesRegex(ValueError, "Rank 2 did not restore"):
            self.gate(1000)

    def test_completion_requires_both_protocols_all_ranks_and_both_outputs(self):
        self.write_run(1000, "complete")
        self.assertEqual(self.complete()["step"], 1000)
        self.mutate("workers/rank2/publication_status.json", dict(status="failed"))
        with self.assertRaisesRegex(ValueError, "Rank 2"):
            self.complete()
        self.mutate("workers/rank2/publication_status.json", dict(status="synced"))
        self.mutate("launcher/node1/exit.json", dict(exit_code=1))
        with self.assertRaisesRegex(ValueError, "Node 1"):
            self.complete()
        self.mutate("launcher/node1/exit.json", dict(exit_code=0))
        self.rows = [
            r for r in self.rows if not (r["phase"] == "val_1v" and r["step"] == 1000)
        ]
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, "final evaluation: val_1v"):
            self.complete()
        with self.assertRaisesRegex(PromotionRejected, "evaluation: val_1v"):
            self.gate(1000)

    def test_quality_rejection_keeps_complete_checkpoint_available_for_review(self):
        self.write_run(1000, "complete")
        self.rows[-1]["depth_absrel"] = 0.23
        self.write_metrics()
        with self.assertRaisesRegex(PromotionRejected, "val_1v/depth_absrel"):
            self.gate(1000)
        self.assertEqual(self.complete()["status"], "passed")
        self.mutate("final.json", dict(sha256="f" * 64))
        with self.assertRaisesRegex(ValueError, "Final/latest"):
            self.complete()

    def test_pilot_approval_requires_exact_checkpoint_at_gate_step(self):
        self.write_run(64, "paused")
        pointer = json.loads((Path(self.roots[1]) / "latest.json").read_text())
        exchange = self.directory / "exchange"
        for node in range(2):
            atomic_json(
                exchange / f"step64/node{node}.json",
                dict(
                    nodes=2,
                    world=4,
                    step=64,
                    node_rank=node,
                    contract_sha256=self.digest,
                    checkpoint=pointer,
                ),
            )
        script = (
            Path(__file__).resolve().parents[1] / "scripts/check_longrun_approval.py"
        )
        spec = importlib.util.spec_from_file_location("mvs_approval_test", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        arguments = [
            str(script),
            "--root",
            str(exchange),
            "--run-root",
            self.roots[1],
            "--nodes",
            "2",
            "--world",
            "4",
            "--step",
            "64",
        ]
        with patch.object(module.sys, "argv", arguments):
            module.main()
            self.mutate("latest.json", dict(sha256="f" * 64))
            with self.assertRaisesRegex(ValueError, "matching completed"):
                module.main()
            # An interrupted authorized continuation may already have moved ahead.
            self.mutate("latest.json", dict(step=250))
            module.main()


if __name__ == "__main__":
    unittest.main()
