"""A paused final pointer must never advance an experiment suite."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.campaign import exchange_gate
from fvtr.training.completion import read_complete


class RunCompletionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.roots = [str(self.directory / name) for name in ("primary", "mirror")]
        self.storage = Storage("local", retries=1)
        self.contract = dict(
            schema="fvtr-training-v7", world_size=4, train=dict(steps=6000)
        )
        digest = hashlib.sha256(
            json.dumps(self.contract, sort_keys=True).encode()
        ).hexdigest()
        self.pointer = dict(
            schema="fvtr-checkpoint-v1",
            path="checkpoints/final.pt",
            step=6000,
            bytes=4,
            sha256=hashlib.sha256(b"data").hexdigest(),
            contract_sha256=digest,
        )
        self.rows = [dict(phase="train", step=step) for step in range(1, 6001)]
        self.rows += [
            dict(
                phase=phase,
                step=6000,
                depth_absrel=0.2,
                camera_relative_rotation_deg=2.0,
                scene_point_l1=0.1,
            )
            for phase in ("val", "val_8v")
        ]
        for root in self.roots:
            for alias in ("final", "latest"):
                atomic_json(Path(root) / (alias + ".json"), self.pointer)
            checkpoint = Path(root) / self.pointer["path"]
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"data")
            for rank in range(4):
                base = Path(root) / (f"workers/rank{rank}" if rank else "")
                atomic_json(
                    base / "run.json",
                    dict(
                        rank=rank,
                        world=4,
                        contract=self.contract,
                        contract_sha256=digest,
                        source_tree=dict(version=1, files=20, sha256="e" * 64),
                        session_started_unix=100,
                    ),
                )
                atomic_json(
                    base / "rank_status.json",
                    dict(rank=rank, step=6000, status="complete", unix_time=200),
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
            for node in range(2):
                atomic_json(
                    Path(root) / f"launcher/node{node}/exit.json",
                    dict(exit_code=0, unix_time=202),
                )
        self.write_metrics()

    def write_metrics(self):
        raw = "".join(json.dumps(row) + "\n" for row in self.rows)
        for root in self.roots:
            (Path(root) / "metrics.jsonl").write_text(raw)

    def change(self, name, mutate, destination=1):
        path = Path(self.roots[destination]) / name
        value = json.loads(path.read_text())
        mutate(value)
        atomic_json(path, value)

    def read(self):
        return read_complete(self.storage, self.roots, world=4, nodes=2)

    def test_valid_dual_roots_without_checkpoint_download(self):
        with patch.object(self.storage, "checksum", side_effect=AssertionError):
            report = self.read()
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["step"], 6000)
        self.assertEqual(report["checkpoint"], self.pointer)
        self.assertIn("no fresh checkpoint rehash", report["verification"])

    def test_paused_pilot_final_pointer_is_not_complete(self):
        for root in self.roots:
            for alias in ("final", "latest"):
                atomic_json(Path(root) / (alias + ".json"), dict(self.pointer, step=64))
        with self.assertRaisesRegex(ValueError, "configured steps"):
            self.read()

    def test_stale_final_pointer_rejected(self):
        self.change("final.json", lambda value: value.update(step=1000))
        with self.assertRaisesRegex(ValueError, "Final/latest"):
            self.read()

    def test_different_pointer_or_invalid_sha_rejected(self):
        self.change("final.json", lambda value: value.update(sha256="z" * 64))
        with self.assertRaisesRegex(ValueError, "Invalid checkpoint pointer"):
            self.read()

    def test_valid_but_different_checkpoint_identity_between_roots_rejected(self):
        for alias in ("final", "latest"):
            self.change(alias + ".json", lambda value: value.update(sha256="f" * 64))
        with self.assertRaisesRegex(ValueError, "Destinations disagree"):
            self.read()

    def test_checkpoint_size_is_checked(self):
        (Path(self.roots[1]) / self.pointer["path"]).write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "object size"):
            self.read()

    def test_missing_rank_rejected(self):
        (Path(self.roots[1]) / "workers/rank3/rank_status.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.read()

    def test_status_publication_and_source_errors_rejected(self):
        cases = (
            ("rank_status.json", {"status": "paused"}),
            ("rank_status.json", {"step": 64}),
            ("publication_status.json", {"status": "failed"}),
            ("publication_status.json", {"errors": ["upload failed"]}),
            ("publication_status.json", {"unix_time": 199}),
            ("publication_status.json", {"verification": "unchecked"}),
            ("run.json", {"source_tree": dict(version=1, files=20, sha256="f" * 64)}),
            ("run.json", {"contract_sha256": "f" * 64}),
        )
        for filename, updates in cases:
            with self.subTest(filename=filename, updates=updates):
                path = Path(self.roots[1]) / "workers/rank2" / filename
                original = path.read_bytes()
                self.change("workers/rank2/" + filename, lambda v: v.update(updates))
                with self.assertRaisesRegex(ValueError, "Rank 2"):
                    self.read()
                path.write_bytes(original)

    def test_bad_contract_hash_rejected(self):
        self.change("run.json", lambda v: v["contract"].update(world_size=8))
        with self.assertRaisesRegex(ValueError, "contract or source"):
            self.read()

    def test_invalid_launcher_exit_or_old_receipt_rejected(self):
        for updates in ({"exit_code": 1}, {"unix_time": 199}):
            with self.subTest(updates=updates):
                self.change("launcher/node1/exit.json", lambda v: v.update(updates))
                with self.assertRaisesRegex(ValueError, "Node 1"):
                    self.read()
                self.change(
                    "launcher/node1/exit.json",
                    lambda v: v.update(exit_code=0, unix_time=202),
                )

    def test_metrics_must_match_and_cover_all_steps_and_final_evaluations(self):
        path = Path(self.roots[1]) / "metrics.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "different metric histories"):
            self.read()
        path.write_bytes(original)
        removed = self.rows.pop(2)
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, "training history"):
            self.read()
        self.rows.insert(2, removed)
        self.rows.pop()
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, "final evaluation: val_8v"):
            self.read()

    def test_completion_exchange_requires_other_node_same_checkpoint(self):
        report = self.read()
        exchange = str(self.directory / "exchange")
        other = dict(
            step=6000,
            nodes=2,
            world=4,
            checkpoint=report["checkpoint"],
            contract_sha256=report["contract_sha256"],
            node_rank=1,
        )
        atomic_json(Path(exchange) / "step6000/node1.json", other)
        exchange_gate(
            self.storage, exchange, report, 0, 2, self.directory / "complete.json", 1
        )
        other["checkpoint"] = dict(other["checkpoint"], step=64)
        atomic_json(Path(exchange) / "step6000/node1.json", other)
        with self.assertRaisesRegex(TimeoutError, "Gate nodes"):
            exchange_gate(
                self.storage,
                exchange,
                report,
                0,
                2,
                self.directory / "complete.json",
                0,
            )

    def test_nonfinite_final_quality_cannot_advance_suite(self):
        self.rows[-1]["scene_point_l1"] = float("nan")
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, "nonfinite final evaluation"):
            self.read()

    def test_cli_records_failure_instead_of_advancing_after_timeout(self):
        script = Path(__file__).resolve().parents[1] / "scripts/check_run_completion.py"
        spec = importlib.util.spec_from_file_location("completion_cli", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.directory / "complete.json"
        args = [
            str(script),
            "--root",
            self.roots[0],
            "--root",
            self.roots[1],
            "--world",
            "4",
            "--nodes",
            "2",
            "--node-rank",
            "0",
            "--output",
            str(output),
            "--exchange-root",
            str(self.directory / "exchange"),
            "--backend",
            "local",
            "--timeout",
            "1",
        ]
        with (
            patch.object(module.sys, "argv", args),
            patch.object(
                module, "read_complete", side_effect=ValueError("still paused")
            ),
            patch.object(module.time, "monotonic", side_effect=[10, 12]),
            patch.object(module, "exchange_gate") as exchange,
            self.assertRaisesRegex(TimeoutError, "still paused"),
        ):
            module.main()
        exchange.assert_not_called()
        self.assertEqual(json.loads(output.read_text())["status"], "failed")

    def test_cli_only_publishes_passed_after_node_exchange(self):
        script = Path(__file__).resolve().parents[1] / "scripts/check_run_completion.py"
        spec = importlib.util.spec_from_file_location("completion_success_cli", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.directory / "complete.json"
        args = [
            str(script),
            "--root",
            self.roots[0],
            "--root",
            self.roots[1],
            "--world",
            "4",
            "--nodes",
            "2",
            "--node-rank",
            "0",
            "--output",
            str(output),
            "--exchange-root",
            str(self.directory / "exchange"),
            "--backend",
            "local",
            "--timeout",
            "30",
        ]

        def exchange(*unused):
            self.assertEqual(json.loads(output.read_text())["status"], "local_passed")

        with (
            patch.object(module.sys, "argv", args),
            patch.object(module, "exchange_gate", side_effect=exchange) as barrier,
        ):
            module.main()
        barrier.assert_called_once()
        self.assertEqual(json.loads(output.read_text())["status"], "passed")


if __name__ == "__main__":
    unittest.main()
