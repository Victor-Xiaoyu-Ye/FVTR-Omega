"""Cross-node audit completion requires exact coverage and both report copies."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.storage import Storage
from fvtr.io.wai_audit import audit_contract
from fvtr.io.wai_audit_reports import AuditReports
from fvtr.io.wai_repair import fingerprint

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "wai_audit_summary_cli", ROOT / "scripts/summarize_wai_audit.py"
)
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


def scene_row(name, *, rejected=False):
    prefix = f"scenes/{name}/{'b' * 64}"
    pointer = dict(
        schema="fvtr-wai-audit-pointer-v1",
        path=f"objects/{'c' * 64}.json",
        sha256="c" * 64,
        bytes=123,
    )
    return dict(
        scene_id=name,
        metadata_sha256="b" * 64,
        frames=3,
        terminal_frames=3,
        status="rejected" if rejected else "content_candidate",
        complete=True,
        training_ready=False,
        statuses={"content_candidate": 2, "rejected": 1}
        if rejected
        else {"content_candidate": 3},
        category_counts={"invalid_depth": 1} if rejected else {},
        chunks=[f"{prefix}/chunks/{start:08d}.json" for start in (0, 2)],
        chunk_objects=[
            dict(pointer, relative=f"{prefix}/chunks/{start:08d}.json")
            for start in (0, 2)
        ],
        summary_path=f"{prefix}/summary.json",
        summary_object=pointer,
    )


def shard_pair(contract, names, nodes, rank, job):
    assigned = names[rank::nodes]
    shared = dict(
        contract_sha256=fingerprint(contract),
        job_id=job,
        nodes=nodes,
        node_rank=rank,
        selected_scenes_sha256=fingerprint(names),
    )
    run = dict(
        shared,
        contract=contract,
        selected_scenes=names,
        assigned_scenes=assigned,
    )
    scenes = [scene_row(name, rejected=name == "b") for name in assigned]
    summary = dict(
        shared,
        phase="complete",
        finished=True,
        complete=True,
        training_ready=False,
        assigned=len(assigned),
        processed=len(assigned),
        scenes=scenes,
        statuses=dict(CLI.Counter(scene["status"] for scene in scenes)),
        category_counts={"invalid_depth": 1} if "b" in assigned else {},
    )
    return run, summary


class WAIAuditSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contract = audit_contract(
            {"sequence_sha256": "a" * 64}, str(self.root / "dataset"), chunk_frames=2
        )
        self.roots = [str(self.root / "mirror-a"), str(self.root / "mirror-b")]
        self.storage = Storage("local", retries=1)
        self.reports = AuditReports(
            self.storage, self.root / "scratch", self.roots, self.contract
        )
        self.names = ["a", "b"]

    def publish_nodes(self, nodes=3, job="job-1"):
        for rank in range(nodes):
            run, summary = shard_pair(self.contract, self.names, nodes, rank, job)
            prefix = f"attempts/{job}/node{rank}"
            self.reports.write(f"{prefix}/run.json", run)
            self.reports.write(f"{prefix}/summary.json", summary)

    def test_three_nodes_empty_shard_global_double_publication_and_changed_topology(
        self,
    ):
        self.publish_nodes()
        first = CLI.aggregate(self.reports, self.names, 3, "job-1", 0, 1)
        self.assertTrue(first["audit_complete"])
        self.assertFalse(first["training_ready"])
        self.assertEqual(first["scenes"], 2)
        self.assertEqual(first["frames"], 6)
        self.assertEqual(
            first["frame_statuses"], {"content_candidate": 5, "rejected": 1}
        )
        self.assertEqual(first["shards"][2]["scenes"], 0)
        self.assertEqual(
            CLI.aggregate(self.reports, self.names, 3, "job-1", 2, 1), first
        )
        for root in self.reports.roots:
            self.assertTrue(
                (Path(root) / "attempts/job-1/global_summary.json").is_file()
            )
        self.publish_nodes(nodes=2, job="job-2")
        second = CLI.aggregate(self.reports, self.names, 2, "job-2", 0, 1)
        self.assertEqual(second["frames"], first["frames"])
        self.assertEqual(second["contract_sha256"], first["contract_sha256"])
        self.assertNotEqual(second["job_id"], first["job_id"])

    def test_rejects_forged_coverage_contract_and_inconsistent_counts(self):
        cases = {
            "assignment": lambda run, summary: run.update(assigned_scenes=[]),
            "selection": lambda run, summary: run.update(selected_scenes=["a"]),
            "contract": lambda run, summary: run.update(contract={}),
            "identity": lambda run, summary: summary.update(nodes=4),
            "duplicate": lambda run, summary: summary["scenes"].append(
                summary["scenes"][0]
            ),
            "training_ready": lambda run, summary: summary.update(training_ready=True),
            "frame_count": lambda run, summary: summary["scenes"][0].update(
                terminal_frames=2
            ),
            "chunk_coverage": lambda run, summary: summary["scenes"][0].update(
                chunks=[]
            ),
            "scene_totals": lambda run, summary: summary.update(
                statuses={"content_candidate": 2}
            ),
            "category_totals": lambda run, summary: summary.update(
                category_counts={"invalid_depth": 1}
            ),
            "input_changed": lambda run, summary: summary["scenes"][0].update(
                category_counts={"metadata_changed": 1}
            ),
        }
        for label, mutate in cases.items():
            with self.subTest(case=label):
                run, summary = shard_pair(self.contract, self.names, 3, 0, "job-1")
                mutate(run, summary)
                with self.assertRaises(ValueError):
                    CLI.validate_shard(
                        run, summary, self.contract, self.names, 3, 0, "job-1"
                    )

    def test_peer_failure_or_incomplete_audit_never_publishes_global(self):
        for phase in ("failed", "incomplete"):
            with self.subTest(phase=phase):
                job = "job-" + phase
                self.publish_nodes(job=job)
                _, summary = shard_pair(self.contract, self.names, 3, 1, job)
                summary.update(phase=phase, complete=False)
                self.reports.write(f"attempts/{job}/node1/summary.json", summary)
                with self.assertRaisesRegex(RuntimeError, "Node 1 audit failed"):
                    CLI.aggregate(self.reports, self.names, 3, job, 0, 1)
                self.assertIsNone(
                    self.reports.read(f"attempts/{job}/global_summary.json")
                )

    def test_one_missing_mirror_is_not_double_publication(self):
        self.publish_nodes()
        missing = Path(self.reports.roots[1]) / "attempts/job-1/node1/summary.json"
        missing.unlink()
        self.assertIsNotNone(self.reports.read("attempts/job-1/node1/summary.json"))
        with self.assertRaises(TimeoutError):
            CLI.aggregate(self.reports, self.names, 3, "job-1", 0, 0)
        self.assertIsNone(self.reports.read("attempts/job-1/global_summary.json"))

    def test_waits_for_completion_and_does_not_reread_completed_peers(self):
        self.publish_nodes()
        _, final = shard_pair(self.contract, self.names, 3, 1, "job-1")
        running = copy.deepcopy(final)
        running.update(phase="running", finished=False, complete=False)
        self.reports.write("attempts/job-1/node1/summary.json", running)
        calls = []
        original = self.reports.read

        def read(*args, **kwargs):
            calls.append(args[0])
            return original(*args, **kwargs)

        def finish(_):
            self.reports.write("attempts/job-1/node1/summary.json", final)

        with (
            patch.object(self.reports, "read", side_effect=read),
            patch.object(CLI.time, "sleep", side_effect=finish),
        ):
            result = CLI.collect_shards(self.reports, self.names, 3, "job-1", 10)
        self.assertEqual(len(result), 3)
        self.assertEqual(calls.count("attempts/job-1/node0/summary.json"), 1)
        self.assertEqual(calls.count("attempts/job-1/node1/summary.json"), 2)

    def test_startup_failure_without_run_report_fails_other_nodes(self):
        self.publish_nodes()
        for root in self.reports.roots:
            (Path(root) / "attempts/job-1/node1/run.json").unlink()
        _, summary = shard_pair(self.contract, self.names, 3, 1, "job-1")
        summary.update(phase="failed", complete=False, error="Missing decoder")
        self.reports.write("attempts/job-1/node1/summary.json", summary)
        with self.assertRaisesRegex(RuntimeError, "Node 1 audit failed"):
            CLI.aggregate(self.reports, self.names, 3, "job-1", 0, 0)

    def test_single_verified_failure_stops_peers_when_other_mirror_is_stale(self):
        self.publish_nodes()
        _, failed = shard_pair(self.contract, self.names, 3, 1, "job-1")
        failed.update(phase="failed", complete=False)
        copy_file = self.storage.copy

        def copy_one(source, destination):
            if destination.startswith(self.reports.roots[1]):
                raise IOError("Mirror unavailable")
            copy_file(source, destination)

        with patch.object(self.storage, "copy", side_effect=copy_one):
            with self.assertRaises(IOError):
                self.reports.write("attempts/job-1/node1/summary.json", failed)
        with self.assertRaisesRegex(RuntimeError, "Node 1 audit failed"):
            CLI.aggregate(self.reports, self.names, 3, "job-1", 0, 0)
        self.assertIsNone(self.reports.read("attempts/job-1/global_summary.json"))

    def test_real_audit_and_summary_clis_include_empty_node(self):
        from test_wai_audit import fixture

        recipe, names = fixture(self.root, scenes=2, frames=3)
        recipe_path = self.root / "recipe.json"
        recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
        shared = [
            "--recipe",
            str(recipe_path),
            "--local",
            str(self.root / "audit-scratch"),
            "--report-root",
            self.roots[0],
            "--report-root",
            self.roots[1],
            "--backend",
            "local",
            "--job-id",
            "real-cli",
            "--nodes",
            "3",
            "--chunk-frames",
            "2",
        ]
        for rank in range(3):
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/audit_wai_dataset.py"),
                    *shared,
                    "--node-rank",
                    str(rank),
                    "--workers",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for rank in (0, 2, 1):
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/summarize_wai_audit.py"),
                    *shared,
                    "--node-rank",
                    str(rank),
                    "--wait-seconds",
                    "5",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(summary["scenes"], len(names))
            self.assertEqual(summary["frames"], 6)
            self.assertTrue(summary["audit_complete"])
            self.assertFalse(summary["training_ready"])


if __name__ == "__main__":
    unittest.main()
