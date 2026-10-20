"""A diagnostic must expose publication failures without touching source runs."""

from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.run_diagnostics import collect, print_report
from fvtr.io.storage import Storage


ROOT = Path(__file__).resolve().parents[1]
SUITE = "accel_20261019_01"
RUN = "dl3dv_joint_v9_" + SUITE


class ReadOnlyStorage(Storage):
    def __init__(self):
        super().__init__("local", retries=1)
        self.reads = []
        self.lists = []

    @contextmanager
    def _open_read(self, uri):
        self.reads.append(uri)
        if not uri.endswith((".json", "stdout.log")):
            raise AssertionError("Unexpected payload read: " + uri)
        with super()._open_read(uri) as stream:
            yield stream

    def copy(self, *args, **kwargs):
        raise AssertionError("Diagnostics must not copy anything")

    def list(self, prefix, delimiter="/"):
        self.lists.append(prefix)
        if delimiter != "/":
            raise AssertionError("Diagnostics must not recursively list payloads")
        return super().list(prefix, delimiter)

    def object_size(self, *args, **kwargs):
        raise AssertionError("Diagnostics must use direct reads")


class RunDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / RUN
        self.run.mkdir()

    def write(self, relative, value):
        path = self.run / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def metadata(self):
        self.write(
            "run.json",
            dict(
                rank=0,
                world=24,
                contract_sha256="a" * 64,
                source_tree=dict(sha256="b" * 64, files=140, version=1),
                contract=dict(
                    schema="fvtr-training-v7",
                    world_size=24,
                    train=dict(steps=6000),
                    password="secret_contract",
                ),
                config=dict(
                    model=dict(
                        name="fastvithd_omega",
                        token="secret_model",
                        malicious=dict(AK="secret_nested"),
                    ),
                    train=dict(steps=6000, api_key="secret_train"),
                    runtime=dict(
                        destinations=["obs://bucket/destination"],
                        device="npu",
                        token="secret_runtime",
                    ),
                    environment=dict(SECRET_ACCESS_KEY="secret_environment"),
                ),
            ),
        )

    def test_actual_publication_failure_and_stored_step_are_visible_read_only(self):
        self.metadata()
        error = dict(
            destination="/mounted/output",
            path="/mounted/output/rank_status.json",
            relative_path="rank_status.json",
            operation="copy",
            error_type="PermissionError",
            error="[Errno 13] Permission denied",
        )
        self.write(
            "workers/rank2/publication_status.json",
            dict(status="failed", errors=[error]),
        )
        self.write(
            "workers/rank2/rank_status.json", dict(rank=2, step=64, status="paused")
        )
        self.write(
            "workers/rank2/publication_health.json",
            dict(errors=["Publication failed to 1 destination operations"]),
        )
        self.write(
            "latest.json",
            dict(
                step=64,
                path="checkpoints/never-download.pt",
                sha256="c" * 64,
                bytes=8000000000,
            ),
        )
        self.write("launcher/node0/exit.json", dict(exit_code=74))
        before = {
            p: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        storage = ReadOnlyStorage()
        report = collect(storage, str(self.root), SUITE)
        after = {
            p: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)
        run = report["runs"][0]
        self.assertEqual(
            run["receipts"]["workers/rank2/publication_status.json"]["errors"], [error]
        )
        self.assertEqual(run["receipts"]["latest.json"]["step"], 64)
        self.assertEqual(
            run["receipts"]["workers/rank2/rank_status.json"]["status"], "paused"
        )
        self.assertFalse(any(".pt" in path for path in storage.reads))
        self.assertFalse(
            any(path.endswith("publication_health.json") for path in storage.reads)
        )
        self.assertIn("publication_health.json", run["local_only"])
        self.assertEqual(len(report["runs"]), 4)

    def test_absent_metadata_nodes_and_unstarted_runs_do_not_issue_get(self):
        storage = ReadOnlyStorage()
        report = collect(storage, str(self.root), SUITE)
        self.assertEqual(storage.reads, [])
        self.assertEqual(len(storage.lists), 2)
        self.assertEqual(len(set(storage.lists)), 2)
        self.assertTrue(
            all(
                not run["metadata_available"]
                and not run["log_evidence"]
                and not run["read_errors"]
                and run["missing_objects"]
                for run in report["runs"]
            )
        )
        self.assertIn("not_listed", json.dumps(report))
        self.assertEqual(report["listings"][0]["names"], [RUN + "/"])
        self.write("run.json", ["invalid metadata"])
        report = collect(storage, str(self.root), SUITE)
        self.assertFalse(report["runs"][0]["available"])
        self.assertEqual(
            report["runs"][0]["read_errors"][0]["error"], "Expected a JSON object"
        )

    def test_missing_rank_status_is_observed_without_a_get_or_exception(self):
        self.metadata()
        self.write("workers/rank2/publication_status.json", dict(status="failed"))
        storage = ReadOnlyStorage()
        report = collect(storage, str(self.root), SUITE)
        run = report["runs"][0]
        self.assertEqual(run["read_errors"], [])
        self.assertTrue(
            any(
                item["path"].endswith("workers/rank2/rank_status.json")
                for item in run["missing_objects"]
            )
        )
        self.assertFalse(
            any(path.endswith("rank_status.json") for path in storage.reads)
        )
        self.assertTrue(
            any(
                row["path"].endswith("workers/rank2")
                and row["names"] == ["publication_status.json"]
                for row in report["listings"]
            )
        )

    def test_list_permission_failure_is_an_error_and_keeps_direct_read_fallback(self):
        self.metadata()
        self.write("launcher/node0/exit.json", dict(exit_code=74))
        storage = ReadOnlyStorage()
        with patch.object(
            storage, "list", side_effect=PermissionError("LIST status=403 AccessDenied")
        ) as listing:
            report = collect(storage, str(self.root), SUITE)
        listing.assert_called_once()
        self.assertEqual(report["listings"][0]["status"], "error")
        self.assertIn("403", report["listings"][0]["error"])
        self.assertTrue(report["runs"][0]["metadata_available"])
        self.assertEqual(
            report["runs"][0]["receipts"]["launcher/node0/exit.json"]["exit_code"], 74
        )
        self.assertTrue(all(not run["missing_objects"] for run in report["runs"]))
        self.assertFalse(
            any(path.endswith("publication_health.json") for path in storage.reads)
        )

    def test_run_list_failure_keeps_existing_launcher_evidence_and_root_inventory(self):
        self.write("launcher/node1/exit.json", dict(exit_code=74))
        unexpected = self.root / "a_different_suite"
        unexpected.mkdir()
        (unexpected / "weights.pt").write_bytes(b"never read")
        storage = ReadOnlyStorage()
        original = storage.list

        def listing(prefix, delimiter="/"):
            if Path(prefix) == self.run:
                raise PermissionError("run LIST status=403 AccessDenied")
            return original(prefix, delimiter)

        with patch.object(storage, "list", side_effect=listing):
            report = collect(storage, str(self.root), SUITE)
        run = report["runs"][0]
        self.assertFalse(run["metadata_available"])
        self.assertEqual(run["missing_objects"], [])
        self.assertEqual(run["receipts"]["launcher/node1/exit.json"]["exit_code"], 74)
        self.assertIn("a_different_suite/", report["listings"][0]["names"])
        self.assertEqual(report["listings"][1]["status"], "error")
        self.assertFalse(any("a_different_suite" in uri for uri in storage.reads))
        output = io.StringIO()
        with patch("sys.stdout", output):
            print_report(report)
        self.assertIn("a_different_suite/", output.getvalue())

    def test_full_config_and_credentials_are_never_copied(self):
        self.metadata()
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        self.assertNotIn("secret_", json.dumps(report))
        self.assertNotIn("environment", json.dumps(report))
        metadata = report["runs"][0]["metadata"]
        self.assertEqual(metadata["model"], dict(name="fastvithd_omega"))
        self.assertEqual(metadata["train"], dict(steps=6000))
        self.assertEqual(
            metadata["runtime"]["destinations"], ["obs://bucket/destination"]
        )

    def test_log_prefix_read_is_bounded_and_context_output_is_capped(self):
        self.metadata()
        path = self.run / "launcher/node0/stdout.log"
        path.parent.mkdir(parents=True)
        path.write_text(
            "".join(f"[publication retry] failed {i}\n" for i in range(500)),
            encoding="utf-8",
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE, max_log_bytes=8000)
        log = report["runs"][0]["logs"]["launcher/node0/stdout.log"]
        self.assertTrue(log["prefix_truncated"])
        self.assertEqual(log["bytes_read"], 8001)
        self.assertEqual(len(log["context_lines"]), 150)
        self.assertGreater(log["context_lines"][0]["line"], 1)
        output = io.StringIO()
        with patch("sys.stdout", output):
            print_report(report)
        self.assertIn("run_diagnostic_summary", output.getvalue())
        self.assertIn("[publication retry] failed", output.getvalue())

    def test_traceback_keeps_intermediate_stack_file_and_exact_io_path(self):
        self.metadata()
        path = self.run / "launcher/node0/stdout.log"
        path.parent.mkdir(parents=True)
        path.write_text(
            "normal output\nTraceback (most recent call last):\n"
            + "  File /code/train.py, line 123\n" * 20
            + "PermissionError: /mounted/private/path\n",
            encoding="utf-8",
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        contexts = report["runs"][0]["logs"]["launcher/node0/stdout.log"][
            "context_lines"
        ]
        self.assertTrue(any("train.py" in line["text"] for line in contexts))
        self.assertIn("PermissionError: /mounted/private/path", contexts[-1]["text"])

    def test_invalid_suite_and_unbounded_reads_are_rejected_before_io(self):
        for suite, limit in (
            ("../escape", 1),
            (SUITE, 0),
            (SUITE, 16 * 1024**2 + 1),
            (SUITE, True),
        ):
            storage = ReadOnlyStorage()
            with self.assertRaises(ValueError):
                collect(storage, str(self.root), suite, limit)
            self.assertEqual(storage.reads, [])

    def test_cli_writes_only_local_report_and_prints_failures_without_torch(self):
        spec = importlib.util.spec_from_file_location(
            "diagnostic_cli", ROOT / "scripts/diagnose_publication.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = self.root / "diagnostic-report.json"
        stdout = io.StringIO()
        args = [
            "diagnose_publication.py",
            "--root",
            str(self.root),
            "--suite-id",
            SUITE,
            "--output",
            str(output),
            "--backend",
            "local",
        ]
        with (
            patch("sys.argv", args),
            patch("sys.stdout", stdout),
            patch.object(module, "Storage", return_value=ReadOnlyStorage()),
        ):
            module.main()
        report = json.loads(output.read_text())
        self.assertEqual(len(report["runs"]), 4)
        self.assertIn("not_listed", stdout.getvalue())
        self.assertIn("run_diagnostic_listing", stdout.getvalue())
        self.assertEqual(
            json.loads(stdout.getvalue().splitlines()[-1])["path"],
            str(output.resolve()),
        )
        with (
            patch("sys.argv", args[:-3] + ["obs://forbidden/report.json"]),
            patch("sys.stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                module.main()

        failure_stdout = io.StringIO()
        with (
            patch("sys.argv", args),
            patch("sys.stdout", failure_stdout),
            patch.object(module, "Storage", return_value=ReadOnlyStorage()),
            patch.object(
                module, "atomic_json", side_effect=OSError("No space left on device")
            ),
        ):
            with self.assertRaisesRegex(OSError, "No space left"):
                module.main()
        self.assertIn("run_diagnostic_summary", failure_stdout.getvalue())

    def test_missing_metadata_still_exposes_launcher_actual_error(self):
        self.write(
            "launcher/node1/publication_status.json",
            dict(
                status="failed",
                errors=[
                    dict(
                        operation="copy",
                        path="/broken/output/stdout.log",
                        error="Permission denied",
                    )
                ],
            ),
        )
        path = self.run / "launcher/node1/stdout.log"
        path.write_text(
            "PermissionError: /broken/output/stdout.log\n", encoding="utf-8"
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        run = report["runs"][0]
        self.assertFalse(run["metadata_available"])
        self.assertTrue(run["log_evidence"])
        self.assertEqual(
            run["receipts"]["launcher/node1/publication_status.json"]["errors"][0][
                "path"
            ],
            "/broken/output/stdout.log",
        )
        self.assertIn(
            "PermissionError",
            run["logs"]["launcher/node1/stdout.log"]["context_lines"][0]["text"],
        )

    def test_legacy_mox_error_fields_survive_without_a_python_exception(self):
        self.metadata()
        path = self.run / "launcher/node0/stdout.log"
        path.parent.mkdir(parents=True)
        path.write_text(
            "ERROR:root:Failed to call:\n"
            "    getObjectMetadata\n"
            "stat:403\nerrorCode:AccessDenied\n"
            "errorMessage:the destination cannot be overwritten\n",
            encoding="utf-8",
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        contexts = report["runs"][0]["logs"]["launcher/node0/stdout.log"][
            "context_lines"
        ]
        self.assertIn("stat:403", [line["text"] for line in contexts])
        self.assertIn("errorCode:AccessDenied", [line["text"] for line in contexts])

    def test_source_revision_survives_many_later_error_contexts(self):
        self.metadata()
        path = self.run / "launcher/node0/stdout.log"
        path.parent.mkdir(parents=True)
        path.write_text(
            "Launcher: /code/train_baseline.sh\nSource revision: 841f88e\n"
            + "[publication retry] Publication failed to 1 destination operations\n"
            * 300,
            encoding="utf-8",
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        contexts = report["runs"][0]["logs"]["launcher/node0/stdout.log"][
            "context_lines"
        ]
        self.assertEqual(len(contexts), 150)
        self.assertEqual(contexts[1]["text"], "Source revision: 841f88e")

    def test_first_backend_error_survives_generic_retry_flood_and_final_traceback(self):
        self.metadata()
        path = self.run / "launcher/node0/stdout.log"
        path.parent.mkdir(parents=True)
        path.write_text(
            "Launcher: /code/train_baseline.sh\nSource revision: 841f88e\n"
            "ERROR:root:Failed to call:\n"
            "args=('bucket', 'runs/real-failing-path/rank_status.json')\n"
            "stat:403\nerrorCode:AccessDenied\nerrorMessage:write forbidden\n"
            + "[publication retry] Publication failed to 1 destination operations\n"
            * 500
            + "Traceback (most recent call last):\n"
            + "  File /code/train.py, line 123\n" * 90
            + "OSError: Publication failed to 1 destination operations\n",
            encoding="utf-8",
        )
        report = collect(ReadOnlyStorage(), str(self.root), SUITE)
        contexts = report["runs"][0]["logs"]["launcher/node0/stdout.log"][
            "context_lines"
        ]
        text = "\n".join(line["text"] for line in contexts)
        self.assertLessEqual(len(contexts), 150)
        for expected in (
            "stat:403",
            "errorCode:AccessDenied",
            "real-failing-path/rank_status.json",
            "Traceback (most recent call last):",
            "OSError: Publication failed",
        ):
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
