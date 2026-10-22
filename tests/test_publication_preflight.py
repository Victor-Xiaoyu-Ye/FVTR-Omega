"""Mutable output controls must survive cached reads and real overwrites."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from fvtr.io.publication_preflight import check_publication_storage
from fvtr.io.storage import Storage

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


class CachedStorage:
    def __init__(self):
        self.objects = {}
        self.cache = {}
        self.copies = []
        self.fresh_reads = []

    def copy(self, source, destination):
        self.copies.append(destination)
        self.objects[destination] = Path(source).read_bytes()

    def read_control(self, uri, max_bytes=128 * 1024**2):
        self.fresh_reads.append(uri)
        if uri not in self.objects:
            raise FileNotFoundError(uri)
        return self.objects[uri]

    def read_bytes(self, uri, max_bytes=128 * 1024**2):
        if uri not in self.cache:
            self.cache[uri] = self.objects[uri]
        return self.cache[uri]


class PublicationPreflightTests(unittest.TestCase):
    def roots(self, root):
        return [str(root / "primary"), str(root / "mirror")]

    def read_report(self, local):
        return json.loads((local / "publication_preflight.json").read_text())

    def test_cached_A_cannot_hide_same_or_different_length_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            storage = CachedStorage()
            roots = ["obs://test/primary", "obs://test/mirror"]
            report = check_publication_storage(storage, local, roots)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(self.read_report(local), report)
            self.assertEqual(
                report["payloads"]["A"]["bytes"], report["payloads"]["B"]["bytes"]
            )
            self.assertNotEqual(
                report["payloads"]["A"]["sha256"], report["payloads"]["B"]["sha256"]
            )
            self.assertNotEqual(
                report["payloads"]["B"]["bytes"], report["payloads"]["C"]["bytes"]
            )
            self.assertEqual(len(storage.copies), 6)
            for result in report["results"]:
                self.assertEqual(result["status"], "passed")
                self.assertEqual(len(result["checks"]), 5)
                uri = result["path"]
                self.assertEqual(json.loads(storage.read_bytes(uri))["value"], "A" * 64)
                self.assertEqual(
                    json.loads(storage.read_control(uri))["value"], "C" * 129
                )
                self.assertIn("/.publication-preflight/", uri)

    def test_real_local_probes_are_retained_without_overwriting_run_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dest in self.roots(root):
                Path(dest).mkdir()
                (Path(dest) / "publication_status.json").write_text("existing receipt")
            report = check_publication_storage(
                Storage("local", retries=1), root / "audit", self.roots(root)
            )
            for result in report["results"]:
                self.assertTrue(Path(result["path"]).is_file())
                self.assertEqual(
                    (Path(result["root"]) / "publication_status.json").read_text(),
                    "existing receipt",
                )
            self.assertEqual(report["status"], "passed")

    def test_corrupt_write_fails_and_second_destination_is_still_checked(self):
        class Corrupt(CachedStorage):
            def copy(self, source, destination):
                super().copy(source, destination)
                if "/primary/" in destination and Path(source).stem == "B":
                    self.objects[destination] = b"corrupted remotely"

        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            with self.assertRaisesRegex(OSError, "read_B bytes differ"):
                check_publication_storage(
                    Corrupt(), local, ["obs://test/primary", "obs://test/mirror"]
                )
            report = self.read_report(local)
            self.assertEqual(
                [r["status"] for r in report["results"]], ["failed", "passed"]
            )
            failed = report["results"][0]
            self.assertEqual(failed["error"]["operation"], "read_B")
            self.assertNotEqual(
                failed["checks"][-1]["expected"], failed["checks"][-1]["actual"]
            )

    def test_capability_failure_is_not_accepted_as_missing_and_mirror_runs(self):
        class Unsupported(CachedStorage):
            def read_control(self, uri, **kwargs):
                if "/primary/" in uri:
                    raise RuntimeError("MoX cache policy cannot be verified")
                return super().read_control(uri, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            storage = Unsupported()
            with self.assertRaisesRegex(RuntimeError, "cache policy"):
                check_publication_storage(
                    storage, local, ["obs://test/primary", "obs://test/mirror"]
                )
            report = self.read_report(local)
            self.assertEqual(report["results"][0]["error"]["operation"], "missing_read")
            self.assertEqual(report["results"][1]["status"], "passed")
            self.assertFalse(any("/primary/" in uri for uri in storage.copies))

    def test_stale_control_read_fails_at_same_length_overwrite(self):
        class StillCached(CachedStorage):
            def read_control(self, uri, **kwargs):
                if uri not in self.objects:
                    raise FileNotFoundError(uri)
                return self.read_bytes(uri, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError, "read_B bytes differ"):
                check_publication_storage(
                    StillCached(), directory, ["obs://test/a", "obs://test/b"]
                )
            report = self.read_report(Path(directory))
            self.assertEqual(
                [r["error"]["operation"] for r in report["results"]],
                ["read_B", "read_B"],
            )

    def test_permission_or_transport_errors_do_not_count_as_missing(self):
        for error in (
            PermissionError("403 Forbidden"),
            OSError("connection reset"),
            ValueError("invalid endpoint"),
        ):
            with (
                self.subTest(error=type(error).__name__),
                tempfile.TemporaryDirectory() as directory,
            ):

                class Unreadable(CachedStorage):
                    def read_control(self, uri, **kwargs):
                        raise error

                local, storage = Path(directory), Unreadable()
                with self.assertRaises(
                    type(error) if not isinstance(error, OSError) else OSError
                ):
                    check_publication_storage(
                        storage, local, ["obs://test/primary", "obs://test/mirror"]
                    )
                self.assertEqual(storage.copies, [])
                self.assertEqual(
                    [r["status"] for r in self.read_report(local)["results"]],
                    ["failed", "failed"],
                )

    def test_explicit_remote_404_is_accepted(self):
        class RemoteMissing(CachedStorage):
            def read_control(self, uri, **kwargs):
                try:
                    return super().read_control(uri, **kwargs)
                except FileNotFoundError:
                    raise OSError("OBS status=404, code=NoSuchKey") from None

        with tempfile.TemporaryDirectory() as directory:
            report = check_publication_storage(
                RemoteMissing(), directory, ["obs://test/a", "obs://test/b"]
            )
            self.assertEqual(report["status"], "passed")

    def test_existing_probe_is_never_overwritten(self):
        class AlreadyExists(CachedStorage):
            def read_control(self, uri, **kwargs):
                return b"preexisting object"

        with tempfile.TemporaryDirectory() as directory:
            storage = AlreadyExists()
            with self.assertRaisesRegex(OSError, "refusing to overwrite"):
                check_publication_storage(
                    storage, directory, ["obs://test/a", "obs://test/b"]
                )
            self.assertEqual(storage.copies, [])

    def test_two_independent_roots_are_required_before_creating_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "unused"
            for roots in (
                ["obs://test/a"],
                ["obs://test/a", "obs://test/a/"],
                ["", "obs://test/a"],
            ):
                with (
                    self.subTest(roots=roots),
                    self.assertRaisesRegex(ValueError, "two distinct"),
                ):
                    check_publication_storage(CachedStorage(), local, roots)
                self.assertFalse(local.exists())

    def test_cli_from_arbitrary_directory_reports_success(self):
        script = (
            Path(__file__).resolve().parents[1] / "scripts/check_publication_storage.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--backend",
                    "local",
                    "--local",
                    str(root / "audit"),
                    "--root",
                    str(root / "a"),
                    "--root",
                    str(root / "b"),
                ],
                cwd=root,
                text=True,
                capture_output=True,
                check=True,
            )
            report = json.loads(result.stdout)
            self.assertEqual(report["event"], "publication_preflight")
            self.assertEqual(report["status"], "passed")

    @unittest.skipUnless(BASH, "Bash is required for launcher routing")
    def test_baseline_keepalive_preflight_precedes_model_and_failure_blocks_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cluster = root / "scripts/cluster"
            cluster.mkdir(parents=True)
            script = cluster / "train_baseline.sh"
            shutil.copyfile(ROOT / "scripts/cluster/train_baseline.sh", script)
            shim = root / "fake-python"
            shim.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
if [[ "$1" == - ]]; then cat >/dev/null; exit 0; fi
command="$1"; shift
case "${command##*/}" in
  check_topology.py|publish_run.py) exit 0 ;;
  run_cpu_job.py)
    devices=""
    while [[ "$1" != -- ]]; do
      if [[ "$1" == --devices ]]; then devices="$2"; shift; fi
      shift
    done
    shift
    printf 'keepalive|%s|%s\\n' "$devices" "${2##*/}" >> "$TEST_EVENTS"
    "$@"
    ;;
  prepare_dependencies.py) printf 'dependencies\\n' >> "$TEST_EVENTS" ;;
  check_publication_storage.py)
    printf 'preflight' >> "$TEST_EVENTS"
    printf '|%s' "$@" >> "$TEST_EVENTS"
    printf '\\n' >> "$TEST_EVENTS"
    if [[ "$FAIL_PREFLIGHT" == 1 ]]; then exit 9; fi
    ;;
  launch_distributed.py) printf 'model\\n' >> "$TEST_EVENTS" ;;
  *) printf 'Unexpected fake Python command: %s\\n' "$command" >&2; exit 88 ;;
esac
""",
                encoding="utf-8",
            )
            shim.chmod(0o755)
            for fail in ("0", "1"):
                with self.subTest(preflight_failure=fail):
                    events = root / ("events-" + fail + ".txt")
                    env = dict(
                        os.environ,
                        PYTHON_BIN=shim.as_posix(),
                        TEST_EVENTS=events.as_posix(),
                        FAIL_PREFLIGHT=fail,
                        HOLD_NPU_MEMORY="1",
                        OUTPUT_URL="obs://platform/output",
                        OWNER_ROOT="obs://owner/personal",
                        RUN_NAME="preflight_test",
                        FVTR_RUN_DIR=(root / ("run-" + fail)).as_posix(),
                        FVTR_DEPS=(root / "deps").as_posix(),
                        NNODES="3",
                        NPROC_PER_NODE="8",
                        NODE_RANK="1",
                        MASTER_ADDR="127.0.0.1",
                        RESUME="0",
                        DEPS_REFRESH="0",
                        TASK_MODE="train",
                    )
                    for key in ("EXPERIMENT_URL", "DEPS_MIRROR_URL"):
                        env.pop(key, None)
                    result = subprocess.run(
                        [BASH, script.as_posix()],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode,
                        9 if fail == "1" else 0,
                        result.stdout + result.stderr,
                    )
                    rows = events.read_text().splitlines()
                    self.assertEqual(
                        rows[:3],
                        [
                            "keepalive|8|prepare_dependencies.py",
                            "dependencies",
                            "keepalive|8|check_publication_storage.py",
                        ],
                    )
                    preflight = rows[3].split("|")
                    self.assertEqual(preflight[0], "preflight")
                    roots = [
                        preflight[index + 1]
                        for index, value in enumerate(preflight)
                        if value == "--root"
                    ]
                    self.assertEqual(
                        roots,
                        [
                            "obs://platform/output/fvtr_omega/preflight_test/launcher/node1",
                            "obs://owner/personal/fvtr_omega/runs/preflight_test/launcher/node1",
                        ],
                    )
                    self.assertEqual(rows[4:], [] if fail == "1" else ["model"])


if __name__ == "__main__":
    unittest.main()
