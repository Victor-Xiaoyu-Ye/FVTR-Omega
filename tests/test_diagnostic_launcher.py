"""The diagnostic entry supervises CPU reads and never launches training."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


@unittest.skipUnless(BASH, "Bash is required")
class DiagnosticLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cluster = self.root / "scripts/cluster"
        cluster.mkdir(parents=True)
        self.script = cluster / "diagnose_publication.sh"
        shutil.copyfile(ROOT / "scripts/cluster/diagnose_publication.sh", self.script)
        self.events = self.root / "events.json"
        (self.root / "scripts/run_cpu_job.py").write_text(
            "import json,os,sys\nfrom pathlib import Path\n"
            'Path(os.environ["TEST_EVENTS"]).write_text(json.dumps(sys.argv[1:]))\n',
            encoding="utf-8",
        )

    def run_launcher(self, **overrides):
        env = dict(os.environ)
        for key in (
            "NODE_RANK",
            "NNODES",
            "NPROC_PER_NODE",
            "SUITE_ID",
            "SOURCE_OUTPUT_ROOT",
        ):
            env.pop(key, None)
        env.update(
            PYTHON_BIN=Path(sys.executable).as_posix(),
            TEST_EVENTS=self.events.as_posix(),
            DIAGNOSTIC_BASE=(self.root / "diagnostics").as_posix(),
            SOURCE_OUTPUT_ROOT="obs://test-bucket/existing/output/fvtr_omega",
            SUITE_ID="accel_20261019_01",
            VC_TASK_INDEX="2",
            VC_WORKER_NUM="3",
        )
        env.update(overrides)
        return subprocess.run(
            [BASH, self.script.as_posix()],
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    def test_diagnostic_uses_all_card_supervisor_and_exact_source(self):
        result = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = json.loads(self.events.read_text())
        self.assertEqual(args[args.index("--devices") + 1], "8")
        self.assertIn("/node2/", args[args.index("--directory") + 1])
        command = args[args.index("--") + 1 :]
        self.assertTrue(command[1].endswith("/scripts/diagnose_publication.py"))
        self.assertEqual(
            command[command.index("--root") + 1],
            "obs://test-bucket/existing/output/fvtr_omega",
        )
        self.assertEqual(command[command.index("--suite-id") + 1], "accel_20261019_01")
        self.assertNotIn("train.py", " ".join(command))
        self.assertEqual(
            args.count("--root"), 1
        )  # Only collector input; no Publisher roots.

    def test_missing_source_invalid_suite_or_topology_never_starts_supervisor(self):
        for values in (
            {"SOURCE_OUTPUT_ROOT": ""},
            {"SUITE_ID": "../bad"},
            {"NODE_RANK": "3"},
            {"NPROC_PER_NODE": "0"},
        ):
            with self.subTest(values=values):
                result = self.run_launcher(**values)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.events.exists())


if __name__ == "__main__":
    unittest.main()
