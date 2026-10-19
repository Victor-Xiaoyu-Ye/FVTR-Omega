"""Exercise shell stage routing with fake commands; never launch model processes."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


@unittest.skipUnless(BASH, "Bash is required for launcher routing")
class LauncherTest(unittest.TestCase):
    def prepare(self, root):
        cluster = root / "scripts/cluster"
        cluster.mkdir(parents=True)
        shutil.copyfile(
            ROOT / "scripts/cluster/train_joint_v9.sh",
            cluster / "train_joint_v9.sh",
        )
        (cluster / "train_baseline.sh").write_text(
            '[[ "$RUN_NAME" == joint_test && "$CAMPAIGN_ID" == test ]] || exit 33\n'
            'event="train:${RESUME}:${STOP_AFTER}"\n'
            'echo "$event" >> "$TEST_EVENTS"\n'
            'if [[ "${FAIL_EVENT:-}" == "$event" ]]; then exit 9; fi\n',
            encoding="utf-8",
        )
        (root / "scripts/run_cpu_job.py").write_text(
            'step=""; previous=""\n'
            'for arg in "$@"; do\n'
            '  if [[ "$previous" == --step ]]; then step="$arg"; fi\n'
            '  previous="$arg"\n'
            "done\n"
            'event="gate:${step}"\n'
            'echo "$event" >> "$TEST_EVENTS"\n'
            'if [[ "${FAIL_EVENT:-}" == "$event" ]]; then exit 9; fi\n',
            encoding="utf-8",
        )
        (root / "scripts/check_longrun_approval.py").write_text(
            'echo approved >> "$TEST_EVENTS"\n'
            'if [[ "${FAIL_EVENT:-}" == approved ]]; then exit 9; fi\n',
            encoding="utf-8",
        )
        return cluster / "train_joint_v9.sh"

    def environment(self, events):
        env = dict(
            os.environ,
            PYTHON_BIN="/usr/bin/bash",
            CAMPAIGN_ID="test",
            RUN_NAME="joint_test",
            OUTPUT_URL="/tmp/output",
            TEST_EVENTS=events.as_posix(),
            NNODES="3",
            NPROC_PER_NODE="8",
            RESUME="0",
        )
        for name in ("START_STAGE", "AUTO_CONTINUE", "FAIL_EVENT", "FVTR_RUN_DIR"):
            env.pop(name, None)
        return env

    def run_launcher(self, script, env):
        return subprocess.run(
            [BASH, script.as_posix()],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_each_invocation_runs_only_its_selected_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = self.prepare(root)
            for stage, resume, expected in (
                (None, "0", ["train:0:64", "gate:64"]),
                ("pilot", "1", ["train:1:64", "gate:64"]),
                ("soak", "0", ["train:1:1000", "gate:1000"]),
                ("train", "0", ["approved", "train:1:0"]),
            ):
                with self.subTest(stage=stage):
                    events = root / f"{stage}.txt"
                    env = self.environment(events)
                    env["RESUME"] = resume
                    if stage:
                        env["START_STAGE"] = stage
                    result = self.run_launcher(script, env)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertEqual(events.read_text().splitlines(), expected)

    def test_automatic_continuation_preserves_order_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = self.prepare(root)
            for stage, resume, expected in (
                (
                    None,
                    "0",
                    [
                        "train:0:64",
                        "gate:64",
                        "train:1:1000",
                        "gate:1000",
                        "approved",
                        "train:1:0",
                    ],
                ),
                (
                    "pilot",
                    "1",
                    [
                        "train:1:64",
                        "gate:64",
                        "train:1:1000",
                        "gate:1000",
                        "approved",
                        "train:1:0",
                    ],
                ),
                ("soak", "0", ["train:1:1000", "gate:1000", "approved", "train:1:0"]),
                ("train", "0", ["approved", "train:1:0"]),
            ):
                with self.subTest(stage=stage):
                    events = root / f"auto-{stage}.txt"
                    env = self.environment(events)
                    env.update(AUTO_CONTINUE="1", RESUME=resume)
                    if stage:
                        env["START_STAGE"] = stage
                    result = self.run_launcher(script, env)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertEqual(events.read_text().splitlines(), expected)

    def test_automatic_continuation_stops_at_first_failure(self):
        sequence = [
            "train:0:64",
            "gate:64",
            "train:1:1000",
            "gate:1000",
            "approved",
            "train:1:0",
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = self.prepare(root)
            for index, failure in enumerate(sequence):
                with self.subTest(failure=failure):
                    events = root / f"failure-{index}.txt"
                    env = self.environment(events)
                    env.update(AUTO_CONTINUE="1", FAIL_EVENT=failure)
                    result = self.run_launcher(script, env)
                    self.assertEqual(
                        result.returncode, 9, result.stdout + result.stderr
                    )
                    self.assertEqual(
                        events.read_text().splitlines(), sequence[: index + 1]
                    )

    def test_rejects_invalid_auto_flag_or_stage_before_running(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = self.prepare(root)
            for key, value in (
                ("AUTO_CONTINUE", "true"),
                ("AUTO_CONTINUE", "2"),
                ("START_STAGE", "skip"),
            ):
                with self.subTest(key=key, value=value):
                    events = root / f"invalid-{value}.txt"
                    env = self.environment(events)
                    env.update(AUTO_CONTINUE="1")
                    env[key] = value
                    result = self.run_launcher(script, env)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(events.exists())


if __name__ == "__main__":
    unittest.main()
