"""Run the real suite shell with isolated model and CPU-supervisor stand-ins."""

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


@unittest.skipUnless(BASH, "Bash is required")
class AccelerationSuiteTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cluster = self.root / "scripts/cluster"
        cluster.mkdir(parents=True)
        self.script = cluster / "train_acceleration_suite.sh"
        shutil.copyfile(
            ROOT / "scripts/cluster/train_acceleration_suite.sh", self.script
        )
        self.events = self.root / "events.txt"
        for name in ("train_joint_v9.sh", "train_token_control.sh"):
            (cluster / name).write_text(
                'printf "train|%s|%s|%s|%s|%s|%s|%s|%s\n" '
                '"$CONTROL" "$RUN_NAME" "$CAMPAIGN_ID" "$START_STAGE" "$RESUME" '
                '"$AUTO_CONTINUE" "$FVTR_RUN_DIR" "$NNODES:$NPROC_PER_NODE" >> "$TEST_EVENTS"\n'
                '[[ "${FAIL_TRAIN:-}" != "$CONTROL" ]] || exit 19\n',
                encoding="utf-8",
            )
        (self.root / "scripts/run_cpu_job.py").write_text(
            'while [[ "$1" != -- ]]; do\n'
            '  if [[ "$1" == --devices ]]; then devices="$2"; fi\n'
            "  shift 2\n"
            "done\nshift\n"
            'echo "keepalive|$devices" >> "$TEST_EVENTS"\n'
            '"$@"\n',
            encoding="utf-8",
        )
        (self.root / "scripts/check_run_completion.py").write_text(
            "roots=()\n"
            "while (( $# )); do\n"
            '  case "$1" in\n'
            '    --root) roots+=("$2");;\n'
            '    --world) world="$2";;\n'
            '    --nodes) nodes="$2";;\n'
            '    --node-rank) rank="$2";;\n'
            '    --exchange-root) exchange="$2";;\n'
            "  esac\n  shift 2\ndone\n"
            'printf "complete|%s|%s|%s|%s|%s|%s\n" "${roots[0]}" "${roots[1]}" '
            '"$world" "$nodes" "$rank" "$exchange" >> "$TEST_EVENTS"\n'
            '[[ "${FAIL_COMPLETE:-0}" == 0 ]] || exit 23\n',
            encoding="utf-8",
        )

    def run_suite(self, **changes):
        env = dict(os.environ)
        for key in (
            "SUITE_ID",
            "SUITE_START_MODEL",
            "SUITE_START_STAGE",
            "SUITE_RESUME",
            "NODE_RANK",
            "VC_TASK_INDEX",
            "OUTPUT_URL",
            "FAIL_TRAIN",
            "FAIL_COMPLETE",
        ):
            env.pop(key, None)
        env.update(
            SUITE_ID="suite_test",
            SUITE_RUN_BASE="/cache/test-runs",
            OUTPUT_URL="/output",
            OWNER_ROOT="obs://test/owner",
            NNODES="3",
            NPROC_PER_NODE="8",
            NODE_RANK="1",
            PYTHON_BIN="/usr/bin/bash",
            TEST_EVENTS=self.events.as_posix(),
            # Stale inherited single-run variables must not leak across models.
            RUN_NAME="old_run",
            FVTR_RUN_DIR="/old/path",
            RESUME="1",
            START_STAGE="train",
        )
        env.update(changes)
        return subprocess.run(
            [BASH, self.script.as_posix()],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )

    def records(self):
        return [line.split("|") for line in self.events.read_text().splitlines()]

    def test_default_four_models_are_sequential_and_isolated(self):
        result = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.records()
        self.assertEqual(
            [row[0] for row in rows], ["train", "keepalive", "complete"] * 4
        )
        for index, member in enumerate(
            ("joint", "fastvit_s4", "dino_pool4", "dino_native")
        ):
            train, hold, complete = rows[index * 3 : index * 3 + 3]
            run = (
                "dl3dv_joint_v9_suite_test"
                if member == "joint"
                else f"dl3dv_control_{member}_suite_test"
            )
            self.assertEqual(
                train,
                [
                    "train",
                    member,
                    run,
                    f"suite_test_{member}",
                    "pilot",
                    "0",
                    "1",
                    f"/cache/test-runs/{run}",
                    "3:8",
                ],
            )
            self.assertEqual(hold, ["keepalive", "8"])
            self.assertEqual(
                complete[1:6],
                [
                    f"/output/fvtr_omega/{run}",
                    f"obs://test/owner/fvtr_omega/runs/{run}",
                    "24",
                    "3",
                    "1",
                ],
            )
            self.assertIn(f"/{run}/launcher/suite/suite_test/completion", complete[6])

    def test_explicit_resume_applies_only_to_selected_first_model(self):
        result = self.run_suite(
            SUITE_START_MODEL="dino_pool4",
            SUITE_START_STAGE="soak",
            SUITE_RESUME="1",
            NNODES="2",
            NPROC_PER_NODE="4",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.records()
        self.assertEqual(rows[0][1], "dino_pool4")
        self.assertEqual(rows[0][4:7], ["soak", "1", "1"])
        self.assertEqual(rows[3][1], "dino_native")
        self.assertEqual(rows[3][4:7], ["pilot", "0", "1"])
        self.assertEqual(rows[2][3:6], ["8", "2", "1"])

    def test_verify_restart_does_not_train_completed_model(self):
        result = self.run_suite(
            SUITE_START_MODEL="dino_pool4", SUITE_START_STAGE="verify"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.records()
        self.assertEqual(
            [row[0] for row in rows],
            ["keepalive", "complete", "train", "keepalive", "complete"],
        )
        self.assertEqual(rows[2][1], "dino_native")

    def test_training_or_completion_failure_prevents_next_model(self):
        for env, expected_code, expected_events in (
            ({"FAIL_TRAIN": "joint"}, 19, ["train"]),
            ({"FAIL_COMPLETE": "1"}, 23, ["train", "keepalive", "complete"]),
        ):
            self.events.unlink(missing_ok=True)
            result = self.run_suite(**env)
            self.assertEqual(result.returncode, expected_code, result.stderr)
            self.assertEqual([row[0] for row in self.records()], expected_events)

    def test_invalid_settings_fail_before_any_model(self):
        for change in (
            {"SUITE_ID": "../bad"},
            {"SUITE_START_MODEL": "bad"},
            {"SUITE_START_STAGE": "bad"},
            {"SUITE_RESUME": "yes"},
            {"NODE_RANK": "3"},
            {"NNODES": "0"},
            {"OUTPUT_URL": ""},
        ):
            with self.subTest(change=change):
                result = self.run_suite(**change)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.events.exists())


if __name__ == "__main__":
    unittest.main()
