"""Keep fresh-base attribution controls aligned and isolated from historic runs."""

import copy
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = ("dino_native", "dino_pool4", "fastvit_s4")
BASH = shutil.which("bash")
if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


class ControlConfigTest(unittest.TestCase):
    def test_only_model_and_its_parameter_groups_differ(self):
        configs = {}
        for control in CONTROLS:
            config = yaml.safe_load(
                (ROOT / f"configs/dl3dv_control_{control}.yaml").read_text()
            )
            self.assertNotIn("initialization", config)
            self.assertEqual(config["train"]["sample_offset"], 0)
            self.assertEqual(config["train"]["steps"], 6000)
            self.assertEqual(config["train"]["warmup_steps"], 300)
            self.assertEqual(config["data"]["view_counts"], [2, 4, 8, 16])
            self.assertEqual(config["data"]["resolution"], [256, 448])
            self.assertEqual(config["model"]["scene_parallel_size"], 1)
            self.assertFalse(config["model"]["high_res_memory"])
            self.assertEqual(
                config["model"]["joint_finetune"], {"encoder_norm": "frozen_stats"}
            )
            self.assertFalse(config["model"]["freeze_encoder"])
            self.assertFalse(config["model"]["freeze_backend"])
            self.assertTrue(config["runtime"]["require_dual_write"])
            configs[control] = config

        baseline = configs["fastvit_s4"]
        shared = copy.deepcopy(baseline)
        del shared["model"]
        del shared["train"]["parameter_groups"]
        baseline_groups = {
            group["name"]: group for group in baseline["train"]["parameter_groups"]
        }
        for control, config in configs.items():
            comparison = copy.deepcopy(config)
            del comparison["model"]
            groups = comparison["train"].pop("parameter_groups")
            self.assertEqual(comparison, shared)
            actual = {group["name"]: group for group in groups}
            for name in ("aggregator", "camera", "depth"):
                self.assertEqual(actual[name], baseline_groups[name])
            self.assertEqual(actual["encoder"]["learning_rate"], 1e-6)
            if control != "fastvit_s4":
                self.assertEqual(
                    set(actual), {"encoder", "aggregator", "camera", "depth"}
                )
                self.assertEqual(actual["encoder"]["expected_parameters"], 303154176)
                self.assertEqual(config["model"]["name"], "omega_token_control")
                self.assertEqual(
                    config["model"]["encoder_checkpoint"],
                    config["model"]["omega_checkpoint"],
                )
                self.assertEqual(
                    config["model"]["pool_factor"], 1 if control == "dino_native" else 4
                )
            else:
                self.assertEqual(config["model"]["name"], "fastvithd_omega")
                self.assertEqual(
                    sum(group["expected_parameters"] for group in groups), 963735481
                )


@unittest.skipUnless(BASH, "Bash is required for launcher routing")
class ControlLauncherTest(unittest.TestCase):
    def prepare(self, root):
        cluster = root / "scripts/cluster"
        cluster.mkdir(parents=True)
        shutil.copyfile(
            ROOT / "scripts/cluster/train_token_control.sh",
            cluster / "train_token_control.sh",
        )
        (cluster / "train_baseline.sh").write_text(
            'printf "train:%s:%s:%s:%s:%s\\n" "$RESUME" "$STOP_AFTER" '
            '"$CONTROL" "$RUN_NAME" "${CONFIG##*/}" >> "$TEST_EVENTS"\n'
            'printf "inputs:%s:%s\\n" "${EXPERIMENT_URL##*/}" '
            '"${EXPERIMENT_RECIPE##*/}" >> "$TEST_EVENTS"\n'
            '[[ "$CAMPAIGN_ID" == control_test ]] || exit 33\n'
            'if [[ "${FAIL_EVENT:-}" == "train:${STOP_AFTER}" ]]; then exit 9; fi\n',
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
        return cluster / "train_token_control.sh"

    def environment(self, events, control):
        env = dict(
            os.environ,
            PYTHON_BIN="/usr/bin/bash",
            CAMPAIGN_ID="control_test",
            CONTROL=control,
            OUTPUT_URL="/tmp/output",
            TEST_EVENTS=events.as_posix(),
            NNODES="3",
            NPROC_PER_NODE="8",
            RESUME="0",
        )
        for name in (
            "RUN_NAME",
            "START_STAGE",
            "FVTR_RUN_DIR",
            "AUTO_CONTINUE",
            "FAIL_EVENT",
        ):
            env.pop(name, None)
        return env

    def run_launcher(self, script, env):
        return subprocess.run(
            [BASH, script.as_posix()],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    def test_each_control_runs_only_the_selected_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = self.prepare(root)
            for control in CONTROLS:
                for stage, resume, stop, before, after in (
                    (None, "0", 64, [], ["gate:64"]),
                    ("pilot", "1", 64, [], ["gate:64"]),
                    ("soak", "1", 1000, [], ["gate:1000"]),
                    ("train", "1", 0, ["approved"], []),
                ):
                    with self.subTest(control=control, stage=stage):
                        events = root / f"{control}-{stage}.txt"
                        env = self.environment(events, control)
                        if stage:
                            env["START_STAGE"] = stage
                        if stage == "pilot":
                            env["RESUME"] = "1"
                        result = self.run_launcher(script, env)
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )
                        expected = (
                            before
                            + [
                                (
                                    f"train:{resume}:{stop}:{control}:dl3dv_control_{control}_v1:"
                                    f"dl3dv_control_{control}.yaml"
                                ),
                                "inputs:dl3dv_joint_v9:dl3dv_joint_v9_inputs.json",
                            ]
                            + after
                        )
                        self.assertEqual(events.read_text().splitlines(), expected)

    def training_events(self, control, resume, stop):
        return [
            (
                f"train:{resume}:{stop}:{control}:dl3dv_control_{control}_v1:"
                f"dl3dv_control_{control}.yaml"
            ),
            "inputs:dl3dv_joint_v9:dl3dv_joint_v9_inputs.json",
        ]

    def test_all_controls_automatically_continue_from_requested_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = self.prepare(root)
            for control in CONTROLS:
                final = ["approved"] + self.training_events(control, "1", 0)
                soak = self.training_events(control, "1", 1000) + ["gate:1000"] + final
                for stage, resume, expected in (
                    (
                        None,
                        "0",
                        self.training_events(control, "0", 64) + ["gate:64"] + soak,
                    ),
                    (
                        "pilot",
                        "1",
                        self.training_events(control, "1", 64) + ["gate:64"] + soak,
                    ),
                    ("soak", "0", soak),
                    ("train", "0", final),
                ):
                    with self.subTest(control=control, stage=stage):
                        events = root / f"auto-{control}-{stage}.txt"
                        env = self.environment(events, control)
                        env.update(AUTO_CONTINUE="1", RESUME=resume)
                        if stage:
                            env["START_STAGE"] = stage
                        result = self.run_launcher(script, env)
                        self.assertEqual(
                            result.returncode, 0, result.stdout + result.stderr
                        )
                        self.assertEqual(events.read_text().splitlines(), expected)

    def test_auto_stops_on_training_gate_or_approval_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = self.prepare(root)
            for control in CONTROLS:
                chunks = [
                    ("train:64", self.training_events(control, "0", 64)),
                    ("gate:64", ["gate:64"]),
                    ("train:1000", self.training_events(control, "1", 1000)),
                    ("gate:1000", ["gate:1000"]),
                    ("approved", ["approved"]),
                    ("train:0", self.training_events(control, "1", 0)),
                ]
                expected = []
                for index, (failure, chunk) in enumerate(chunks):
                    expected += chunk
                    with self.subTest(control=control, failure=failure):
                        events = root / f"failure-{control}-{index}.txt"
                        env = self.environment(events, control)
                        env.update(AUTO_CONTINUE="1", FAIL_EVENT=failure)
                        result = self.run_launcher(script, env)
                        self.assertEqual(
                            result.returncode, 9, result.stdout + result.stderr
                        )
                        self.assertEqual(events.read_text().splitlines(), expected)

    def test_rejects_malformed_auto_flag_and_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = self.prepare(root)
            for key, value in (
                ("AUTO_CONTINUE", "true"),
                ("AUTO_CONTINUE", "2"),
                ("START_STAGE", "skip"),
            ):
                with self.subTest(key=key, value=value):
                    events = root / f"invalid-{value}.txt"
                    env = self.environment(events, "fastvit_s4")
                    env["AUTO_CONTINUE"] = "1"
                    env[key] = value
                    result = self.run_launcher(script, env)
                    self.assertEqual(result.returncode, 2)
                    self.assertFalse(events.exists())

    def test_rejects_unknown_model_and_historic_or_other_control_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = self.prepare(root)
            for control, run in (
                ("unknown", ""),
                ("fastvit_s4", "dl3dv_joint_v9"),
                ("fastvit_s4", "dl3dv_scene_v8"),
                ("fastvit_s4", "dl3dv_control_dino_native_v1"),
            ):
                with self.subTest(control=control, run=run):
                    events = root / "rejected.txt"
                    env = self.environment(events, control)
                    if run:
                        env["RUN_NAME"] = run
                    result = self.run_launcher(script, env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(events.exists())


if __name__ == "__main__":
    unittest.main()
