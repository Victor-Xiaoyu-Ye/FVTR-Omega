"""Run real measurement shell routing with isolated, recording Python stubs."""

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
TEMP_ROOT = (
    Path("D:/workspace/FVTR-Omega-assets/tmp/measurement-launcher")
    if os.name == "nt" and Path("D:/workspace").is_dir()
    else None
)

STUB = """import json, os, subprocess, sys
from pathlib import Path
name = Path(__file__).name
keys = ("TASK_MODE", "CONFIG", "RUN_NAME", "RESUME", "FVTR_CURRENT_OUTPUT",
        "FVTR_MIRROR_OUTPUT", "FVTR_EXPERIMENT", "MEASURE_SOURCE_ROOT")
with open(os.environ["TEST_EVENTS"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(dict(name=name, args=sys.argv[1:],
        environment={key: os.environ.get(key) for key in keys})) + "\\n")
if name == "run_cpu_job.py":
    result = subprocess.run(sys.argv[sys.argv.index("--") + 1:], check=False)
    raise SystemExit(result.returncode)
"""


@unittest.skipUnless(BASH, "Bash is required for measurement launcher routing")
class MeasurementLauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if TEMP_ROOT is not None:
            TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    def prepare(self, root):
        cluster = root / "scripts/cluster"
        cluster.mkdir(parents=True)
        for name in ("measure_reconstruction.sh", "train_baseline.sh"):
            shutil.copyfile(ROOT / "scripts/cluster" / name, cluster / name)
        for name in (
            "check_topology.py",
            "publish_run.py",
            "run_cpu_job.py",
            "prepare_dependencies.py",
            "check_publication_storage.py",
            "ensure_experiment.py",
            "prepare_inference_checkpoint.py",
            "launch_distributed.py",
        ):
            (root / "scripts" / name).write_text(STUB, encoding="utf-8")
        # The real EXIT trap writes its local receipt through this narrow stub.
        package = root / "src/fvtr/io"
        package.mkdir(parents=True)
        for directory in (package, package.parent):
            (directory / "__init__.py").write_text("", encoding="utf-8")
        (package / "artifacts.py").write_text(
            "import json\n"
            "def atomic_json(path, value):\n"
            "    path.parent.mkdir(parents=True, exist_ok=True)\n"
            "    path.write_text(json.dumps(value), encoding='utf-8')\n",
            encoding="utf-8",
        )
        return cluster / "measure_reconstruction.sh"

    def environment(self, root, **overrides):
        env = dict(os.environ)
        for key in tuple(env):
            if key.startswith(
                ("MEASURE_", "SOURCE_", "FVTR_", "EXPERIMENT_")
            ) or key in {
                "RUN_NAME",
                "TASK_MODE",
                "CONFIG",
                "NNODES",
                "NPROC_PER_NODE",
                "NODE_RANK",
                "MASTER_ADDR",
                "MASTER_PORT",
                "VC_TASK_INDEX",
                "VC_WORKER_NUM",
                "VC_WORKER_HOSTS",
                "NUM_NPUS",
                "DEPS_URL",
                "DEPS_MIRROR_URL",
                "DEPS_REFRESH",
                "HOLD_NPU_MEMORY",
            }:
                env.pop(key, None)
        env.update(
            PYTHON_BIN=Path(sys.executable).as_posix(),
            PYTHONPATH="",
            TEST_EVENTS=(root / "events.jsonl").as_posix(),
            OUTPUT_URL=(root / "outputs").as_posix(),
            OWNER_ROOT="obs://test-owner/personal",
            FVTR_DEPS=(root / "dependencies").as_posix(),
            FVTR_RUN_DIR=(root / "run").as_posix(),
            FVTR_EXPERIMENT=(root / "inputs").as_posix(),
            HOLD_NPU_MEMORY="1",
            VC_WORKER_NUM="3",
            VC_TASK_INDEX="1",
            VC_WORKER_HOSTS="192.0.2.10,192.0.2.11,192.0.2.12",
            RESUME="0",
        )
        env.update(overrides)
        return env

    def run_launcher(self, script, env, *, success=True):
        result = subprocess.run(
            [BASH, script.as_posix()],
            env=env,
            cwd=script.parents[2] / "src",
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        path = Path(env["TEST_EVENTS"])
        return (
            [json.loads(line) for line in path.read_text().splitlines()]
            if path.exists()
            else []
        )

    def named(self, events, name):
        return [row for row in events if row["name"] == name]

    def option(self, args, name):
        return args[args.index(name) + 1]

    def test_model_mapping_preparation_and_default_all_card_launch(self):
        configs = {
            "omega": "dl3dv_omega_measurement.yaml",
            "v8": "dl3dv_scene_v8.yaml",
            "v9": "dl3dv_joint_v9.yaml",
            "dino_native": "dl3dv_control_dino_native.yaml",
            "dino_pool4": "dl3dv_control_dino_pool4.yaml",
            "fastvit_s4": "dl3dv_control_fastvit_s4.yaml",
        }
        for model, config in configs.items():
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory(
                    prefix="measure route ", dir=TEMP_ROOT
                ) as directory,
            ):
                root = Path(directory)
                script = self.prepare(root)
                env = self.environment(root, MEASURE_MODEL=model)
                if model in ("v8", "v9", "fastvit_s4"):
                    env["SOURCE_RUN_NAME"] = "trained_source"
                events = self.run_launcher(script, env)
                launches = self.named(events, "launch_distributed.py")
                self.assertEqual(len(launches), 1)
                launch = launches[0]
                args = launch["args"]
                self.assertEqual(self.option(args, "--nnodes"), "3")
                self.assertEqual(self.option(args, "--nproc_per_node"), "8")
                self.assertEqual(self.option(args, "--node_rank"), "1")
                self.assertEqual(self.option(args, "--master_addr"), "192.0.2.10")
                self.assertTrue(
                    any(x.endswith("/scripts/measure_reconstruction.py") for x in args)
                )
                self.assertEqual(Path(self.option(args, "--config")).name, config)
                self.assertNotIn("--stop-after", args)
                self.assertEqual(launch["environment"]["TASK_MODE"], "measure")
                self.assertEqual(launch["environment"]["RESUME"], "0")
                self.assertEqual(
                    launch["environment"]["RUN_NAME"], f"measure_{model}_v1"
                )
                self.assertEqual(self.option(args, "--warmup"), "10")
                self.assertEqual(self.option(args, "--iterations"), "50")
                self.assertEqual(self.option(args, "--windows-per-protocol"), "3")
                self.assertEqual(
                    self.option(args, "--output-tasks"), "depth_camera_points"
                )

                inputs = self.named(events, "ensure_experiment.py")[0]["args"]
                roots = [
                    inputs[i + 1] for i, value in enumerate(inputs) if value == "--root"
                ]
                self.assertEqual(
                    roots,
                    [
                        "obs://test-owner/personal/fvtr_omega/dependencies/experiments/dl3dv_joint_v9",
                        env["OUTPUT_URL"] + "/fvtr_omega/inputs/dl3dv_joint_v9",
                    ],
                )
                self.assertEqual(
                    Path(self.option(inputs, "--recipe")).name,
                    "dl3dv_joint_v9_inputs.json",
                )
                self.assertIn("--build", inputs)
                self.assertIn(
                    f"/runs/measure_{model}_v1/launcher/",
                    self.option(inputs, "--status-root"),
                )
                cpu = self.named(events, "run_cpu_job.py")
                expected = 4 if model in ("v8", "v9", "fastvit_s4") else 3
                self.assertEqual(len(cpu), expected)
                probes = self.named(events, "check_publication_storage.py")
                self.assertEqual(len(probes), 1)
                self.assertLess(events.index(probes[0]), events.index(launch))
                self.assertTrue(
                    all(self.option(row["args"], "--devices") == "8" for row in cpu)
                )
                self.assertTrue(
                    all(events.index(row) < events.index(launch) for row in cpu)
                )

    def test_checkpoint_identity_options_and_timing_overrides_are_forwarded(self):
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            root = Path(directory)
            script = self.prepare(root)
            env = self.environment(
                root,
                MEASURE_MODEL="v8",
                SOURCE_RUN_NAME="dl3dv_scene_v8",
                RUN_NAME="measure_v8_best_review",
                SOURCE_POINTER="final",
                SOURCE_SHA256="a" * 64,
                MEASURE_SOURCE_MIRROR_ROOT="obs://mirror/trained",
                MEASURE_WARMUP="2",
                MEASURE_ITERATIONS="7",
                MEASURE_WINDOWS="1",
                MEASURE_CPU_THREADS="6",
                MEASURE_OUTPUT_TASKS="depth_camera",
                MEASURE_TIMING_ONLY="1",
                NNODES="1",
                NODE_RANK="0",
                NPROC_PER_NODE="2",
            )
            events = self.run_launcher(script, env)
            source = self.named(events, "prepare_inference_checkpoint.py")[0]["args"]
            self.assertEqual(
                self.option(source, "--root"),
                "obs://test-owner/personal/fvtr_omega/runs/dl3dv_scene_v8",
            )
            self.assertIn("obs://mirror/trained", source)
            self.assertEqual(self.option(source, "--pointer"), "final")
            self.assertEqual(self.option(source, "--expected-sha256"), "a" * 64)
            args = self.named(events, "launch_distributed.py")[0]["args"]
            self.assertEqual(
                self.option(args, "--source-receipt"), self.option(source, "--receipt")
            )
            self.assertEqual(self.option(args, "--nproc_per_node"), "2")
            self.assertEqual(self.option(args, "--nnodes"), "1")
            for flag, value in (
                ("--warmup", "2"),
                ("--iterations", "7"),
                ("--windows-per-protocol", "1"),
                ("--cpu-threads", "6"),
                ("--output-tasks", "depth_camera"),
            ):
                self.assertEqual(self.option(args, flag), value)
            self.assertIn("--timing-only", args)

    def test_wrapper_rejects_unknown_historic_names_missing_output_and_random_fastvit(
        self,
    ):
        cases = [
            {"MEASURE_MODEL": "unknown"},
            {"RUN_NAME": "dl3dv_scene_v8"},
            {"RUN_NAME": "dl3dv_joint_v9"},
            {"OUTPUT_URL": ""},
        ] + [{"MEASURE_MODEL": model} for model in ("v8", "v9", "fastvit_s4")]
        for case in cases:
            with (
                self.subTest(case=case),
                tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory,
            ):
                root = Path(directory)
                events = self.run_launcher(
                    self.prepare(root), self.environment(root, **case), success=False
                )
                self.assertFalse(events)

    def test_baseline_measure_rejects_resume_and_invalid_timing_mode(self):
        for overrides in ({"RESUME": "1"}, {"MEASURE_TIMING_ONLY": "2"}):
            with (
                self.subTest(overrides=overrides),
                tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory,
            ):
                root = Path(directory)
                wrapper = self.prepare(root)
                env = self.environment(
                    root, TASK_MODE="measure", CONFIG="unused.yaml", **overrides
                )
                events = self.run_launcher(
                    wrapper.with_name("train_baseline.sh"), env, success=False
                )
                self.assertFalse(self.named(events, "launch_distributed.py"))


if __name__ == "__main__":
    unittest.main()
