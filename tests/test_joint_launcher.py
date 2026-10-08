"""Exercise shell stage routing with fake commands; never launch model processes."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


@unittest.skipUnless(BASH, "Bash is required for launcher routing")
class LauncherTest(unittest.TestCase):
    def test_each_invocation_runs_only_its_selected_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cluster = root / "scripts/cluster"
            cluster.mkdir(parents=True)
            shutil.copyfile(
                ROOT / "scripts/cluster/train_joint_v9.sh",
                cluster / "train_joint_v9.sh",
            )
            (cluster / "train_baseline.sh").write_text(
                'echo "train:${RESUME}:${STOP_AFTER}" >> "${TEST_EVENTS}"\n',
                encoding="utf-8",
            )
            (root / "scripts/run_cpu_job.py").write_text(
                'echo gate >> "${TEST_EVENTS}"\n', encoding="utf-8"
            )
            (root / "scripts/check_longrun_approval.py").write_text(
                'echo approved >> "${TEST_EVENTS}"\n', encoding="utf-8"
            )
            for stage, resume, expected in (
                (None, "0", ["train:0:64", "gate"]),
                ("pilot", "1", ["train:1:64", "gate"]),
                ("soak", "0", ["train:1:1000", "gate"]),
                ("train", "0", ["approved", "train:1:0"]),
            ):
                events = root / f"{stage}.txt"
                env = dict(
                    os.environ,
                    PYTHON_BIN="/usr/bin/bash",
                    CAMPAIGN_ID="test",
                    OUTPUT_URL="/tmp/output",
                    TEST_EVENTS=events.as_posix(),
                    NNODES="1",
                    NPROC_PER_NODE="1",
                    RESUME=resume,
                )
                env.pop("START_STAGE", None)
                if stage:
                    env["START_STAGE"] = stage
                result = subprocess.run(
                    [BASH, (cluster / "train_joint_v9.sh").as_posix()],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(events.read_text().splitlines(), expected)


if __name__ == "__main__":
    unittest.main()
