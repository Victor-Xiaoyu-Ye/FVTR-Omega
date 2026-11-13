"""Execute the actual shell suite with recording stubs, including failure and restart."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_measurement_launcher import BASH, STUB, MeasurementLauncherTest

ROOT = Path(__file__).resolve().parents[1]
PAPER_STUB = (
    STUB
    + """
if name == "paper_suite.py":
    from fvtr.experiments.paper_v18 import PARENTS
    from paper_plan import launch_phases
    if sys.argv[1] == "plan":
        print("\\n".join(launch_phases(int(sys.argv[sys.argv.index("--seeds")+1]), sys.argv[sys.argv.index("--plan")+1])))
    if sys.argv[1] == "parent":
        phase=sys.argv[sys.argv.index("--phase")+1]
        print(" ".join(str(v) for v in PARENTS[phase.removeprefix("native_")]))
    if sys.argv[1] == "render":
        path=Path(sys.argv[sys.argv.index("--output")+1])
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("{}")
if name == "quality_stage.py":
    path=Path(sys.argv[sys.argv.index("--output")+1])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({"sha256":"a"*64}))
if name == "check_run_completion.py" and os.environ.get("TEST_FAIL_COMPLETION") == "1":
    raise SystemExit(74)
if name == "paper_suite.py" and sys.argv[1] == "collect" and os.environ.get("TEST_FAIL_COLLECTION") == "1":
    raise SystemExit(75)
if name == "paper_suite.py" and sys.argv[1] == "history" and os.environ.get("TEST_FAIL_HISTORY") == "1":
    raise SystemExit(76)
"""
)


def launch(tmp_path, **overrides):
    fixture = MeasurementLauncherTest()
    fixture.prepare(tmp_path)
    cluster = tmp_path / "scripts/cluster"
    for name in ("train_paper_v18.sh", "paper_v18_phase.sh"):
        shutil.copyfile(ROOT / "scripts/cluster" / name, cluster / name)
    shutil.copyfile(ROOT / "scripts/paper_plan.py", tmp_path / "scripts/paper_plan.py")
    for name in (
        "paper_suite.py",
        "quality_stage.py",
        "check_run_completion.py",
        "check_run_start.py",
        "check_longrun_gate.py",
        "check_longrun_approval.py",
        "wait_launch_ready.py",
    ):
        (tmp_path / "scripts" / name).write_text(PAPER_STUB, encoding="utf-8")
    # The plan stub imports only the genuine declarative phase matrix.
    target = tmp_path / "src/fvtr/experiments"
    shutil.copytree(
        ROOT / "src/fvtr/experiments",
        target,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    options = {
        "SUITE_ID": "unit",
        "PAPER_PLAN": "full",
        "PAPER_SEEDS": "1",
        "PAPER_RUN_BASE": (tmp_path / "runs").as_posix(),
        "PAPER_INPUT_CACHE": (tmp_path / "inputs").as_posix(),
    }
    options.update(overrides)
    env = fixture.environment(tmp_path, **options)
    result = subprocess.run(
        [BASH, str(cluster / "train_paper_v18.sh")],
        cwd=tmp_path / "src",
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    events = [
        json.loads(line) for line in Path(env["TEST_EVENTS"]).read_text().splitlines()
    ]
    return result, events


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("node", ["0", "1", "2"])
def test_followup_runs_only_two_single_seed_controls_then_all_native_measurements(
    tmp_path, node
):
    result, events = launch(
        tmp_path,
        PAPER_PLAN="controls_followup",
        PAPER_SEEDS="",
        NODE_RANK=node,
        MEASURE_ATTEMPT_ID="followup01",
        PAPER_ATTEMPT_ID="launch01",
        MEASURE_CPU_THREADS="12",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    assert len(launches) == 14
    assert [e["environment"]["TASK_MODE"] for e in launches] == [
        "train",
        "train",
        "train",
        "measure",
    ] * 2 + ["measure"] * 6
    names = [e["environment"]["RUN_NAME"] for e in launches]
    assert not any(
        "dino_native" in name or "3408" in name or "main16" in name for name in names
    )
    expected = [
        "control_dino_pool4_s3407",
        "control_fastvit_s4_s3407",
        "native_joint8",
        "native_joint4",
        "omega_1v",
        "omega_2v",
        "omega_4v",
        "omega_8v",
    ]
    measured = [
        e["environment"]["RUN_NAME"]
        for e in launches
        if e["environment"]["TASK_MODE"] == "measure"
    ]
    assert measured == [f"measure_paper_v18_{phase}_followup01" for phase in expected]
    for event in launches:
        if event["environment"]["TASK_MODE"] == "measure":
            assert event["args"][event["args"].index("--cpu-threads") + 1] == "4"
    history_index = next(
        i
        for i, e in enumerate(events)
        if e["name"] == "paper_suite.py" and e["args"][0] == "history"
    )
    assert history_index < events.index(launches[0])
    history_call = events[history_index]
    assert history_call["args"][history_call["args"].index("--node-rank") + 1] == node
    assert "--attempt-id" in history_call["args"]
    actual_train = [
        e for e in launches if any(s.endswith("scripts/train.py") for s in e["args"])
    ]
    assert [e["environment"]["RESUME"] for e in actual_train] == ["0", "1"] * 2
    assert all(e["environment"]["RUN_NAME"].endswith("_unit") for e in actual_train)
    collections = [
        e for e in events if e["name"] == "paper_suite.py" and e["args"][0] == "collect"
    ]
    assert len(collections) == 8


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize(
    "overrides,code",
    [
        ({"PAPER_SEEDS": "2"}, 1),
        ({"TEST_FAIL_HISTORY": "1"}, 76),
        ({"START_PHASE": "control_dino_native_s3407"}, 2),
        ({"NNODES": "2"}, 2),
    ],
)
def test_followup_invalid_or_unverified_history_never_starts_models(
    tmp_path, overrides, code
):
    result, events = launch(tmp_path, PAPER_PLAN="controls_followup", **overrides)
    assert result.returncode == code, result.stdout + result.stderr
    assert not any(e["name"] == "launch_distributed.py" for e in events)


@pytest.mark.skipif(not BASH, reason="Bash required")
def test_one_job_automatically_runs_each_control_pilot_resume_measure(tmp_path):
    result, events = launch(tmp_path, START_PHASE="control_dino_native_s3407")
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    assert (
        len(launches) == 3 * 4 + 2
    )  # capacity, pilot, resumed2000, measurement; Omega4/8
    modes = [e["environment"]["TASK_MODE"] for e in launches]
    assert modes == ["train", "train", "train", "measure"] * 3 + ["measure"] * 2
    for e in launches:
        assert e["args"][e["args"].index("--nnodes") + 1] == "3"
        assert e["args"][e["args"].index("--nproc_per_node") + 1] == "8"
    actual_train = [
        e for e in launches if any(s.endswith("scripts/train.py") for s in e["args"])
    ]
    assert [e["environment"]["RESUME"] for e in actual_train] == ["0", "1"] * 3
    guards = [e for e in events if e["name"] == "wait_launch_ready.py"]
    assert len(guards) == len(launches)
    for i, e in enumerate(events):
        if e["name"] == "launch_distributed.py":
            assert any(old["name"] == "wait_launch_ready.py" for old in events[:i])
    assert not any(e["name"] == "ensure_experiment.py" for e in events)
    collections = [
        e for e in events if e["name"] == "paper_suite.py" and e["args"][0] == "collect"
    ]
    assert len(collections) == 5  # Also required on the nonleader fixture node1.
    for e in collections:
        assert e["args"][e["args"].index("--node-rank") + 1] == "1"
        assert "--phase" in e["args"] and "--attempt-id" in e["args"]


@pytest.mark.skipif(not BASH, reason="Bash required")
def test_publication_failure_never_advances_to_next_phase(tmp_path):
    result, events = launch(tmp_path, START_PHASE="omega_4v", TEST_FAIL_COMPLETION="1")
    assert result.returncode != 0
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    assert len(launches) == 1
    assert "omega_4v" in launches[0]["environment"]["RUN_NAME"]


@pytest.mark.skipif(not BASH, reason="Bash required")
def test_measure_restart_does_not_retrain_completed_control(tmp_path):
    result, events = launch(
        tmp_path,
        START_PHASE="control_fastvit_s4_s3407",
        START_STAGE="measure",
        END_PHASE="control_fastvit_s4_s3407",
        MEASURE_ATTEMPT_ID="retry01",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    assert [e["environment"]["TASK_MODE"] for e in launches] == ["measure"]
    assert launches[0]["environment"]["RUN_NAME"].endswith("_retry01")
    assert launches[0]["environment"]["MEASURE_SOURCE_ROOT"].endswith("_unit")
    pin = next(e for e in events if e["name"] == "quality_stage.py")
    assert pin["args"][pin["args"].index("--expected-step") + 1] == "2000"


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("node", ["0", "1", "2"])
def test_completed_pool4_restart_only_trains_fastvit_and_reuses_both_arms(
    tmp_path, node
):
    result, events = launch(
        tmp_path,
        SUITE_ID="paper_20261111_02",
        PAPER_PLAN="controls_followup",
        PAPER_REUSE_POOL4="1",
        NODE_RANK=node,
        START_PHASE="control_fastvit_s4_s3407",
        START_STAGE="pilot",
        RESUME="0",
        MEASURE_ATTEMPT_ID="remaining01",
        PAPER_ATTEMPT_ID="remaining01",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    actual_train = [
        e for e in launches if any(s.endswith("scripts/train.py") for s in e["args"])
    ]
    assert len(actual_train) == 2
    assert all(
        "control_fastvit_s4_s3407" in e["environment"]["RUN_NAME"] for e in actual_train
    )
    assert [e["environment"]["RESUME"] for e in actual_train] == ["0", "1"]
    assert not any("dino_" in e["environment"]["RUN_NAME"] for e in launches)
    reports = [
        e
        for e in events
        if e["name"] == "paper_suite.py" and e["args"][0] in ("history", "collect")
    ]
    assert len(reports) == 8
    assert all("--reuse-pool4" in e["args"] for e in reports)


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize(
    "overrides",
    [
        {"SUITE_ID": "other"},
        {"START_PHASE": "control_dino_pool4_s3407"},
        {"PAPER_PLAN": "full"},
    ],
)
def test_pool4_history_cannot_overwrite_completed_or_unrelated_runs(
    tmp_path, overrides
):
    options = {
        "SUITE_ID": "paper_20261111_02",
        "PAPER_PLAN": "controls_followup",
        "PAPER_REUSE_POOL4": "1",
        "START_PHASE": "control_fastvit_s4_s3407",
    }
    options.update(overrides)
    result, events = launch(tmp_path, **options)
    assert result.returncode == 2
    assert not any(e["name"] == "launch_distributed.py" for e in events)


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("node", ["0", "1", "2"])
def test_collection_failure_blocks_next_phase_on_every_node(tmp_path, node):
    result, events = launch(
        tmp_path,
        START_PHASE="omega_4v",
        NODE_RANK=node,
        TEST_FAIL_COLLECTION="1",
    )
    assert result.returncode == 75, result.stdout + result.stderr
    launches = [e for e in events if e["name"] == "launch_distributed.py"]
    assert len(launches) == 1
    assert "omega_4v" in launches[0]["environment"]["RUN_NAME"]
