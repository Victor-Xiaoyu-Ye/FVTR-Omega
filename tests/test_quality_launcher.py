"""Run the real v16 shell state machine with isolated CPU recording substitutes."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest
import test_measurement_launcher as fixture
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage

ROOT = Path(__file__).resolve().parents[1]

EXTRA = """
with open(os.environ["TEST_EXTRA"], "a", encoding="utf-8") as f:
    f.write(json.dumps(dict(name=name, args=sys.argv[1:], env={k: os.getenv(k) for k in
        ("RUN_NAME", "SOURCE_SHA256", "QUALITY_PARENT_SHA256", "MULTIFRAME_CONFIG_TEMPLATE",
         "MULTIFRAME_ANCHOR_LOCAL", "RESUME", "STOP_AFTER", "TASK_MODE")})) + "\\n")
if name == "quality_stage.py" and sys.argv[1] == "pin":
    out = Path(sys.argv[sys.argv.index("--output") + 1]); out.parent.mkdir(parents=True, exist_ok=True)
    value = sys.argv[sys.argv.index("--expected-sha256") + 1] if "--expected-sha256" in sys.argv else "a" * 64
    out.write_text(json.dumps(dict(sha256=value)))
if name == "check_longrun_gate.py" and os.getenv("TEST_FAIL_GATE") == "1":
    raise SystemExit(37)
"""


def launch(tmp_path, *, success=True, **overrides):
    case = fixture.MeasurementLauncherTest()
    case.prepare(tmp_path)
    for name in ("train_quality_v16.sh", "measure_quality_v16.sh"):
        shutil.copyfile(
            ROOT / "scripts/cluster" / name, tmp_path / "scripts/cluster" / name
        )
    for name in (
        "quality_stage.py",
        "check_run_completion.py",
        "check_longrun_gate.py",
        "check_longrun_approval.py",
        "check_run_start.py",
        "prepare_full_model_source.py",
        "prepare_multiframe_inputs.py",
    ):
        (tmp_path / "scripts" / name).write_text(fixture.STUB + EXTRA)
    # Existing real baseline router remains, including its CPU supervisor and EXIT trap.
    for name in ("launch_distributed.py", "prepare_inference_checkpoint.py"):
        (tmp_path / "scripts" / name).write_text(fixture.STUB + EXTRA)
    env = case.environment(
        tmp_path,
        CAMPAIGN_ID="unit",
        QUALITY_RUN_BASE=str(tmp_path / "runs"),
        FVTR_FOUR_INPUT=str(tmp_path / "four"),
        EIGHT_INPUT_CACHE=str(tmp_path / "eight"),
        TEST_EXTRA=str(tmp_path / "extra.jsonl"),
        **overrides,
    )
    result = subprocess.run(
        [fixture.BASH, str(tmp_path / "scripts/cluster/train_quality_v16.sh")],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return [
        json.loads(line) for line in (tmp_path / "extra.jsonl").read_text().splitlines()
    ]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_one_allocation_three_phases_pins_resume_gates_and_both_measurements(tmp_path):
    events = launch(tmp_path)
    train = [
        e
        for e in events
        if e["name"] == "launch_distributed.py"
        and any(a.endswith("train.py") for a in e["args"])
    ]
    assert [e["env"]["RUN_NAME"] for e in train] == [
        f"scannetpp_quality_v16_{p}_unit"
        for p in ("warm4", "warm4", "joint4", "joint4", "joint8", "joint8")
    ]
    assert [e["env"]["RESUME"] for e in train] == ["0", "1"] * 3
    assert [e["env"]["STOP_AFTER"] for e in train] == ["64", "0"] * 3
    gates = [e for e in events if e["name"] == "check_longrun_gate.py"]
    assert [e["args"][e["args"].index("--step") + 1] for e in gates] == [
        "64",
        "200",
        "64",
        "1800",
        "64",
        "2000",
    ]
    for e in train:
        assert e["env"]["SOURCE_SHA256"] == e["env"]["QUALITY_PARENT_SHA256"]
    measured = [e for e in events if e["name"] == "prepare_inference_checkpoint.py"]
    assert len(measured) == 2
    for e in measured:
        assert "unused_for_inference" not in e["args"]
        assert "--pointer" in e["args"] and "final" in e["args"]
    eight = [
        e
        for e in events
        if e["name"] == "prepare_multiframe_inputs.py"
        and "joint8" in e["env"]["RUN_NAME"]
    ]
    assert eight and all("--anchor-local" in e["args"] for e in eight)


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_gate_failure_stops_before_next_phase(tmp_path):
    events = launch(tmp_path, success=False, TEST_FAIL_GATE="1")
    assert not any("joint4" in (e["env"]["RUN_NAME"] or "") for e in events)
    assert not any(e["name"] == "check_run_completion.py" for e in events)


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_eight_data_preparation_needs_no_future_parent_checkpoint(tmp_path):
    events = launch(tmp_path, TASK_MODE="prepare", START_PHASE="joint8")
    assert [e["name"] for e in events] == ["prepare_multiframe_inputs.py"]
    assert "--anchor-local" in events[0]["args"]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_resume_joint4_uses_existing_gate_then_fresh_joint8(tmp_path):
    events = launch(
        tmp_path,
        START_PHASE="joint4",
        START_STAGE="train",
        RESUME="1",
        AUTO_MEASURE="0",
    )
    train = [
        e
        for e in events
        if e["name"] == "launch_distributed.py"
        and any(a.endswith("train.py") for a in e["args"])
    ]
    assert [e["env"]["RESUME"] for e in train] == ["1", "0", "1"]
    assert [e["env"]["STOP_AFTER"] for e in train] == ["0", "64", "0"]
    assert events.index(
        next(e for e in events if e["name"] == "check_longrun_approval.py")
    ) < events.index(train[0])


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_measure_retry_does_not_retrain_or_republish_completed_joint4(tmp_path):
    events = launch(
        tmp_path,
        START_PHASE="joint4",
        START_STAGE="measure",
        MEASURE_ATTEMPT_ID="retry01",
        NNODES="3",
        NODE_RANK="1",
    )
    train = [
        e
        for e in events
        if e["name"] == "launch_distributed.py"
        and any(a.endswith("train.py") for a in e["args"])
    ]
    assert [e["env"]["RUN_NAME"] for e in train] == [
        "scannetpp_quality_v16_joint8_unit"
    ] * 2
    assert not any(
        e["name"] == "quality_stage.py"
        and e["args"][0] == "review"
        and e["env"]["RUN_NAME"] == "scannetpp_quality_v16_joint4_unit"
        for e in events
    )
    assert any(
        e["name"] == "quality_stage.py" and e["args"][0] == "reviewed-parent"
        for e in events
    )
    measured = [e for e in events if e["name"] == "prepare_inference_checkpoint.py"]
    assert [e["env"]["RUN_NAME"] for e in measured] == [
        "measure_quality_v16_joint4_retry01",
        "measure_quality_v16_joint8_retry01",
    ]


def test_stage_pointer_mirrors_must_agree_missing_new_allocation_mirror_allowed(
    tmp_path,
):
    spec = importlib.util.spec_from_file_location(
        "quality_stage_helper", ROOT / "scripts/quality_stage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        step=200,
        sha256="a" * 64,
        bytes=123,
        path="checkpoints/step_00000200_full.pt",
        contract_sha256="b" * 64,
    )
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    storage = Storage("local")
    atomic_json(Path(roots[0]) / "final.json", pointer)
    assert module.pin_parent(storage, roots, expected_step=200) == pointer
    with pytest.raises(ValueError, match="No completed review"):
        module.reviewed_parent(storage, roots, 200)
    marker = dict(status="complete", step=200, checkpoint_sha256=pointer["sha256"])
    atomic_json(Path(roots[0]) / "review/complete.json", marker)
    assert module.reviewed_parent(storage, roots, 200) == pointer
    atomic_json(
        Path(roots[0]) / "review/complete.json",
        dict(marker, checkpoint_sha256="c" * 64),
    )
    with pytest.raises(ValueError, match="No completed review"):
        module.reviewed_parent(storage, roots, 200)
    with pytest.raises(FileNotFoundError):
        module.pin_parent(storage, roots, require_all=True)
    atomic_json(Path(roots[1]) / "final.json", dict(pointer, sha256="c" * 64))
    with pytest.raises(ValueError, match="disagree"):
        module.pin_parent(storage, roots)
    with pytest.raises(ValueError, match="completed"):
        module.pin_parent(storage, roots[:1], expected_step=1800)


def test_report_completion_is_published_after_payloads_and_failures_reach_peers(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "quality_review_helper", ROOT / "scripts/quality_stage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        step=200,
        sha256="a" * 64,
        bytes=123,
        path="checkpoints/final.pt",
        contract_sha256="b" * 64,
    )
    for root in roots:
        atomic_json(Path(root) / "final.json", pointer)
    storage = Storage("local")
    copied = []
    original = storage.copy

    def record(source, destination):
        copied.append(destination)
        return original(source, destination)

    def build(storage, roots, output, **kwargs):
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / "report.html").write_text("<h1>fixture</h1>", encoding="utf-8")
        atomic_json(Path(output) / "summary.json", {"status": "fixture"})

    monkeypatch.setattr(storage, "copy", record)
    monkeypatch.setattr(module, "build_report", build)
    result = module.review(storage, roots, tmp_path / "report", 0, 1)
    assert [Path(p) for p in copied[-2:]] == [
        Path(r) / "review/complete.json" for r in roots
    ]
    assert module.review(storage, roots, tmp_path / "unused", 1, 1) == result

    def fail(*args, **kwargs):
        raise ValueError("report failure")

    monkeypatch.setattr(module, "build_report", fail)
    with pytest.raises(ValueError, match="report failure"):
        module.review(storage, roots, tmp_path / "failed", 0, 1, attempt="new")
    with pytest.raises(RuntimeError, match="report failure"):
        module.review(storage, roots, tmp_path / "peer", 1, 1, attempt="new")
