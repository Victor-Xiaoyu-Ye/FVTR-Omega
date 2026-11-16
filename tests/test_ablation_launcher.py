"""Exercise real Bash routing and strict per-arm preflight validation on CPU."""

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from test_measurement_launcher import BASH, STUB, MeasurementLauncherTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ablation_stage import measurement_config, verify_preflight
from fvtr.training.longrun import validate_longrun
from fvtr.paper_eval.study import BASE_HASHES
from sp_gate_policy import (
    ADAM_POLICY, ANGLE_POLICY, ATOL, COMPARISON_POLICY, GATE_SCHEMA,
    GRADIENT_POLICY, RTOL,
)

ARMS = ("no_spatial_recovery", "no_query_context", "no_scene_context")
EXTRA_STUB = STUB + '''
def option(key):
    return sys.argv[sys.argv.index(key)+1]
if name == "prepare_ablation_v19.py":
    path = Path(option("--config-output"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    path.with_name("trusted4.yaml").write_text("{}")
if name == "ablation_stage.py" and sys.argv[1] == "measurement-config":
    path = Path(option("--output"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
if name == "quality_stage.py":
    path = Path(option("--output"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sha256":"a"*64}))
if name == "launch_distributed.py":
    target = next((Path(a).name for a in sys.argv if a.endswith(".py") and Path(a).name != name), "")
    if os.getenv("TEST_FAIL_TARGET") == target:
        raise SystemExit(73)
if os.getenv("TEST_FAIL_TARGET") == name:
    raise SystemExit(74)
'''


def launch(tmp_path, **overrides):
    fixture = MeasurementLauncherTest()
    fixture.prepare(tmp_path)
    cluster = tmp_path / "scripts/cluster"
    for name in ("train_ablation_v19.sh", "ablation_v19_phase.sh"):
        shutil.copyfile(ROOT / "scripts/cluster" / name, cluster / name)
    for name in (
        "prepare_ablation_v19.py", "ablation_stage.py", "check_main16_launch.py",
        "quality_stage.py", "check_run_completion.py", "check_run_start.py",
        "check_longrun_gate.py", "check_longrun_approval.py", "launch_distributed.py", "ablation_measurement.py",
        "check_paper_dependencies.py", "check_ablation_storage.py",
    ):
        (tmp_path / "scripts" / name).write_text(EXTRA_STUB, encoding="utf-8")
    options = dict(
        SUITE_ID="unit", ABLATION_ATTEMPT_ID="attempt01", NNODES="8", NPROC_PER_NODE="8",
        NODE_RANK="0", ABLATION_CACHE=(tmp_path / "cache").as_posix(),
        ABLATION_RUN_BASE=(tmp_path / "runs").as_posix(),
    )
    options.update(overrides)
    env = fixture.environment(tmp_path, **options)
    result = subprocess.run(
        [BASH, str(cluster / "train_ablation_v19.sh")], cwd=tmp_path / "src",
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    events_path = Path(env["TEST_EVENTS"])
    events = [json.loads(line) for line in events_path.read_text().splitlines()] if events_path.exists() else []
    return result, events


def selected(events, name):
    return [row for row in events if row["name"] == name]


def option(row, name):
    return row["args"][row["args"].index(name) + 1]


def launched_target(row):
    return next(Path(a).name for a in row["args"] if a.endswith(".py"))


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("node", [str(i) for i in range(8)])
def test_all_eight_nodes_run_three_arm_sp_capacity_pilot_longrun_measure(tmp_path, node):
    result, events = launch(tmp_path, NODE_RANK=node, ABLATION_PLAN="full")
    assert result.returncode == 0, result.stdout + result.stderr
    launches = selected(events, "launch_distributed.py")
    assert [launched_target(e) for e in launches] == [
        "check_scene_parallel.py", "check_training_capacity.py", "train.py", "train.py"
    ] * 3
    assert all(option(e, "--nnodes") == "8" and option(e, "--nproc_per_node") == "8" and option(e, "--node_rank") == node for e in launches)
    trained = [e for e in launches if launched_target(e) == "train.py"]
    assert [e["environment"]["RESUME"] for e in trained] == ["0", "1"] * 3
    assert [option(e, "--stop-after") for e in trained] == ["64", "0"] * 3
    assert [option(e, "--mode") for e in selected(events, "prepare_ablation_v19.py")] == list(ARMS)
    assert all(option(e, "--expected-step") == "4096" for e in selected(events, "quality_stage.py"))
    assert all(e["args"][0] == "pin" for e in selected(events, "quality_stage.py"))
    assert not selected(events, "ensure_experiment.py")
    assert not selected(events, "prepare_multiframe_inputs.py")
    assert not selected(events, "prepare_full_model_source.py")
    measured = selected(events, "ablation_measurement.py")
    assert [e["args"][0] for e in measured] == (["workers", "publish", "wait"] if node == "0" else ["wait"]) * 3
    assert not any(launched_target(e) == "measure_reconstruction.py" for e in launches)
    assert all("--pin" in e["args"] for e in measured)
    for e in selected(events, "run_cpu_job.py"):
        assert option(e, "--devices") == "8"
    # Explicit completion and promotion retain two independent destinations.
    for e in selected(events, "check_run_completion.py") + selected(events, "check_longrun_gate.py"):
        roots = [e["args"][i + 1] for i, key in enumerate(e["args"]) if key == "--root"]
        assert len(set(roots)) == 2
    assert len(selected(events, "check_run_completion.py")) == 3
    assert len(selected(events, "check_longrun_gate.py")) == 3
    assert len([e for e in selected(events, "ablation_stage.py") if e["args"][0] == "verify"]) == 3


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("node", ["0", "7"])
def test_scene_only_followup_never_repeats_completed_core_arms(tmp_path, node):
    result, events = launch(
        tmp_path, NODE_RANK=node, ABLATION_PLAN="full",
        START_PHASE="no_scene_context", END_PHASE="no_scene_context",
        START_STAGE="pilot", RESUME="0", SUITE_ID="scene_20261116_01",
        ABLATION_ATTEMPT_ID="scene_20261116_01",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert [option(e, "--mode") for e in selected(events, "prepare_ablation_v19.py")] == ["no_scene_context"]
    assert [launched_target(e) for e in selected(events, "launch_distributed.py")] == [
        "check_scene_parallel.py", "check_training_capacity.py", "train.py", "train.py"
    ]
    assert len(selected(events, "check_run_completion.py")) == 1
    assert not selected(events, "prepare_multiframe_inputs.py")


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("failure,expected", [
    ("check_ablation_storage.py", []),
    ("check_scene_parallel.py", ["check_scene_parallel.py"]),
    ("check_training_capacity.py", ["check_scene_parallel.py", "check_training_capacity.py"]),
    ("check_longrun_gate.py", ["check_scene_parallel.py", "check_training_capacity.py", "train.py"]),
    ("check_run_completion.py", ["check_scene_parallel.py", "check_training_capacity.py", "train.py", "train.py"]),
    ("ablation_measurement.py", ["check_scene_parallel.py", "check_training_capacity.py", "train.py", "train.py"]),
])
def test_failure_never_advances_to_unaccepted_stage_or_next_arm(tmp_path, failure, expected):
    result, events = launch(tmp_path, TEST_FAIL_TARGET=failure)
    assert result.returncode != 0
    assert [launched_target(e) for e in selected(events, "launch_distributed.py")] == expected
    assert len(selected(events, "prepare_ablation_v19.py")) == (0 if failure == "check_ablation_storage.py" else 1)


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("stage,resume,expected", [
    ("train", "1", ["train.py"]),
    ("measure", "0", []),
])
def test_restart_uses_same_arm_parent_and_run_but_fresh_launch_measure_identity(tmp_path, stage, resume, expected):
    result, events = launch(
        tmp_path, START_PHASE=ARMS[1], END_PHASE=ARMS[1], START_STAGE=stage,
        RESUME=resume, ABLATION_ATTEMPT_ID="retry02",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    launches = selected(events, "launch_distributed.py")
    assert [launched_target(e) for e in launches] == expected
    assert option(selected(events, "prepare_ablation_v19.py")[0], "--mode") == ARMS[1]
    measured = selected(events, "ablation_measurement.py")
    assert measured[-1]["environment"]["RUN_NAME"].endswith("unit_retry02")
    source = selected(events, "prepare_inference_checkpoint.py")[0]
    assert option(source, "--root").endswith("no_query_context_unit")
    if stage == "train":
        assert selected(events, "check_longrun_approval.py")
        assert launches[0]["environment"]["RUN_NAME"] == "scannetpp_ablation_v19_no_query_context_unit"
        assert selected(events, "check_ablation_storage.py")
    else:
        assert not selected(events, "check_ablation_storage.py")


@pytest.mark.skipif(not BASH, reason="Bash required")
@pytest.mark.parametrize("override", [
    {"NNODES": "3"}, {"NPROC_PER_NODE": "4"}, {"NODE_RANK": "8"},
    {"START_PHASE": "full"}, {"START_STAGE": "train", "RESUME": "0"},
    {"START_PHASE": ARMS[2], "END_PHASE": ARMS[0]},
])
def test_invalid_or_unapproved_selection_stops_before_gpu(tmp_path, override):
    result, events = launch(tmp_path, **override)
    assert result.returncode != 0
    assert not selected(events, "launch_distributed.py")


@pytest.mark.skipif(not BASH, reason="Bash required")
def test_default_core_and_inherited_preparation_flags_do_not_reaudit_or_add_third_arm(tmp_path):
    result, events = launch(
        tmp_path, SCANNET_PREPARE="1", SCANNET_MULTIFRAME_PREPARE="1", MVS_PREPARE="1",
        RECOVERY_PROBE_PREPARE="1", PAPER_BASE_CAPACITY="1", MEASURE_SCENE_PARALLEL_SIZE="1",
        FULL_INIT_SOURCE_ROOT="obs://wrong-parent/joint8", SOURCE_SHA256="wrong",
        EXPERIMENT_URL="obs://wrong-inputs", EXPERIMENT_RECIPE="wrong.json",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    prepared = selected(events, "prepare_ablation_v19.py")
    assert [option(e, "--mode") for e in prepared] == list(ARMS[:2])
    assert len(selected(events, "launch_distributed.py")) == 8
    assert not selected(events, "prepare_scannet_inputs.py")
    assert not selected(events, "prepare_multiframe_inputs.py")
    assert not selected(events, "prepare_mvs_inputs.py")
    assert not selected(events, "ensure_experiment.py")
    assert not selected(events, "prepare_full_model_source.py")
    assert len(selected(events, "check_paper_dependencies.py")) == 2


@pytest.mark.skipif(not BASH, reason="Bash required")
def test_shared_output_override_and_visibility_timeout_are_explicit(tmp_path):
    result, events = launch(tmp_path, END_PHASE=ARMS[0], FVTR_SHARED_OUTPUT_ROOT="obs://platform/job-output")
    assert result.returncode == 0, result.stdout + result.stderr
    visibility = selected(events, "check_ablation_storage.py")[0]
    assert option(visibility, "--root").startswith("obs://platform/job-output/fvtr_omega/")
    assert option(visibility, "--timeout") == "180"
    wrapped = next(e for e in selected(events, "run_cpu_job.py") if any(a.endswith("check_ablation_storage.py") for a in e["args"]))
    assert option(wrapped, "--max-runtime-seconds") == "360"
    prepared = selected(events, "prepare_ablation_v19.py")[0]
    assert events.index(visibility) < events.index(prepared)
    assert option(prepared, "--output-root") == "obs://platform/job-output"


def preflight_fixture(tmp_path, node=0):
    cfg = dict(
        model=dict(module_ablation=dict(version=1, mode=ARMS[0])),
        train=dict(seed=3417, steps=4096), data=dict(resolution=[1216, 1792], views=16),
        initialization=dict(expected_source_sha256="a" * 64),
        longrun=dict(version=1, local_keep_last=2, publication_timeout_seconds=300, max_device_memory_fraction=0.95),
    )
    source = dict(sha256="b" * 64, files=10, version=1)
    safety = validate_longrun(cfg["longrun"])
    cap = dict(
        status="passed", evidence="synthetic_shape_capacity_only", updates=3,
        identity=dict(model=cfg["model"], train=cfg["train"], resolution=cfg["data"]["resolution"],
                      content_resolution=None, views=16, world=64, memory_limit=0.95,
                      initialization_sha256="a" * 64, scientific_source=safety["scientific_source"], base_hashes=BASE_HASHES),
        base_hashes=BASE_HASHES, source_tree=source, no_state_reused=True, no_quality_claim=True,
        checkpoint_roundtrip=dict(status="passed", disposable=True, verified=["model", "optimizer", "scheduler", "rng"], seconds=5.0),
        full_update_timings=[dict(step=i, seconds=1.0, accumulation_steps=1, first_adam_update=i == 1) for i in range(1, 4)],
        evaluation_timings=[dict(phase=phase, seconds=1.0) for phase in ("initial_evaluation", "resident_optimizer_evaluation")],
    )
    trusted = dict(
        name="trusted4_sp1_sp2", passed=True, updates=2, gradient_policy=GRADIENT_POLICY,
        adam_policy=ADAM_POLICY, comparison_policy=COMPARISON_POLICY, angle_policy=ANGLE_POLICY,
        arms=dict(
            common_state=dict(passed=True, steps=[1, 2], shared_step1=True,
                              exact_predecessor_restores=[dict(passed=True, exact=True, components=["model", "optimizer", "scheduler", "rng"], sha256="c"*64)] * 2),
            trajectory=dict(passed=True, steps=[1, 2], exact_save_restore=True),
        ),
    )
    sp = dict(
        schema=GATE_SCHEMA, passed=True, world_size=64, device="npu", source_tree=source,
        model_policy=cfg["model"], source_sha256="a"*64, tolerances=dict(rtol=RTOL, atol=ATOL),
        gradient_policy=GRADIENT_POLICY, adam_policy=ADAM_POLICY,
        comparison_policy=COMPARISON_POLICY, angle_policy=ANGLE_POLICY,
        precision_policy=dict(after=dict(conv_allow_hf32=False, matmul_allow_hf32=False, matmul_precision="highest", precision_mode="must_keep_origin_dtype")),
        checks=[trusted, dict(name="fixture_sp4", passed=True), dict(name="fixture_sp8", passed=True)],
    )
    gate, capacity = tmp_path / "gate", tmp_path / "capacity"
    gate.mkdir()
    for rank in range(node * 8, (node + 1) * 8):
        directory = capacity / f"rank{rank}"
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps(dict(cap, rank=rank)))
        (gate / f"rank_{rank:05d}.json").write_text(json.dumps(dict(sp, rank=rank)))
    return cfg, source, gate, capacity


@pytest.mark.parametrize("node", [0, 7])
def test_preflight_requires_all_current_node_global_rank_receipts(tmp_path, node):
    cfg, source, gate, capacity = preflight_fixture(tmp_path, node)
    report = verify_preflight(cfg, gate, capacity, node, source=source)
    assert report["status"] == "passed"
    assert [r["rank"] for r in report["reports"]] == list(range(node*8, (node+1)*8))
    (gate / f"rank_{node*8:05d}.json").unlink()
    with pytest.raises(FileNotFoundError):
        verify_preflight(cfg, gate, capacity, node, source=source)


@pytest.mark.parametrize("part,mutate", [
    ("sp", lambda r: r.update(model_policy=dict(module_ablation=dict(version=1, mode="full")))),
    ("sp", lambda r: r.update(source_tree=dict(sha256="old"))),
    ("sp", lambda r: r.update(schema="fvtr-scene-parallel-gate-v5")),
    ("sp", lambda r: r["angle_policy"].update(schema="fvtr-sp-angle-metrics-v1")),
    ("sp", lambda r: r["checks"][0]["angle_policy"].update(schema="fvtr-sp-angle-metrics-v1")),
    ("sp", lambda r: r["checks"][0]["arms"].pop("trajectory")),
    ("sp", lambda r: r["precision_policy"]["after"].update(conv_allow_hf32=True)),
    ("cap", lambda r: r.update(updates=2)),
    ("cap", lambda r: r["identity"].update(initialization_sha256="d"*64)),
    ("cap", lambda r: r["checkpoint_roundtrip"].update(verified=["model"])),
])
def test_stale_full_other_arm_source_and_incomplete_capacity_cannot_authorize_training(tmp_path, part, mutate):
    cfg, source, gate, capacity = preflight_fixture(tmp_path)
    path = gate / "rank_00003.json" if part == "sp" else capacity / "rank3/result.json"
    row = json.loads(path.read_text())
    mutate(row)
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="mismatched"):
        verify_preflight(cfg, gate, capacity, 0, source=source)


def test_measurement_relocation_keeps_architecture_data_and_protocols():
    cfg = dict(model=dict(module_ablation=dict(version=1, mode=ARMS[2])),
               data=dict(views=16), evaluation=dict(additional=[dict(name="2v")]),
               runtime=dict(output_dir="old", destinations=["a", "b"], resume_roots=["old"], resume=True))
    original = copy.deepcopy(cfg)
    result = measurement_config(cfg, "new", ["c", "d"])
    assert cfg == original
    assert result["runtime"] == dict(output_dir="new", destinations=["c", "d"], resume=False)
    assert all(result[key] == cfg[key] for key in ("model", "data", "evaluation"))
