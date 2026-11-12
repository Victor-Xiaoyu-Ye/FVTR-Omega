"""Main16 state machine routing and durable decision tests; not NPU evidence."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml
import test_measurement_launcher as fixture
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/scannetpp_main16_v17.yaml"
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "main16_stage", ROOT / "scripts/prepare_main16_stage.py"
)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

EXTRA = """
with open(os.environ["TEST_EXTRA"], "a", encoding="utf-8") as f:
    f.write(json.dumps(dict(name=name, args=sys.argv[1:], env={k: os.getenv(k) for k in
        ("RUN_NAME", "SOURCE_SHA256", "MAIN16_PARENT_SHA256", "CONFIG", "RESUME",
         "STOP_AFTER", "TASK_MODE", "SCANNET_MULTIFRAME_PREPARE")})) + "\\n")
if name == "prepare_main16_stage.py":
    action = sys.argv[1]
    if os.getenv("TEST_FAIL_ACTION") == action:
        raise SystemExit(37)
    out = Path(sys.argv[sys.argv.index("--output") + 1]); out.parent.mkdir(parents=True, exist_ok=True)
    value = dict(steps=512, sha256="a" * 64, run="scannetpp_quality_v16_joint4_quality_20261106_01")
    if "--target-steps" in sys.argv:
        value["steps"] = int(sys.argv[sys.argv.index("--target-steps") + 1])
    if action == "source":
        value["roots"] = [os.environ["FVTR_MIRROR_OUTPUT"], "obs://old-allocation/fvtr_omega/" + os.environ["RUN_NAME"]]
    out.write_text(json.dumps(value))
if name == "check_main16_launch.py" and os.getenv("TEST_FAIL_SYNC") == "1":
    raise SystemExit(38)
if name == "launch_distributed.py" and any(a.endswith("check_training_capacity.py") for a in sys.argv) and os.getenv("TEST_FAIL_CAPACITY") == "1":
    raise SystemExit(36)
"""


def launch(tmp_path, *, success=True, entry="train_main16_v17.sh", **overrides):
    case = fixture.MeasurementLauncherTest()
    case.prepare(tmp_path)
    for name in ("train_main16_v17.sh", "measure_main16_v17.sh"):
        shutil.copyfile(
            ROOT / "scripts/cluster" / name, tmp_path / "scripts/cluster" / name
        )
    for name in (
        "prepare_main16_stage.py",
        "check_run_completion.py",
        "check_longrun_approval.py",
        "check_run_start.py",
        "prepare_full_model_source.py",
        "prepare_multiframe_inputs.py",
        "launch_distributed.py",
        "prepare_inference_checkpoint.py",
        "prepare_scene_parallel_gate.py",
        "check_main16_launch.py",
    ):
        (tmp_path / "scripts" / name).write_text(fixture.STUB + EXTRA)
    defaults = dict(
        CAMPAIGN_ID="main16_20261109_01",
        MAIN16_RUN_BASE=str(tmp_path / "runs"),
        FVTR_FOUR_INPUT=str(tmp_path / "four"),
        FVTR_EIGHT_INPUT=str(tmp_path / "eight"),
        TEST_EXTRA=str(tmp_path / "extra.jsonl"),
        NNODES="8",
        NPROC_PER_NODE="8",
        NODE_RANK="0",
    )
    defaults.update(overrides)
    env = case.environment(tmp_path, **defaults)
    result = subprocess.run(
        [fixture.BASH, str(tmp_path / "scripts/cluster" / entry)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    path = tmp_path / "extra.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def action(events, name):
    return [
        e
        for e in events
        if e["name"] == "prepare_main16_stage.py" and e["args"][0] == name
    ]


def tasks(events, script):
    return [
        e
        for e in events
        if e["name"] == "launch_distributed.py"
        and any(a.endswith(script) for a in e["args"])
    ]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_capacity_budget_data_pilot_auto_exact_resume_complete_report_measure(tmp_path):
    events = launch(tmp_path)
    capacity = tasks(events, "check_training_capacity.py")
    train = tasks(events, "train.py")
    measure = tasks(events, "measure_reconstruction.py")
    assert len(capacity) == 1 and len(train) == 2 and len(measure) == 2
    gate = tasks(events, "check_scene_parallel.py")
    assert len(gate) == 1 and events.index(gate[0]) < events.index(capacity[0])
    assert "--sp-gate-directory" in action(events, "budget")[0]["args"]
    data = [e for e in events if e["name"] == "prepare_multiframe_inputs.py"]
    assert len(data) == 1  # No repeated dataset preparation at pilot->train handoff.
    assert (
        events.index(capacity[0])
        < events.index(action(events, "budget")[0])
        < events.index(data[0])
        < events.index(train[0])
    )
    assert [e["env"]["RESUME"] for e in train] == ["0", "1"]
    assert [e["env"]["STOP_AFTER"] for e in train] == ["64", "0"]
    assert [
        e["args"][e["args"].index("--step") + 1] for e in action(events, "gate")
    ] == ["64", "512"]
    assert events.index(action(events, "review")[0]) < events.index(measure[0])
    assert (
        "--eight-anchor-local" in data[0]["args"]
        and "--anchor-local" in data[0]["args"]
    )
    for event in capacity + train + measure:
        assert event["args"][event["args"].index("--nnodes") + 1] == "8"
        assert event["args"][event["args"].index("--nproc_per_node") + 1] == "8"
    checks = [e for e in events if e["name"] == "check_run_completion.py"]
    assert len(checks) == 3 and all("--measurement" in x["args"] for x in checks[1:])
    assert [
        e["args"][e["args"].index("--scene-parallel-size") + 1] for e in measure
    ] == ["1", "8"]
    inference = next(
        e for e in events if e["name"] == "prepare_inference_checkpoint.py"
    )
    assert "--expected-sha256" in inference["args"] and "a" * 64 in inference["args"]
    assert any("old-allocation" in a for a in inference["args"])


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
@pytest.mark.parametrize(
    "failure", [dict(TEST_FAIL_CAPACITY="1"), dict(TEST_FAIL_ACTION="budget")]
)
def test_capacity_or_budget_failure_stops_before_costly_inputs(tmp_path, failure):
    events = launch(tmp_path, success=False, **failure)
    assert not any(e["name"] == "prepare_multiframe_inputs.py" for e in events)
    assert not tasks(events, "train.py")


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_failed_real_pilot_gate_cannot_resume_or_claim_done(tmp_path):
    events = launch(tmp_path, success=False, TEST_FAIL_ACTION="gate")
    assert len(tasks(events, "train.py")) == 1
    assert not action(events, "review") and not tasks(
        events, "measure_reconstruction.py"
    )


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_prepare_is_independent_of_parent_budget_and_capacity(tmp_path):
    events = launch(tmp_path, TASK_MODE="prepare")
    assert [e["name"] for e in events] == [
        "check_main16_launch.py",
        "prepare_multiframe_inputs.py",
    ]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_source_disagreement_stops_before_expensive_preparation(tmp_path):
    events = launch(tmp_path, success=False, TEST_FAIL_SYNC="1")
    assert [e["name"] for e in events] == ["check_main16_launch.py"]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_all_phases_wait_for_node_local_readiness(tmp_path):
    events = launch(tmp_path, MAIN16_REUSE_CAPACITY_ATTEMPT="accepted04")
    sync = [e for e in events if e["name"] == "check_main16_launch.py"]
    assert len(sync) == 5  # source, pilot, longrun, measure SP1/SP8
    roots = [e["args"][e["args"].index("--root") + 1] for e in sync]
    assert len(set(roots)) == 5
    for task, barrier in zip(
        tasks(events, "train.py") + tasks(events, "measure_reconstruction.py"), sync[1:]
    ):
        assert events.index(barrier) < events.index(task)
        assert "--config" in barrier["args"]


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_reused_capacity_and_recovery_keep_real_pilot_and_old_entry(tmp_path):
    events = launch(
        tmp_path,
        MAIN16_REUSE_CAPACITY_ATTEMPT="accepted04",
        MAIN16_REUSE_RUN="scannetpp_main16_v17_original",
        MAIN16_INPUT_RECOVERY="1",
        MAIN16_TARGET_STEPS="4096",
        INPUT_ATTEMPT_ID="fresh_inputs02",
    )
    assert not tasks(events, "check_training_capacity.py")
    assert not tasks(events, "check_scene_parallel.py")
    assert not action(events, "budget")
    reused = action(events, "reuse-budget")[0]
    assert "accepted04" in reused["args"]
    assert "--target-steps" in reused["args"] and "4096" in reused["args"]
    assert any(a.endswith("scannetpp_main16_v17_original") for a in reused["args"])
    assert "--reuse-source-root" in action(events, "parent")[0]["args"]
    data = next(e for e in events if e["name"] == "prepare_multiframe_inputs.py")
    assert data["args"].count("--reuse-root") == 2
    assert "--geometry-recovery" in data["args"] and "--reuse-local" in data["args"]
    assert "fresh_inputs02" in data["args"]
    assert any(a.endswith("scannetpp_main16_v17_recovery_v1") for a in data["args"])
    train = tasks(events, "train.py")
    assert [e["env"]["STOP_AFTER"] for e in train] == ["64", "0"]
    assert [e["env"]["RESUME"] for e in train] == ["0", "1"]
    assert (
        action(events, "gate")[-1]["args"][
            action(events, "gate")[-1]["args"].index("--step") + 1
        ]
        == "4096"
    )
    assert events.index(reused) < events.index(data) < events.index(train[0])


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_failed_capacity_reuse_never_prepares_or_trains(tmp_path):
    events = launch(
        tmp_path,
        success=False,
        MAIN16_REUSE_CAPACITY_ATTEMPT="accepted04",
        TEST_FAIL_ACTION="reuse-budget",
    )
    assert not any(e["name"] == "prepare_multiframe_inputs.py" for e in events)
    assert not tasks(events, "train.py")


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
def test_train_retry_requires_old_gate_restores_budget_and_uses_new_output(tmp_path):
    events = launch(tmp_path, START_STAGE="train", RESUME="1")
    assert not tasks(events, "check_training_capacity.py") and not action(
        events, "budget"
    )
    assert action(events, "restore")
    train = tasks(events, "train.py")
    assert len(train) == 1 and train[0]["env"]["RESUME"] == "1"
    approval = next(e for e in events if e["name"] == "check_longrun_approval.py")
    assert events.index(approval) < events.index(train[0])


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
@pytest.mark.parametrize("stage", ["review", "measure"])
def test_review_measure_recovery_does_not_retrain(tmp_path, stage):
    events = launch(tmp_path, START_STAGE=stage, MEASURE_ATTEMPT_ID="retry02")
    assert not tasks(events, "train.py") and not tasks(
        events, "check_training_capacity.py"
    )
    assert bool(action(events, "review")) == (stage == "review")
    assert (
        action(events, "source")
        and "--require-review" in action(events, "source")[0]["args"]
    )
    assert len(tasks(events, "measure_reconstruction.py")) == 2


@pytest.mark.skipif(not fixture.BASH, reason="Bash unavailable")
@pytest.mark.parametrize(
    "overrides",
    [
        dict(NNODES="3"),
        dict(NPROC_PER_NODE="4"),
        dict(START_STAGE="train", RESUME="0"),
        dict(AUTO_MEASURE="0"),
        dict(HOLD_NPU_MEMORY="0"),
        dict(MAIN16_INPUT_RECOVERY="yes"),
        dict(MAIN16_TARGET_STEPS="64"),
        dict(MAIN16_TARGET_STEPS="2000"),
        dict(MAIN16_TARGET_STEPS="8192"),
        dict(
            MAIN16_REUSE_CAPACITY_ATTEMPT="accepted04", START_STAGE="train", RESUME="1"
        ),
        dict(MAIN16_REUSE_CAPACITY_ATTEMPT="accepted04", TASK_MODE="capacity"),
    ],
)
def test_wrong_topology_or_bypasses_fail_before_work(tmp_path, overrides):
    assert launch(tmp_path, success=False, **overrides) == []


def parent_fixture(base, run_name, views, steps, sha):
    root = base / run_name
    contract = dict(
        schema="fvtr-training-v12",
        world_size=24,
        views=views,
        train=dict(steps=steps),
        evaluation=dict(protocol_version=2),
    )
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        path="checkpoints/final.pt",
        bytes=4,
        step=steps,
        sha256=sha,
        contract_sha256=helper.digest(contract),
    )
    atomic_json(root / "final.json", pointer)
    atomic_json(
        root / "run.json",
        dict(contract=contract, contract_sha256=pointer["contract_sha256"]),
    )
    return root, pointer, contract


def test_parent_never_uses_joint8_pilot64_or_waits_for_final(tmp_path):
    storage = Storage("local", retries=1)
    parent_fixture(tmp_path, helper.FOUR_RUN, 4, 1800, helper.FOUR_SHA)
    parent_fixture(tmp_path, helper.EIGHT_RUN, 8, 64, "a" * 64)
    selected = helper.select_parent(storage, str(tmp_path))
    assert selected["sha256"] == helper.FOUR_SHA and selected["step"] == 1800
    assert selected["fullworker_gate"] is None
    assert "completed" in selected["joint8_rejection"]
    assert "not a reverified old24-rank" in selected["evidence_limit"]


def test_complete_accepted_joint8_requires_every_original_worker_and_review(tmp_path):
    storage = Storage("local", retries=1)
    parent_fixture(tmp_path, helper.FOUR_RUN, 4, 1800, helper.FOUR_SHA)
    owner, pointer, contract = parent_fixture(
        tmp_path, helper.EIGHT_RUN, 8, 2000, "a" * 64
    )
    mirror = tmp_path / "old-output" / helper.EIGHT_RUN
    roots = [str(owner), str(mirror)]
    for root in (owner, mirror):
        for alias in ("final", "latest"):
            atomic_json(root / (alias + ".json"), pointer)
        checkpoint = root / pointer["path"]
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(b"test")
        for rank in range(24):
            worker = root if rank == 0 else root / f"workers/rank{rank}"
            atomic_json(
                worker / "run.json",
                dict(
                    rank=rank,
                    world=24,
                    contract=contract,
                    contract_sha256=pointer["contract_sha256"],
                    session_started_unix=100,
                    source_tree=dict(version=1, files=70, sha256="b" * 64),
                    config=dict(runtime=dict(destinations=roots)),
                ),
            )
            atomic_json(
                worker / "rank_status.json",
                dict(rank=rank, step=2000, status="complete", unix_time=200),
            )
            atomic_json(
                worker / "publication_status.json",
                dict(
                    status="synced",
                    errors=[],
                    unix_time=201,
                    verification="checkpoint bytes and SHA256 verified after copy; pointers published last",
                ),
            )
        for node in range(3):
            atomic_json(
                root / f"launcher/node{node}/exit.json",
                dict(exit_code=0, unix_time=202),
            )
        rows = [dict(phase="train", step=i) for i in range(1, 2001)] + [
            dict(phase="val", step=2000, depth_absrel=0.1)
        ]
        (root / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        atomic_json(
            root / "review/complete.json",
            dict(status="complete", step=2000, checkpoint_sha256="a" * 64),
        )
    selected = helper.select_parent(storage, str(tmp_path))
    assert (
        selected["run"] == helper.EIGHT_RUN
        and selected["fullworker_gate"]["world"] == 24
    )
    (mirror / "workers/rank23/rank_status.json").unlink()
    fallback = helper.select_parent(storage, str(tmp_path))
    assert (
        fallback["run"] == helper.FOUR_RUN and "rank23" in fallback["joint8_rejection"]
    )


def capacity_reports(seconds=10):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    source_tree = helper.source_fingerprint(include_inventory=True)
    source_identity = {key: source_tree[key] for key in ("sha256", "files", "version")}
    identity = dict(
        world=64,
        views=16,
        resolution=[1216, 1792],
        content_resolution=[1168, 1752],
        model={k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")},
        initialization_sha256="a" * 64,
        train=cfg["train"],
        scientific_source=helper.source_fingerprint(scientific_only=True),
    )
    return [
        dict(
            rank=rank,
            status="passed",
            identity=copy.deepcopy(identity),
            updates=3,
            source_tree=copy.deepcopy(source_tree),
            sp_gate=dict(
                schema=helper.GATE_SCHEMA,
                passed=True,
                device="npu",
                world_size=64,
                rank=rank,
                source_tree=copy.deepcopy(source_identity),
                model_policy=identity["model"],
                source_sha256="a" * 64,
                tolerances=dict(rtol=1e-4, atol=1e-5),
                gradient_policy=dict(helper.GRADIENT_POLICY),
                adam_policy=dict(helper.ADAM_POLICY),
                comparison_policy=copy.deepcopy(helper.COMPARISON_POLICY),
                angle_policy=copy.deepcopy(helper.ANGLE_POLICY),
                checks=[
                    dict(
                        name="trusted4_sp1_sp2",
                        passed=True,
                        updates=2,
                        gradient_policy=dict(helper.GRADIENT_POLICY),
                        adam_policy=dict(helper.ADAM_POLICY),
                        comparison_policy=copy.deepcopy(helper.COMPARISON_POLICY),
                        angle_policy=copy.deepcopy(helper.ANGLE_POLICY),
                        arms=dict(
                            common_state=dict(
                                passed=True,
                                steps=[1, 2],
                                shared_step1=True,
                                exact_predecessor_restores=[
                                    dict(
                                        passed=True,
                                        exact=True,
                                        sha256=c * 64,
                                        components=[
                                            "model",
                                            "optimizer",
                                            "scheduler",
                                            "rng",
                                        ],
                                    )
                                    for c in ("b", "c")
                                ],
                            ),
                            trajectory=dict(
                                passed=True, steps=[1, 2], exact_save_restore=True
                            ),
                        ),
                    ),
                    dict(name="fixture_sp4", passed=True),
                    dict(name="fixture_sp8", passed=True),
                ],
            ),
            full_update_timings=[
                dict(
                    step=i,
                    seconds=seconds,
                    accumulation_steps=4,
                    first_adam_update=(i == 1),
                )
                for i in range(1, 4)
            ],
            evaluation_timings=[
                dict(phase=p, seconds=5)
                for p in ("initial_evaluation", "resident_optimizer_evaluation")
            ],
            checkpoint_roundtrip=dict(
                status="passed",
                seconds=20,
                disposable=True,
                verified=["model", "optimizer", "scheduler", "rng"],
            ),
        )
        for rank in range(64)
    ]


def test_budget_is_measured_bounded_and_keeps_reserves_not_old2000():
    fast = helper.select_budget(capacity_reports(10), "a" * 64, TEMPLATE)
    slow = helper.select_budget(capacity_reports(50), "a" * 64, TEMPLATE)
    assert 64 < slow["steps"] < fast["steps"] <= 4096
    assert slow["steps"] != 2000 and fast["steps"] != 2000
    for budget in (fast, slow):
        assert budget["forecast_total_seconds"] <= 48 * 3600
        assert budget["review_measure_reserve_seconds"] == 6 * 3600
        assert budget["immutable_before_step0"]
    with pytest.raises(ValueError, match="insufficient time"):
        helper.select_budget(capacity_reports(900), "a" * 64, TEMPLATE, total_hours=24)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.pop(),
        lambda r: r[1].update(rank=0),
        lambda r: r[0].update(status="failed"),
        lambda r: r[0].update(full_update_timings=r[0]["full_update_timings"][:2]),
        lambda r: r[0]["identity"].update(world=24),
        lambda r: r[0]["full_update_timings"][0].update(seconds=float("nan")),
        lambda r: r[0]["checkpoint_roundtrip"].update(status="failed"),
        lambda r: r[0]["sp_gate"].update(schema="fvtr-scene-parallel-gate-v1"),
        lambda r: r[0]["sp_gate"].update(schema="fvtr-scene-parallel-gate-v3"),
        lambda r: r[0]["sp_gate"].update(schema="fvtr-scene-parallel-gate-v4"),
        lambda r: r[0]["sp_gate"].pop("gradient_policy"),
        lambda r: r[0]["sp_gate"]["gradient_policy"].update(rtol=0.1),
        lambda r: r[0]["sp_gate"]["gradient_policy"].update(acceptance="rms_only"),
        lambda r: r[0]["sp_gate"]["tolerances"].update(rtol=0.01),
        lambda r: r[0]["sp_gate"].pop("adam_policy"),
        lambda r: r[0]["sp_gate"]["adam_policy"].update(parameter_rtol_l2=0.1),
        lambda r: r[0]["sp_gate"].pop("comparison_policy"),
        lambda r: r[0]["sp_gate"].pop("angle_policy"),
        lambda r: r[0]["sp_gate"]["angle_policy"].update(atol=0.01),
        lambda r: r[0]["sp_gate"]["checks"][0]["arms"].pop("common_state"),
        lambda r: r[0]["sp_gate"]["checks"][0]["arms"]["common_state"]["steps"].pop(),
        lambda r: r[0]["sp_gate"]["checks"][0]["arms"]["common_state"][
            "exact_predecessor_restores"
        ][1].update(exact=False),
        lambda r: r[0]["sp_gate"]["checks"][0]["arms"]["trajectory"].update(
            passed=False
        ),
    ],
)
def test_budget_fails_closed_on_incomplete_or_mismatched_evidence(mutation):
    reports = capacity_reports()
    mutation(reports)
    with pytest.raises(ValueError):
        helper.select_budget(reports, "a" * 64, TEMPLATE)


def test_immutable_decisions_recover_new_output_but_reject_mutation(tmp_path):
    storage = Storage("local", retries=1)
    owner, old, new = [str(tmp_path / p) for p in ("owner", "old", "new")]
    value = dict(steps=512, sha256="a" * 64)
    helper.frozen(storage, [owner, old], "budget.json", value, tmp_path / "local.json")
    assert (
        helper.frozen(
            storage, [owner, new], "budget.json", local=tmp_path / "recover.json"
        )
        == value
    )
    assert json.loads((Path(new) / helper.META / "budget.json").read_text()) == value
    with pytest.raises(ValueError, match="Immutable"):
        helper.frozen(
            storage,
            [owner, new],
            "budget.json",
            dict(value, steps=1024),
            tmp_path / "bad.json",
        )


def test_native16_config_retains_old_anchors_joint_stack_and_fresh_stream():
    cfg = yaml.safe_load(TEMPLATE.read_text())
    assert cfg["data"]["views"] == 16 and cfg["data"]["resolution"] == [1216, 1792]
    assert cfg["data"]["window_policy"] == "covisible16_connected_v1"
    assert cfg["model"]["scene_parallel_size"] == 8
    assert cfg["model"]["high_res_memory"]["version"] == 2
    assert cfg["model"]["scene_tokens"]["tokens"] == 8
    assert (
        cfg["train"]["steps"] == 64
    )  # Capacity placeholder, forbidden as final campaign budget.
    assert cfg["train"]["seed"] != 3407 and cfg["data"]["seed"] != 3409
    assert cfg["train"]["quality_stage"] == "joint"
    assert (
        cfg["train"]["ddp_gradient_as_bucket_view"]
        and cfg["train"]["release_gradients_after_step"]
    )
    extras = cfg["evaluation"]["additional"]
    assert [e["views"] for e in extras] == [8, 4, 2, 1]
    assert "FVTR_EIGHT_INPUT" in extras[0]["data_override"]["manifest"]
    assert all("FVTR_FOUR_INPUT" in e["data_override"]["manifest"] for e in extras[1:])
