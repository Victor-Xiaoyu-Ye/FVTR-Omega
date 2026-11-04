"""Independent, matched-budget continuation and failure-safe cluster orchestration."""

import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import test_measurement_launcher as measure_fixture
import test_recovery_workflow as recovery_fixture
import yaml
from PIL import Image
from test_mvs_launcher import ROOT, invoke, setup

from fvtr.diagnostics.continuation_comparison import ARMS, SOURCE_FINAL, compare
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage


def documents():
    docs = recovery_fixture.documents()
    for arm, doc in docs.items():
        doc["run"]["contract"]["initialization"]["schema"] = "fvtr-full-model-init-v1"
        doc["run"]["contract"]["longrun"] = {"scientific_source": {"sha256": "a" * 64}}
        doc["pointer"]["sha256"] = SOURCE_FINAL[arm]
    docs["no_skip"] = copy.deepcopy(docs["late"])
    contract = docs["no_skip"]["run"]["contract"]
    contract["schema"] = "fvtr-training-v10"
    contract["model"].pop("depth_skip")
    contract["train"].pop("recovery_experiment")
    contract["train"]["parameter_groups"] = [
        g for g in contract["train"]["parameter_groups"] if g["name"] != "detail_skip"
    ]
    contract["evaluation"].pop("refinement_diagnostics")
    contract["evaluation"].pop("consolidate_windows")
    for row in docs["no_skip"]["windows"].values():
        for sample in row["samples"]:
            sample.pop("refinement", None)
    docs["no_skip"]["pointer"]["sha256"] = "d" * 64
    for doc in docs.values():
        digest = hashlib.sha256(
            json.dumps(doc["run"]["contract"], sort_keys=True).encode()
        ).hexdigest()
        doc["run"]["contract_sha256"] = digest
        doc["pointer"].update(
            schema="fvtr-checkpoint-v1",
            path="checkpoints/step_00001000_test.pt",
            bytes=123,
            contract_sha256=digest,
        )
    return docs


def test_same_parent_data_schedule_and_budget_as_v13_without_skip():
    cfg = yaml.safe_load((ROOT / "configs/scannetpp_continuation_v15.yaml").read_text())
    reference = yaml.safe_load(
        (ROOT / "configs/scannetpp_recovery_v13_late.yaml").read_text()
    )
    source = yaml.safe_load(
        (ROOT / "configs/scannetpp_detail_v12_control.yaml").read_text()
    )
    assert cfg["model"] == source["model"]
    reference["model"].pop("depth_skip")
    reference["train"].pop("recovery_experiment")
    reference["train"]["parameter_groups"] = [
        g for g in reference["train"]["parameter_groups"] if g["name"] != "detail_skip"
    ]
    assert cfg["model"] == reference["model"]
    for key in ("data", "initialization", "train", "longrun"):
        assert cfg[key] == reference[key]
    assert (
        cfg["evaluation"]["expected_data"] == reference["evaluation"]["expected_data"]
    )
    assert not cfg["model"].get("depth_skip")


def test_comparison_reports_pairing_source_and_budget_boundaries():
    docs = documents()
    result = compare(docs)
    assert result["training_budget_match"] and result["scientific_source_match"]
    assert result["paired"]["pyramid"]["val"]["depth_absrel"]["favorable_windows"] == 48
    docs["no_skip"]["run"]["contract"]["longrun"]["scientific_source"]["sha256"] = (
        "b" * 64
    )
    docs["no_skip"]["run"]["contract"]["world_size"] = 1
    docs["no_skip"]["metrics"][0]["depth_absrel"] *= 1.1
    result = compare(docs)
    assert not result["scientific_source_match"]
    assert not result["training_budget_match"]
    assert not result["initial_evaluation_match"]
    assert not result["automatic_model_promotion"]


@pytest.mark.parametrize("bad", ["lr", "parent", "frames", "missing", "final"])
def test_comparison_rejects_unmatched_or_incomplete_inputs(bad):
    docs = documents()
    if bad == "lr":
        docs["no_skip"]["run"]["contract"]["train"]["learning_rate"] *= 2
    elif bad == "parent":
        docs["no_skip"]["run"]["contract"]["initialization"]["source_pointer"][
            "sha256"
        ] = "f" * 64
    elif bad == "frames":
        docs["late"]["windows"]["val"]["samples"][1]["frame_ids"] = ["other"]
    elif bad == "missing":
        docs["no_skip"]["windows"]["val"]["samples"].pop()
    else:
        docs["late"]["pointer"]["sha256"] = "f" * 64
    with pytest.raises(ValueError):
        compare(docs)


def launcher(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/train_continuation_v15.sh", script)
    (script.parent / "train_baseline.sh").write_text(
        'echo "train:$RESUME:$STOP_AFTER:$RECOVERY_PROBE_PREPARE" >> "$TEST_EVENTS"\n'
    )
    (script.parent / "measure_continuation_v15.sh").write_text(
        'echo "measure:$MEASURE_ARM:$SOURCE_RUN_NAME" >> "$TEST_EVENTS"\n'
    )
    stub = tmp_path / "scripts/run_cpu_job.py"
    stub.write_text(
        stub.read_text().replace(
            "*/build_mvs_report.py|*/build_scannet_report.py)",
            "*/compare_continuation_v15.py) action=compare ;;\n  */build_mvs_report.py|*/build_scannet_report.py)",
        )
    )
    env["RUN_NAME"] = "scannetpp_continuation_v15_test"
    return script, env


def test_training_gates_then_three_measurements_and_final_report(tmp_path):
    script, env = launcher(tmp_path)
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events[:6] == [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
    ]
    assert events[6:] == [
        "measure:no_skip:scannetpp_continuation_v15_test",
        "complete:",
        "measure:late:scannetpp_recovery_v13_late_recovery_20261103_01",
        "complete:",
        "measure:pyramid:scannetpp_recovery_v13_pyramid_recovery_20261103_01",
        "complete:",
        "compare:",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["train:0:64:1", "gate:64"]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:1000"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events[-1] == "report:"
    assert not any(row.startswith("measure:") for row in events)


def test_measure_retry_and_comparison_do_not_retrain(tmp_path):
    script, env = launcher(tmp_path)
    env.update(
        START_STAGE="measure", START_MEASURE_ARM="pyramid", PYRAMID_MEASURE_ID="retry"
    )
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "measure:pyramid:scannetpp_recovery_v13_pyramid_recovery_20261103_01",
        "complete:",
        "compare:",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(START_STAGE="compare")
    result, events = invoke(script, env)
    assert result.returncode == 0 and events == ["compare:"]


@pytest.mark.parametrize("arm", ARMS)
def test_measurement_uses_published_pairs_and_no_stale_parent_pin(tmp_path, arm):
    case = measure_fixture.MeasurementLauncherTest()
    script = case.prepare(tmp_path)
    shutil.copyfile(ROOT / "scripts/cluster/measure_continuation_v15.sh", script)
    (tmp_path / "scripts/prepare_recovery_probe_inputs.py").write_text(
        measure_fixture.STUB
    )
    run = (
        "scannetpp_continuation_v15_test"
        if arm == "no_skip"
        else f"scannetpp_recovery_v13_{arm}_recovery_20261103_01"
    )
    env = case.environment(
        tmp_path,
        MEASURE_ARM=arm,
        SOURCE_RUN_NAME=run,
        MEASURE_ID="test",
        MEASURE_RUN_BASE=(tmp_path / "runs").as_posix(),
        SOURCE_SHA256="stale",
        SCANNET_MULTIFRAME_PREPARE="1",
        SCANNET_PREPARE="1",
    )
    events = case.run_launcher(script, env)
    assert case.named(events, "prepare_recovery_probe_inputs.py")
    assert not case.named(events, "prepare_multiframe_inputs.py")
    receipt = case.named(events, "prepare_inference_checkpoint.py")[0]["args"]
    if arm == "no_skip":
        assert "--expected-sha256" not in receipt
    else:
        assert case.option(receipt, "--expected-sha256") == SOURCE_FINAL[arm]
    launch = case.named(events, "launch_distributed.py")[0]
    assert "--timing-only" in launch["args"]
    assert case.option(launch["args"], "--iterations") == "100"
    assert launch["environment"]["RUN_NAME"] == f"measure_continuation_v15_{arm}_test"


def report_module():
    spec = importlib.util.spec_from_file_location(
        "continuation_report", ROOT / "scripts/compare_continuation_v15.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_merges_all_ranks_and_copies_gt_pointcloud_reviews(
    tmp_path, monkeypatch
):
    docs, roots = documents(), {}
    for arm, doc in docs.items():
        root = tmp_path / arm
        roots[arm] = [str(root)]
        atomic_json(root / "run.json", doc["run"])
        atomic_json(root / "final.json", doc["pointer"])
        (root / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in doc["metrics"])
        )
        (root / "review").mkdir()
        (root / "review/report.html").write_text(
            f"<html>{arm} pointcloud review</html>"
        )
        for phase, prefix in (("val", ""), ("val_1v", "1v/")):
            window = doc["windows"][phase]
            if arm != "no_skip":
                atomic_json(
                    root / f"evaluations/{prefix}all_step_00001000.json", window
                )
            else:
                for rank in range(3):
                    worker = f"workers/rank{rank}/" if rank else ""
                    atomic_json(
                        root / f"{worker}evaluations/{prefix}step_00001000.json",
                        {**window, "rank": rank, "samples": window["samples"][rank::3]},
                    )
        for index in doc["run"]["contract"]["evaluation"]["preview_sample_indices"]:
            worker = f"workers/rank{index % 3}/" if index % 3 else ""
            folder = root / f"{worker}samples/step_00001000/sample_{index:06d}"
            sample = doc["windows"]["val"]["samples"][index]
            atomic_json(
                folder / "sample.json",
                {
                    **sample,
                    "step": 1000,
                    "reference_index": 0,
                    "network_resolution": [1216, 1792],
                    "depth_color_range": [1, 4],
                },
            )
            Image.new("RGB", (8, 8), "blue").save(folder / "comparison.png")
    module = report_module()
    result = module.build(Storage("local"), roots, {}, tmp_path / "report")
    page = (tmp_path / "report/report.html").read_text(encoding="utf-8")
    assert result["training_budget_match"]
    assert all((tmp_path / f"report/{arm}.html").exists() for arm in ARMS)
    assert page.count("data:image/png;base64,") == 18
    assert "scientific_source_match" in page
    # First real v15 execution has no review yet: build it on the leader after
    # timing, then publish it to both training output roots.
    (tmp_path / "no_skip/review/report.html").unlink()
    calls = []

    def create_review(storage, source_roots, output, **kwargs):
        calls.append((source_roots, kwargs))
        output.mkdir(parents=True)
        (output / "report.html").write_text("<html>new GT/pointcloud review</html>")

    monkeypatch.setattr(module, "build_report", create_review)
    args = [
        "compare",
        "--output",
        str(tmp_path / "published"),
        "--backend",
        "local",
        "--attempt-id",
        "test",
    ]
    for arm in ARMS:
        args += ["--arm", f"{arm}={roots[arm][0]}"]
    published_roots = [tmp_path / "out-a", tmp_path / "out-b"]
    for root in published_roots:
        args += ["--publish-root", str(root)]
    monkeypatch.setattr("sys.argv", args)
    module.main()
    assert calls == [(roots["no_skip"], {"expected_dataset": "scannetpp"})]
    assert all((root / "report.html").exists() for root in published_roots)
    assert all(
        json.loads((root / "comparison_ready.json").read_bytes())["status"]
        == "complete"
        for root in published_roots
    )
    monkeypatch.setattr("sys.argv", args + ["--node-rank", "1"])
    module.main()
    # A missing worker cannot be interpreted as a partially completed 48-window run.
    (tmp_path / "no_skip/workers/rank1/evaluations/step_00001000.json").unlink()
    with pytest.raises(OSError):
        module.load_document(Storage("local"), roots["no_skip"], "no_skip")
    # A report failure reaches waiting nodes through both destinations.
    failed_args = args + ["--attempt-id", "failed"]
    monkeypatch.setattr("sys.argv", failed_args)
    with pytest.raises(OSError):
        module.main()
    monkeypatch.setattr("sys.argv", failed_args + ["--node-rank", "1"])
    with pytest.raises(RuntimeError, match="leader failed"):
        module.main()


def test_waiters_verify_both_report_copies_and_receive_leader_failure(tmp_path):
    module = report_module()
    storage = Storage("local")
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    for root in roots:
        atomic_json(Path(root) / "comparison.json", {"test": "report"})
    from fvtr.io.artifacts import sha256

    marker = {
        "status": "complete",
        "request_sha256": "identity",
        "sha256": sha256(Path(roots[0]) / "comparison.json"),
    }
    module.publish_marker(storage, roots, tmp_path / "local", marker)
    module.wait_for_report(storage, roots, "identity", 1)
    (Path(roots[1]) / "comparison.json").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum differs"):
        module.wait_for_report(storage, roots, "identity", 1)
    module.publish_marker(
        storage,
        roots,
        tmp_path / "local",
        {"status": "failed", "request_sha256": "identity", "error": "test failure"},
    )
    with pytest.raises(RuntimeError, match="leader failed"):
        module.wait_for_report(storage, roots, "identity", 1)


def test_three_models_require_same_timing_hardware_tasks_and_quality_frames():
    docs = documents()
    measurements = {}
    for arm, doc in docs.items():
        rows = []
        for phase, protocol in (("val", "2v"), ("val_1v", "1v")):
            for index in (0, 23, 47):
                sample = doc["windows"][phase]["samples"][index]
                rows.append(
                    {
                        "protocol": protocol,
                        "sample_index": index,
                        "scene_id": sample["scene_id"],
                        "frame_ids": sample["frame_ids"],
                        "window_sha256": doc["windows"][phase]["window_sha256"],
                        "precision": "bf16",
                        "input_shape": [1, int(protocol[0]), 3, 1216, 1792],
                        "output_tasks": "depth_camera_points",
                        "warmup": 20,
                        "iterations": 100,
                        "warm_seconds": {"p50": 0.1, "p90": 0.12},
                        "component_profile": {"median_ms": {"backend.dense_head": 40}},
                    }
                )
        measurements[arm] = {
            "status": "complete",
            "model_identity": doc["pointer"],
            "environment": {"world_size": 1},
            "all_ranks": [
                {
                    "environment": {"rank": 0, "world_size": 1, "device_name": "test"},
                    "timing": rows,
                }
            ],
        }
    result = compare(docs, measurements)
    assert all(
        result["arms"][a]["inference"]["protocols"]["2v"][
            "median_of_rank_window_p50_ms"
        ]
        == 100
        for a in ARMS
    )
    for mutation in ("hardware", "frame", "task", "weight"):
        bad = copy.deepcopy(measurements)
        if mutation == "hardware":
            bad["late"]["all_ranks"][0]["environment"]["device_name"] = "other"
        elif mutation == "frame":
            # Even identically wrong timing frames must not pass a window SHA check alone.
            for row in bad.values():
                row["all_ranks"][0]["timing"][0]["frame_ids"] = ["wrong"]
        elif mutation == "task":
            bad["pyramid"]["all_ranks"][0]["timing"][0]["output_tasks"] = "depth_camera"
        else:
            bad["no_skip"]["model_identity"]["sha256"] = "f" * 64
        with pytest.raises(ValueError):
            compare(docs, bad)
