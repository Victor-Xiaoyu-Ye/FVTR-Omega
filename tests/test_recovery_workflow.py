"""Real shell state machines and strict paired reports using harmless fixtures."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest
import torch
from torch import nn
import yaml

from fvtr.component_benchmark import profile_components
from fvtr.io.storage import Storage
from fvtr.training.campaign import assess_metrics
from fvtr.training.completion import read_measurement_complete
from fvtr.training.recovery_comparison import (
    ARMS,
    METRICS,
    compare,
    attach_measurements,
)
from test_mvs_launcher import ROOT, setup, invoke
from test_longrun_training import rows as gate_rows, contract as gate_contract


def test_recovery_automatic_chain_and_failed_pilot(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/train_recovery_v13.sh", script)
    env.update(RUN_NAME="scannetpp_recovery_v13_late_test", RECOVERY_ARM="late")
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
        "report:",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["train:0:64:1", "gate:64"]


def test_suite_measurement_and_all_rank_completion_before_next_arm(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/train_recovery_suite.sh", script)
    (script.parent / "train_recovery_v13.sh").write_text(
        'echo "arm:$RECOVERY_ARM:$START_STAGE:$RESUME:$NNODES:$NPROC_PER_NODE" >> "$TEST_EVENTS"\n'
        '[[ "$RECOVERY_ARM" != "${FAIL_ARM:-}" ]] || exit 23\n'
    )
    (script.parent / "measure_recovery_v13.sh").write_text(
        'echo "measure:$RECOVERY_ARM:$MEASURE_ID" >> "$TEST_EVENTS"\n'
    )
    env.update(
        SUITE_ID="test", NODE_RANK="1", SUITE_RUN_BASE=(tmp_path / "runs").as_posix()
    )
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        item
        for arm in ARMS
        for item in (
            f"arm:{arm}:pilot:0:3:8",
            "complete:",
            f"measure:{arm}:test",
            "complete:",
        )
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(
        SUITE_START_ARM="pyramid",
        SUITE_START_STAGE="train",
        SUITE_RESUME="1",
        FAIL_ARM="pyramid",
    )
    result, events = invoke(script, env)
    assert result.returncode == 23 and events == ["arm:pyramid:train:1:3:8"]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(SUITE_START_STAGE="verify", FAIL_ARM="", PYRAMID_MEASURE_ID="retry")
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == ["complete:", "measure:pyramid:retry", "complete:"]


def test_measure_launcher_does_not_reuse_parent_checkpoint_pin(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/measure_recovery_v13.sh", script)
    (script.parent / "train_baseline.sh").write_text(
        'echo "$TASK_MODE:$SOURCE_POINTER:${SOURCE_SHA256-unset}:${FULL_INIT_SOURCE_ROOT-unset}:$MEASURE_COMPONENTS:$MEASURE_TIMING_ONLY:$SCANNET_PREPARE:$RUN_NAME" >> "$TEST_EVENTS"\n'
    )
    env.update(
        RECOVERY_ARM="pyramid",
        SOURCE_RUN_NAME="scannetpp_recovery_v13_pyramid_test",
        MEASURE_ID="test",
        SOURCE_SHA256="stale",
        FULL_INIT_SOURCE_ROOT="stale",
    )
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "measure:final:unset:unset:1:1:1:measure_recovery_v13_pyramid_test"
    ]


def test_quality_regression_is_reported_but_nonfinite_and_missing_are_fatal():
    cfg = gate_contract()
    cfg.update(
        schema="fvtr-training-v11",
        views=2,
        evaluation={"protocol_version": 2, "additional": [{"name": "8v", "views": 8}]},
    )
    cfg["train"].update(steps=1000, pose_metrics=True, loss_weights={"point": 0.5})
    rows = gate_rows(1000)
    rows[-1]["depth_absrel"] = 0.5
    report = assess_metrics(rows, 1000, cfg, [{"estimated_checkpoint_bytes": 10}], 1000)
    assert report["quality_status"] == "regressed"
    assert report["quality_regressions"] == ["val_8v/depth_absrel"]
    assert report["automatic_model_promotion"] is False
    rows[-1]["depth_absrel"] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        assess_metrics(rows, 1000, cfg, [{"estimated_checkpoint_bytes": 10}], 1000)


def documents():
    docs = {}
    for arm in ARMS:
        cfg = yaml.safe_load(
            (ROOT / f"configs/scannetpp_recovery_v13_{arm}.yaml").read_text()
        )
        evaluation = {
            **cfg["evaluation"],
            "window_sha256": "2" * 64,
            "additional": [{"name": "1v", "views": 1, "window_sha256": "1" * 64}],
        }
        contract = dict(
            schema="fvtr-training-v11",
            model=cfg["model"],
            train=cfg["train"],
            evaluation=evaluation,
            world_size=3,
            views=2,
            resolution=[1216, 1792],
            initialization={
                "source_pointer": {
                    "sha256": cfg["initialization"]["expected_source_sha256"]
                }
            },
        )
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        values = {k: 0.2 for k in METRICS}
        final = {**values, "depth_absrel": 0.15 if arm == "pyramid" else 0.2}
        rows = [
            dict(phase=p, step=s, **(values if s == 0 else final))
            for s in (0, 1000)
            for p in ("val", "val_1v")
        ]
        rows += [
            dict(
                phase="train",
                step=i,
                seconds=1.0,
                DI_throughput=10.0,
                peak_memory_bytes=1024,
            )
            for i in range(1, 1001)
        ]
        windows = {}
        for phase, sha in [("val", "2" * 64), ("val_1v", "1" * 64)]:
            samples = []
            for i in range(48):
                row = dict(
                    sample_index=i,
                    scene_id=f"scene{i // 4}",
                    frame_ids=["a", "b"],
                    metrics=final,
                )
                if i in evaluation["preview_sample_indices"]:
                    row["refinement"] = dict(
                        skip_off_metrics=values,
                        valid_depth_log_change=0.01,
                        edge_depth_log_change=0.02,
                    )
                samples.append(row)
            windows[phase] = dict(step=1000, window_sha256=sha, samples=samples)
        docs[arm] = dict(
            run={"contract": contract, "contract_sha256": digest},
            metrics=rows,
            windows=windows,
            pointer=dict(
                step=1000,
                sha256=("b" if arm == "late" else "c") * 64,
                contract_sha256=digest,
            ),
        )
    return docs


def test_comparison_paired_identity_and_no_automatic_winner():
    docs = documents()
    result = compare(docs)
    assert result["paired"]["val"]["depth_absrel"]["favorable_windows"] == 48
    assert result["paired"]["val"]["depth_absrel"][
        "scene_mean_pyramid_minus_late"
    ] == pytest.approx(-0.05)
    assert not result["automatic_model_promotion"]
    assert result["arms"]["late"]["inference"]["status"] == "not_measured"
    for mutate in ("frame", "missing", "initial", "config", "source", "diagnostic"):
        bad = copy.deepcopy(docs)
        doc = bad["pyramid"]
        if mutate == "frame":
            doc["windows"]["val"]["samples"][5]["frame_ids"] = ["other"]
        if mutate == "missing":
            doc["windows"]["val"]["samples"].pop()
        if mutate == "initial":
            doc["metrics"][0]["depth_absrel"] = 0.5
        if mutate == "config":
            doc["run"]["contract"]["train"]["learning_rate"] *= 2
        if mutate == "source":
            doc["run"]["contract"]["initialization"]["source_pointer"]["sha256"] = (
                "f" * 64
            )
        if mutate == "diagnostic":
            doc["windows"]["val"]["samples"][0].pop("refinement")
        with pytest.raises(ValueError):
            compare(bad)


def test_empty_edge_window_remains_null_and_is_not_counted_as_zero_error():
    docs = documents()
    for doc in docs.values():
        # Give this individual window its own metrics mapping.
        row = doc["windows"]["val"]["samples"][5]
        row["metrics"] = {
            **row["metrics"],
            "depth_edge_absrel": None,
            "depth_edge_pixels": 0,
        }
    result = compare(docs)
    paired = result["paired"]["val"]["depth_edge_absrel"]
    assert paired["windows"] == 47 and paired["total_windows"] == 48
    assert paired["deltas"][5] is None


def test_comparison_report_local_artifacts_and_dual_publication(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "recovery_report", ROOT / "scripts/compare_recovery_v13.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = ["compare", "--output", str(tmp_path / "report"), "--backend", "local"]
    docs = documents()
    for arm, doc in docs.items():
        root = tmp_path / arm
        payloads = {
            "run.json": doc["run"],
            "final.json": doc["pointer"],
            "evaluations/all_step_00001000.json": doc["windows"]["val"],
            "evaluations/1v/all_step_00001000.json": doc["windows"]["val_1v"],
        }
        for row in doc["windows"]["val"]["samples"]:
            if "refinement" not in row:
                continue
            i, rank = row["sample_index"], row["sample_index"] % 3
            prefix = f"workers/rank{rank}/" if rank else ""
            for label in ("", "skip_off/"):
                folder = root / f"{prefix}samples/{label}step_00001000/sample_{i:06d}"
                folder.mkdir(parents=True)
                from PIL import Image

                Image.new("RGB", (16, 8), "blue").save(folder / "comparison.png")
                (folder / "predicted_scene.ply").write_bytes(b"test-only-cloud")
                payloads[str((folder / "sample.json").relative_to(root))] = dict(
                    scene_id=row["scene_id"],
                    frame_ids=row["frame_ids"],
                    step=1000,
                    sample_index=i,
                    reference_index=0,
                    network_resolution=[1216, 1792],
                    depth_color_range=[1, 4],
                )
        for name, value in payloads.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        (root / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in doc["metrics"])
        )
        (root / "review").mkdir()
        (root / "review/report.html").write_text(
            "<html>test-only pointcloud review</html>"
        )
        args += ["--arm", f"{arm}={root}"]
    args += [
        "--publish-root",
        str(tmp_path / "out_a"),
        "--publish-root",
        str(tmp_path / "out_b"),
    ]
    monkeypatch.setattr("sys.argv", args)
    module.main()
    for path in (tmp_path / "report").iterdir():
        if not path.is_file() or path.name.startswith("publication_"):
            continue
        assert path.read_bytes() == (tmp_path / "out_a" / path.name).read_bytes()
        assert path.read_bytes() == (tmp_path / "out_b" / path.name).read_bytes()


def test_component_profiling_separate_and_removes_hooks():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 2)
            self.adapter = nn.Linear(2, 2)
            self.backend = nn.ModuleDict(
                {
                    n: nn.Linear(2, 2)
                    for n in ("aggregator", "camera_head", "dense_head")
                }
            )

        def forward(self, value):
            value = self.adapter(self.encoder(value))
            for module in self.backend.values():
                value = module(value)
            return value

    class Runtime:
        def sync(self):
            pass

    model = Model().eval()
    result = profile_components(
        model, torch.ones(1, 2), Runtime(), bf16=False, iterations=3
    )
    assert len(result["median_ms"]) == 5
    assert all(v > 0 for v in result["median_ms"].values())
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()
    )


def test_measurement_completion_requires_both_destinations_every_rank_and_launcher(
    tmp_path,
):
    roots = [tmp_path / "a", tmp_path / "b"]
    ranks = [{"environment": {"rank": i}, "timing": []} for i in range(2)]
    for root in roots:
        for rank in range(2):
            folder = root if not rank else root / f"workers/rank{rank}"
            folder.mkdir(parents=True)
            for name, value in {
                "measurement.json": dict(
                    schema="fvtr-reconstruction-measurement-v1",
                    status="complete",
                    environment=dict(rank=rank, world_size=2),
                    all_ranks=ranks,
                    model_identity=dict(
                        step=1000, sha256="a" * 64, contract_sha256="b" * 64
                    ),
                ),
                "rank_status.json": dict(rank=rank, status="complete", unix_time=10),
                "publication_status.json": dict(
                    status="synced", errors=[], unix_time=11
                ),
            }.items():
                (folder / name).write_text(json.dumps(value))
        (root / "launcher/node0").mkdir(parents=True)
        (root / "launcher/node0/exit.json").write_text(
            json.dumps(dict(exit_code=0, unix_time=12))
        )
    storage = Storage("local")
    report = read_measurement_complete(storage, list(map(str, roots)), 2, 1)
    assert report["status"] == "passed"
    (roots[1] / "workers/rank1/publication_status.json").unlink()
    with pytest.raises(Exception):
        read_measurement_complete(storage, list(map(str, roots)), 2, 1)


def test_measurement_comparison_rejects_wrong_weights_or_input():
    docs = documents()
    measurements = {}
    for arm in ARMS:
        rows = []
        for protocol in ("2v", "1v"):
            for index in (0, 23, 47):
                rows.append(
                    dict(
                        protocol=protocol,
                        sample_index=index,
                        scene_id="scene",
                        frame_ids=["a"],
                        window_sha256=("2" if protocol == "2v" else "1") * 64,
                        precision="bf16",
                        input_shape=[1, int(protocol[0]), 3, 1216, 1792],
                        output_tasks="depth_camera_points",
                        warmup=20,
                        iterations=100,
                        warm_seconds=dict(p50=0.1, p90=0.12),
                        component_profile={"median_ms": {"backend.dense_head": 40}},
                    )
                )
        measurements[arm] = dict(
            status="complete",
            model_identity=docs[arm]["pointer"],
            environment=dict(world_size=1),
            all_ranks=[
                {
                    "environment": dict(rank=0, world_size=1, device_name="test"),
                    "timing": rows,
                }
            ],
        )
    result = compare(docs)
    attach_measurements(result, docs, measurements)
    assert (
        result["arms"]["late"]["inference"]["protocols"]["2v"][
            "median_of_rank_window_p50_ms"
        ]
        == 100
    )
    for mutation in ("weight", "hardware", "frames"):
        bad = copy.deepcopy(measurements)
        if mutation == "weight":
            bad["pyramid"]["model_identity"]["sha256"] = "d" * 64
        if mutation == "hardware":
            bad["pyramid"]["all_ranks"][0]["environment"]["device_name"] = "other"
        if mutation == "frames":
            bad["pyramid"]["all_ranks"][0]["timing"][0]["frame_ids"] = ["other"]
        with pytest.raises(ValueError):
            attach_measurements(compare(docs), docs, bad)
