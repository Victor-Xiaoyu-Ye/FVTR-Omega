"""Native four-view identities, source reuse and distributed preparation failures."""

import importlib.util
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import pytest
import test_measurement_launcher as launcher_fixtures
import test_scannet_experiment as scannet_fixtures
import torch
import yaml
from test_mvs_launcher import ROOT, invoke, setup
from test_scannet_records import large_scene

from fvtr.data.scannet_windows import POLICY, four_view_windows
from fvtr.data.scannetpp import ScanNetPPOnline
from fvtr.geometry import normalize_targets
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import atomic_json
from fvtr.io.scannet_records import RECORD_LIMIT


@pytest.fixture
def source():
    case = scannet_fixtures.ScanNetPreparationTest()
    case.setUp()
    case.prepare()
    yield case
    case.doCleanups()


def build(case, nodes=1, attempt="four", timeout=10):
    roots = [str(case.base / "multi-a"), str(case.base / "multi-b")]

    def one(rank):
        return multi.prepare_inputs(
            roots,
            case.base / f"multi-{rank}",
            case.local,
            nodes=nodes,
            node_rank=rank,
            attempt_id=attempt,
            workers=1,
            timeout=timeout,
            interval=0.01,
            backend="local",
            storage=case.storage,
            evaluation_scenes=1,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        values = list(pool.map(one, range(nodes)))
    assert values == [values[0]] * nodes
    return case.base / "multi-0", roots


def test_graph_requires_all_six_edges_and_preserves_ordinals():
    frames = ["a", "c", "f", "h"]
    scene = {
        "frames": frames,
        "source_indices": dict(zip(frames, [0, 2, 5, 7])),
        "training_pairs": [list(p) for p in combinations(frames, 2)],
    }
    assert four_view_windows(scene) == [frames]
    scene["training_pairs"].remove(["c", "h"])
    assert four_view_windows(scene) == []
    scene["training_pairs"].append(["c", "h"])
    scene["source_indices"]["h"] = 9
    with pytest.raises(ValueError, match="original ordinals"):
        four_view_windows(scene)


def test_ready_retry_reuses_snapshot_bytes_and_repairs_corruption(source):
    local, roots = build(source)
    copied = []
    original = source.storage.copy

    def copy_recorded(src, dst):
        copied.append(str(dst))
        return original(src, dst)

    with patch.object(source.storage, "copy", side_effect=copy_recorded):
        build(source, attempt="reuse")
    assert not [p for p in copied if "/snapshots/" in p]
    ready = multi.read_json(Path(roots[0]) / "ready.json")
    damaged = Path(roots[1]) / ready["snapshot"] / multi.WINDOWS[4]
    damaged.write_bytes(b"corrupt")
    copied.clear()
    with patch.object(source.storage, "copy", side_effect=copy_recorded):
        build(source, attempt="repair")
    assert [Path(p) for p in copied if "/snapshots/" in p] == [damaged]
    assert damaged.read_bytes() == (local / multi.WINDOWS[4]).read_bytes()


def test_three_nodes_reuse_audits_nested_windows_and_geometry(source):
    local, roots = build(source, nodes=3)
    recipe = multi.read_json(local / "source/recipe.json")
    multi.validate_payload(local, recipe)
    records = []
    for views in (1, 2, 4):
        ds = ScanNetPPOnline(
            local / multi.MANIFEST,
            "val",
            views=views,
            window_policy=POLICY,
            window_manifest=local / multi.WINDOWS[views],
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
        sample = ds[0]
        assert sample["reference_index"] == 0
        assert sample["images"].shape == (views, 3, 40, 48)
        assert len(set(sample["frame_ids"])) == views
        assert torch.isfinite(
            normalize_targets(torch.utils.data.default_collate([sample]))["scale"]
        ).all()
        records.append(sample)
    assert records[2]["frame_ids"][:2] == records[1]["frame_ids"]
    assert records[2]["frame_ids"][:1] == records[0]["frame_ids"]
    assert records[2]["frame_indices"].tolist() != list(range(4))
    ds = ScanNetPPOnline(
        local / multi.MANIFEST,
        "train",
        views=4,
        window_policy=POLICY,
        resolution=(40, 48),
        content_resolution=(32, 40),
        backend="local",
    )
    assert ds[31]["frame_ids"] == ds[31]["frame_ids"]
    with pytest.raises(ValueError, match="policy differs"):
        ScanNetPPOnline(
            local / multi.MANIFEST,
            "train",
            views=2,
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
    # A new attempt/node topology reuses verified receipts; no source RGB scan.
    with patch.object(multi, "load_frame", side_effect=AssertionError("Must reuse")):
        multi.prepare_inputs(
            roots,
            source.base / "restaged",
            source.local,
            nodes=1,
            attempt_id="again",
            workers=1,
            backend="local",
            evaluation_scenes=1,
        )


def test_missing_fixed_frame_is_fatal_no_ready(source):
    builder = multi.WindowBuilder(
        source.local, source.storage, source.roots, evaluation_scenes=1
    )
    name = builder.selected[0]
    frame = builder.windows[name][0][0]
    (source.source / name / f"images/{frame}.jpg").unlink()
    with pytest.raises(ValueError, match="source audit failed"):
        build(source)
    assert not (source.base / "multi-a/ready.json").exists()
    report = multi.read_json(source.base / "multi-0/report.json")["report"]
    assert report["failures"][0]["kind"] == "fatal_window_error"


def test_large_parent_record_compacts_and_reuses_passed_audits(source, capsys):
    manifest = multi.read_json(source.local / multi.MANIFEST)
    desc = next(s for s in manifest["scenes"] if s["split"] == "train")
    path = source.local / "manifests" / desc["record_path"]
    base = multi.read_json(path)

    def pretty_bytes(value):
        return (
            json.dumps(value, indent=2, ensure_ascii=False)
            .replace("\n", os.linesep)
            .encode()
        )

    # Fit a realistic long sequence just below the legacy reader limit.
    probe = large_scene(base, 4000)
    count = int(4000 * RECORD_LIMIT * 0.98 / len(pretty_bytes(probe)))
    record = large_scene(base, count)
    windows = four_view_windows(record)
    derived = dict(record, training_windows=windows)
    assert len(pretty_bytes(record)) < RECORD_LIMIT < len(pretty_bytes(derived))
    atomic_json(path, record)
    desc.update(
        {key: record[key] for key in ("frames", "source_indices", "pair_count")}
    )
    desc.update(record_bytes=path.stat().st_size, record_sha256=multi.sha256(path))
    atomic_json(source.local / multi.MANIFEST, manifest)
    bundle = multi.read_json(source.local / "bundle.json")
    for item in bundle["files"]:
        item["sha256"] = multi.sha256(source.local / item["path"])
    atomic_json(source.local / "bundle.json", bundle)
    options = {
        "resolution": (40, 48),
        "content_resolution": (32, 40),
        "backend": "local",
    }
    parent = ScanNetPPOnline(source.local / multi.MANIFEST, "train", views=2, **options)
    assert parent._scene_record(desc) == record

    def old_write(output, value):
        atomic_json(output, value)
        return {
            "record_bytes": output.stat().st_size,
            "record_sha256": multi.sha256(output),
        }

    # Reproduce the exact cluster failure after all geometry receipts passed.
    with (
        patch.object(multi, "write_four_view_record", side_effect=old_write),
        pytest.raises(
            ValueError, match=f"Invalid ScanNet\\+\\+ record descriptor: {desc['id']}"
        ),
    ):
        build(source, attempt="old-writer", timeout=60)
    assert not (source.base / "multi-a/ready.json").exists()
    assert not (source.base / "multi-b/ready.json").exists()

    # A fresh attempt/topology uses existing success receipts, with no RGB reread.
    with patch.object(
        multi, "load_frame", side_effect=AssertionError("Reuse passed geometry")
    ):
        local, roots = build(source, nodes=3, attempt="compact-writer", timeout=60)
    reports = [
        multi.read_json(source.base / f"multi-{i}/report.json")["report"]
        for i in range(3)
    ]
    assert sum(report["cache_hits"] for report in reports) == len(manifest["scenes"])
    assert sum(report["computed_scenes"] for report in reports) == 0
    final_manifest = multi.read_json(local / multi.MANIFEST)
    final_desc = next(s for s in final_manifest["scenes"] if s["id"] == desc["id"])
    assert final_desc["record_bytes"] < RECORD_LIMIT
    reader = ScanNetPPOnline(
        local / multi.MANIFEST, "train", views=4, window_policy=POLICY, **options
    )
    assert reader._scene_record(final_desc) == derived
    ready = multi.read_json(source.base / "multi-a/ready.json")
    assert ready == multi.read_json(source.base / "multi-b/ready.json")
    for root in roots:
        published = Path(root) / ready["snapshot"] / "manifests" / desc["record_path"]
        assert multi.sha256(published) == final_desc["record_sha256"]
    events = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if '"event": "four_view_record_compacted"' in line
    ]
    assert len(events) == 1
    assert events[0]["pretty_bytes"] > RECORD_LIMIT > events[0]["compact_bytes"]


def test_failed_geometry_keeps_all_windows_directions_and_retries(source):
    builder = multi.WindowBuilder(
        source.local, source.storage, source.roots, evaluation_scenes=1
    )
    name = builder.selected[0]
    frame_id = builder.windows[name][0][0]
    load_frame = multi.load_frame

    def corrupt(*args, **kwargs):
        frame = load_frame(*args, **kwargs)
        if args[2] == name and args[3]["frame_name"] == frame_id:
            frame["depth"] = frame["depth"] * 0.5
        return frame

    with (
        patch.object(multi, "load_frame", side_effect=corrupt),
        pytest.raises(ValueError, match="source audit failed"),
    ):
        build(source)
    local = source.base / "multi-0"
    report = multi.read_json(local / "report.json")["report"]
    failure = report["failures"][0]
    assert failure["scene_id"] == name
    details = failure["diagnostics"]
    assert details["protocol"] == multi.PROTOCOL
    assert len(details["geometry"]) == 4
    assert all(len(w["directions"]) == 12 for w in details["geometry"])
    failed = [
        d for w in details["geometry"] for d in w["directions"] if not d["passed"]
    ]
    assert failed and any(
        "free_space_violation" in d["failure_reasons"] for d in failed
    )
    assert all(d["source_frame_id"] != d["target_frame_id"] for d in failed)
    for mirror in ("multi-a", "multi-b"):
        root = source.base / mirror
        assert not (root / "ready.json").exists()
        path = root / f"window-diagnostics/{details['recipe_sha256']}/{name}.json"
        assert multi.read_json(path) == details
        assert not (
            root / f"window-cache/{details['recipe_sha256']}/{name}.json"
        ).exists()
    assert multi.read_json(local / f"window-diagnostics/{name}.json") == details
    # A failed audit never becomes a successful cache entry. A later attempt
    # really reads the affected fixed frames again and can publish only on pass.
    with patch.object(multi, "load_frame", wraps=load_frame) as loader:
        local, _ = build(source)
    assert loader.call_count == 16
    multi.validate_payload(local, builder.recipe)


def test_staging_rejects_old_geometry_recipe(source):
    local, _ = build(source)
    recipe = multi.read_json(local / "source/recipe.json")
    recipe["schema"] = "fvtr-scannetpp-multiframe-recipe-v1"
    with pytest.raises(ValueError, match="Unsupported four-view visibility recipe"):
        multi.validate_payload(local, recipe)


def test_no_cliques_publish_coverage_failure_without_relaxing_policy(source):
    with (
        patch.object(multi, "windows_for_policy", return_value=[]),
        pytest.raises(ValueError, match="coverage insufficient"),
    ):
        build(source)
    assert not (source.base / "multi-a/ready.json").exists()
    report = multi.read_json(source.base / "multi-0/quality_gate.json")
    assert report["coverage"]["train"]["fraction"] == 0
    assert all(r["exclusion"] == "no_four_view_clique" for r in report["scenes"])


def test_parent_staging_never_reaudits_source_and_checks_pin(source):
    with (
        patch.object(
            multi, "PARENT_MANIFEST_SHA", multi.sha256(source.local / multi.MANIFEST)
        ),
        patch.object(multi.parent, "make_recipe", return_value=source.recipe),
        patch.object(
            multi.parent, "audit_shard", side_effect=AssertionError("No re-audit")
        ),
    ):
        restored = multi.stage_parent(
            source.base / "parent-restored", source.roots, "local"
        )
        assert multi.sha256(restored / multi.MANIFEST) == multi.sha256(
            source.local / multi.MANIFEST
        )
    with pytest.raises(ValueError, match="parent manifest differs"):
        multi.stage_parent(source.local, source.roots, "local")


def test_sealed_windows_reject_tampering_and_config_pins(source):
    local, _ = build(source)
    spec = importlib.util.spec_from_file_location(
        "prepare_multi", ROOT / "scripts/prepare_multiframe_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config_path = source.base / "config.yaml"
    module.write_config(
        ROOT / "configs/scannetpp_multiframe_v14.yaml", config_path, local
    )
    cfg = yaml.safe_load(config_path.read_text())
    assert cfg["evaluation"]["expected_data"]["window_sha256"] == multi.sha256(
        local / multi.WINDOWS[4]
    )
    assert cfg["data"]["views"] == 4 and cfg["model"]["scene_parallel_size"] == 1
    win = multi.read_json(local / multi.WINDOWS[2])
    win["windows"][0]["frame_ids"].reverse()
    atomic_json(local / multi.WINDOWS[2], win)
    with pytest.raises(ValueError, match="nested windows"):
        multi.validate_payload(local, multi.read_json(local / "source/recipe.json"))


def test_full_launcher_capacity_gate_then_train_then_measure(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    shutil.copyfile(ROOT / "scripts/cluster/train_multiframe_v14.sh", script)
    env["TEST_INPUTS"] = (tmp_path / "input-roots").as_posix()
    (script.parent / "train_baseline.sh").write_text(
        'echo "train:$RESUME:$STOP_AFTER:$SCANNET_MULTIFRAME_PREPARE" >> "$TEST_EVENTS"\n'
        'printf "%s\\n" "$FVTR_EXPERIMENT" "$EXPERIMENT_URL" "$EXPERIMENT_MIRROR_URL" > "$TEST_INPUTS"\n'
    )
    (script.parent / "measure_multiframe_v14.sh").write_text(
        'echo "measure:$SOURCE_RUN_NAME:$MEASURE_ID" >> "$TEST_EVENTS"\n'
    )
    env.update(RUN_NAME="scannetpp_multiframe_v14_test")
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    input_roots = Path(env["TEST_INPUTS"]).read_text().splitlines()
    assert len(input_roots) == 3 and all(
        p.endswith("/scannetpp_multiframe_v14_visibility_v2") for p in input_roots
    )
    assert events == [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
        "measure:scannetpp_multiframe_v14_test:test",
        "complete:",
        "report:",
    ]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["train:0:64:1", "gate:64"]
    Path(env["TEST_EVENTS"]).unlink()
    env["FAIL_ACTION"] = "gate:1000"
    result, events = invoke(script, env)
    assert result.returncode == 19
    assert events[-1] == "report:" and not any(e.startswith("measure:") for e in events)


def test_v14_model_and_budget_are_explicit():
    old = yaml.safe_load(
        (ROOT / "configs/scannetpp_recovery_v13_late.yaml").read_text()
    )
    cfg = yaml.safe_load((ROOT / "configs/scannetpp_multiframe_v14.yaml").read_text())
    assert cfg["model"] == old["model"]
    train = dict(cfg["train"])
    assert train.pop("encoder_activation_checkpointing") is True
    assert train.pop("depth_head_activation_checkpointing") is True
    assert train == old["train"]
    assert cfg["initialization"]["expected_source_sha256"].startswith("c5760cd3")
    assert (
        cfg["evaluation"]["expected_data"] == {}
    )  # Direct launch fails until inputs are sealed.
    assert [r["views"] for r in cfg["evaluation"]["additional"]] == [2, 1]


def test_shared_measurement_prepares_inputs_under_all_card_keepalive(tmp_path):
    case = launcher_fixtures.MeasurementLauncherTest()
    script = case.prepare(tmp_path)
    shutil.copyfile(ROOT / "scripts/cluster/measure_multiframe_v14.sh", script)
    (tmp_path / "scripts/prepare_multiframe_inputs.py").write_text(
        launcher_fixtures.STUB
    )
    env = case.environment(
        tmp_path,
        SOURCE_RUN_NAME="scannetpp_multiframe_v14_test",
        MEASURE_ID="test",
        MEASURE_RUN_BASE=(tmp_path / "runs").as_posix(),
        SCANNET_PARENT_CACHE=(tmp_path / "parent").as_posix(),
        SOURCE_SHA256="stale",
        FULL_INIT_SOURCE_ROOT="stale",
        RECOVERY_PROBE_PREPARE="1",
        SCANNET_PREPARE="1",
    )
    events = case.run_launcher(script, env)
    wrappers = case.named(events, "run_cpu_job.py")
    assert len(wrappers) == 4
    assert all(case.option(row["args"], "--devices") == "8" for row in wrappers)
    prepare = case.named(events, "prepare_multiframe_inputs.py")[0]["args"]
    roots = [prepare[i + 1] for i, arg in enumerate(prepare) if arg == "--root"]
    assert len(roots) == 2 and all(
        p.endswith("/scannetpp_multiframe_v14_visibility_v2") for p in roots
    )
    assert case.option(prepare, "--nodes") == "3"
    assert case.option(prepare, "--node-rank") == "1"
    assert case.option(prepare, "--config-output").endswith(
        "/scannetpp_multiframe_v14.yaml"
    )
    receipt = case.named(events, "prepare_inference_checkpoint.py")[0]
    assert "--expected-sha256" not in receipt["args"]
    launch = case.named(events, "launch_distributed.py")[0]
    assert launch["environment"]["RUN_NAME"] == "measure_multiframe_v14_test"
    assert "--timing-only" in launch["args"]
    assert case.option(launch["args"], "--output-tasks") == "depth_camera_points"


def test_four_view_review_includes_nested_before_after_results(tmp_path):
    from test_mvs_report import make_run

    from fvtr.io.storage import Storage
    from fvtr.training.mvs_report import build_report

    run = make_run(tmp_path / "run", "scannetpp", views=4)
    with (run / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        for phase in ("val_2v", "val_1v"):
            for step in (0, 1000):
                stream.write(
                    "\n"
                    + json.dumps({"step": step, "phase": phase, "depth_absrel": 0.07})
                )
    summary = build_report(Storage("local"), [str(run)], tmp_path / "review")
    page = (tmp_path / "review/report.html").read_text(encoding="utf-8")
    assert "4帧重建微调" in page and "嵌套 2v 验证" in page and "嵌套 1v 验证" in page
    assert len(summary["extra_evaluations"]) == 4
    assert "HR2 初始化" not in page
