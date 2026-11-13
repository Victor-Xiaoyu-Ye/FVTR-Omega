"""Fixed scientific cases, minimal staging, and fail-closed evaluation collection."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage
from fvtr.paper_eval import results, staging, study


@pytest.mark.parametrize("exit_code,has_receipt", [(0, True), (-11, True), (0, False)])
def test_native_worker_exit_is_checked_even_after_saving_success(
    tmp_path, exit_code, has_receipt
):
    import paper_matrix_suite as suite

    path = tmp_path / "result.json"
    if has_receipt:
        atomic_json(
            path, {"replica": 2, "status": "complete", "rows": [{"sample_index": 2}]}
        )
    suite.record_process_exit(tmp_path, 2, exit_code, "worker")
    result = json.loads(path.read_text())
    assert result["status"] == (
        "complete" if exit_code == 0 and has_receipt else "failed"
    )
    if exit_code != 0:
        assert result["process_exit_code"] == exit_code
        assert result["rows"] == [{"sample_index": 2}]


@pytest.mark.parametrize("nodes", [1, 3, 8, 15])
def test_plan_covers_all_45_cases_without_splitting_model_comparisons(nodes):
    plan = study.matrix(nodes)
    expected = {
        (height, width, views, model)
        for height, width in [(584, 876), (876, 1314), (1168, 1752)]
        for views in [1, 2, 4, 8, 16]
        for model in ["ours", "omega", "da3"]
    }
    assigned = [
        (case["content_hw"][0], case["content_hw"][1], case["views"], model)
        for case in plan["cases"]
        for model in case["models"]
    ]
    assert len(assigned) == len(set(assigned)) == 45
    assert set(assigned) == expected
    assert len({c["id"] for c in plan["cases"]}) == 15
    assert {c["node"] for c in plan["cases"]} == set(range(nodes))
    for case in plan["cases"]:
        assert len(case["models"]) == 3
        assert 0 <= case["node"] < nodes
    largest = next(
        c for c in plan["cases"] if c["content_hw"] == [1168, 1752] and c["views"] == 16
    )
    assert plan["extra_sp8_case"] == largest["id"]
    assert plan["extra_sp8_node"] == largest["node"]
    assert plan == study.matrix(nodes)
    # Changing topology must not change the evaluation cases or source model.
    assert plan["windows_per_case"] == 48
    assert plan["checkpoint_sha256"] == (
        "289986c8b53a1bd8e58d5cccece3dc4a2a0b09923d7a35d7ca8793501e012fb8"
    )


@pytest.mark.parametrize("nodes", [0, 16, -1, True, 8.0, "8"])
def test_plan_rejects_invalid_topology(nodes):
    with pytest.raises(ValueError):
        study.matrix(nodes)


def test_window_specs_keep_independent_sealed_manifests_and_no_mutable_aliases():
    for views in (1, 2, 4, 8, 16):
        spec = study.input_spec(views)
        assert set(spec["files"]) == {
            "manifests/scannetpp.json",
            f"manifests/scannetpp_eval_{views}v.json",
        }
        assert all(len(value) == 64 for value in spec["files"].values())
        original = copy.deepcopy(spec)
        spec["files"].clear()
        assert study.input_spec(views) == original
    assert study.input_spec(16)["files"]["manifests/scannetpp.json"] == (
        "b3459c06ac1f714214bdd50a1eef059c84683b11e75e48c14c3bc968563d58e1"
    )
    with pytest.raises(ValueError):
        study.input_spec(3)


def sealed_fixture(tmp_path, monkeypatch, *, locator=False):
    owner = tmp_path / "owner"
    root = owner / "fvtr_omega/dependencies/experiments/test-sealed"
    snapshot = root / "snapshots" / ("a" * 64)
    scenes = []
    for split, count in (("train", 2), ("val", 12)):
        for i in range(count):
            scene_id = f"{split}{i:02d}"
            name = f"records/{scene_id}.json"
            record = snapshot / "manifests" / name
            if split == "val":
                atomic_json(record, {"id": scene_id, "frames": [], "windows": []})
            # Missing training records and raw assets are intentional: evaluation
            # staging must never request them or replay their geometry audit.
            scenes.append(
                {
                    "id": scene_id,
                    "split": split,
                    "record_path": name,
                    "record_sha256": sha256(record) if split == "val" else "f" * 64,
                }
            )
    manifest = snapshot / "manifests/scannetpp.json"
    windows = snapshot / "manifests/scannetpp_eval_16v.json"
    atomic_json(manifest, {"scenes": scenes})
    atomic_json(windows, {"windows": [{"scene_id": "val00", "frame_ids": []}]})
    spec = {
        "experiment": "test-sealed",
        "bundle": None if locator else "a" * 64,
        "files": {
            p.relative_to(snapshot).as_posix(): sha256(p) for p in (manifest, windows)
        },
    }
    atomic_json(
        root / "ready.json",
        {"bundle_sha256": "a" * 64, "snapshot": "snapshots/" + "a" * 64},
    )
    monkeypatch.setattr(staging, "input_spec", lambda views: copy.deepcopy(spec))
    return owner, snapshot, spec


@pytest.mark.parametrize("locator", [False, True])
def test_staging_reads_only_twelve_validation_records_and_reuses_checked_cache(
    tmp_path, monkeypatch, locator
):
    owner, snapshot, _ = sealed_fixture(tmp_path, monkeypatch, locator=locator)
    cache = tmp_path / "cache"
    touched = []
    real_copy = Storage.copy

    def tracking_copy(storage, source, destination):
        touched.append(Path(source).relative_to(snapshot).as_posix())
        return real_copy(storage, source, destination)

    monkeypatch.setattr(Storage, "copy", tracking_copy)
    receipt = staging.stage_windows(cache, str(owner), 16, "local")
    assert receipt["source_audit_rerun"] is False
    assert set(touched) == {
        "manifests/scannetpp.json",
        "manifests/scannetpp_eval_16v.json",
    } | {f"manifests/records/val{i:02d}.json" for i in range(12)}
    assert len(touched) == 14
    assert not list((cache / "test-sealed/manifests/records").glob("train*"))
    # Local reuse still hashes every payload; no remote copy/SDK is required.
    monkeypatch.setattr(
        Storage, "copy", lambda *a: pytest.fail("unexpected remote read")
    )
    monkeypatch.setattr(
        Storage, "read_control", lambda *a, **k: pytest.fail("unexpected locator read")
    )
    assert staging.stage_windows(cache, str(owner), 16, "local") == receipt


@pytest.mark.parametrize(
    "name", ["scannetpp.json", "scannetpp_eval_16v.json", "records/val03.json"]
)
def test_staging_rejects_changed_manifest_window_or_record_bytes(
    tmp_path, monkeypatch, name
):
    owner, snapshot, _ = sealed_fixture(tmp_path, monkeypatch)
    (snapshot / "manifests" / name).write_text('{"replaced":true}', encoding="utf-8")
    with pytest.raises(OSError, match="SHA256 mismatch"):
        staging.stage_windows(tmp_path / "cache", str(owner), 16, "local")


def test_staging_repairs_corrupt_local_record_from_the_pinned_source(
    tmp_path, monkeypatch
):
    owner, _, _ = sealed_fixture(tmp_path, monkeypatch)
    receipt = staging.stage_windows(tmp_path / "cache", str(owner), 16, "local")
    record = Path(receipt["local"]) / "manifests/records/val02.json"
    expected = record.read_bytes()
    record.write_text('{"different":true}', encoding="utf-8")
    staging.stage_windows(tmp_path / "cache", str(owner), 16, "local")
    assert record.read_bytes() == expected


def test_mutable_locator_cannot_change_the_pinned_manifest(tmp_path, monkeypatch):
    owner, snapshot, _ = sealed_fixture(tmp_path, monkeypatch, locator=True)
    atomic_json(
        snapshot.parent.parent / "ready.json",
        {"bundle_sha256": "a" * 64, "snapshot": "snapshots/" + "b" * 64},
    )
    with pytest.raises(ValueError, match="locator"):
        staging.stage_windows(tmp_path / "cache", str(owner), 16, "local")


@pytest.mark.parametrize("record_path", ["../outside.json", "records/train00.json"])
def test_staging_rejects_record_path_outside_the_named_validation_scene(
    tmp_path, monkeypatch, record_path
):
    owner, snapshot, spec = sealed_fixture(tmp_path, monkeypatch)
    path = snapshot / "manifests/scannetpp.json"
    manifest = json.loads(path.read_text())
    next(scene for scene in manifest["scenes"] if scene["split"] == "val")[
        "record_path"
    ] = record_path
    atomic_json(path, manifest)
    spec["files"]["manifests/scannetpp.json"] = sha256(path)
    with pytest.raises(ValueError, match="record path"):
        staging.stage_windows(tmp_path / "cache", str(owner), 16, "local")


def test_prepare_rejects_another_final_checkpoint_before_loading_weights(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(staging, "prepare_dependencies", lambda *a: {"verified": True})
    monkeypatch.setattr(staging, "stage_windows", lambda *a: {"verified": True})
    hashes = dict(
        zip(
            ("fastvithd_apple.safetensors", "vggt_omega_1b_416_reproduce.pt"),
            (study.BASE_HASHES["encoder_sha256"], study.BASE_HASHES["omega_sha256"]),
        )
    )
    monkeypatch.setattr(staging, "sha256", lambda p: hashes[Path(p).name])
    owner = tmp_path / "owner"
    atomic_json(
        owner / "fvtr_omega/runs" / study.SOURCE_RUN / "final.json",
        {
            "schema": "fvtr-checkpoint-v1",
            "step": 4096,
            "bytes": 1,
            "path": "checkpoints/wrong.pt",
            "sha256": "0" * 64,
            "contract_sha256": study.CONTRACT_SHA,
        },
    )
    with pytest.raises(OSError, match="Checkpoint differs from requested SHA256"):
        staging.prepare(
            tmp_path / "cache", tmp_path / "deps", str(owner), [16], "local"
        )


def reports():
    return [
        {
            "replica": replica,
            "status": "complete",
            "model": "ours",
            "model_identity": {"sha256": study.CHECKPOINT_SHA},
            "views": 16,
            "content_hw": [1168, 1752],
            "window_sha256": "a" * 64,
            "environment": {"device_name": "Ascend910B1", "device": replica},
            "timing": [{"sample_index": replica, "p50_ms": 100.0 + replica}],
            "rows": [
                {
                    "sample_index": i,
                    "scene_id": f"scene{i // 4}",
                    "frame_ids": [f"frame{i}"],
                    "prediction_to_metric_scale": 2.0,
                    "depth_absrel": i / 100,
                    "cloud": {"fscore_1cm": 0.8},
                }
                for i in range(replica, 48, 8)
            ],
        }
        for replica in range(8)
    ]


def test_summary_requires_all_samples_and_keeps_per_window_cloud_evidence():
    rows = reports()
    combined = results.summarize(rows)
    assert combined["status"] == "complete"
    assert combined["sample_count"] == 48 and combined["scene_count"] == 12
    assert combined["quality"] == {"depth_absrel": pytest.approx(0.235)}
    assert len(combined["timing"]) == 8
    assert combined["replicas"][0]["rows"][0]["cloud"] == {"fscore_1cm": 0.8}


@pytest.mark.parametrize(
    "defect",
    ["missing_replica", "duplicate_replica", "missing_sample", "duplicate_sample"],
)
def test_summary_rejects_incomplete_or_duplicate_coverage(defect):
    rows = reports()
    if defect == "missing_replica":
        rows.pop()
    elif defect == "duplicate_replica":
        rows[-1]["replica"] = 0
    elif defect == "missing_sample":
        rows[-1]["rows"].pop()
    else:
        rows[-1]["rows"][-1]["sample_index"] = 0
    with pytest.raises(ValueError):
        results.summarize(rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("model", "omega"),
        ("model_identity", {"sha256": "b" * 64}),
        ("views", 8),
        ("content_hw", [584, 876]),
        ("window_sha256", "b" * 64),
    ],
)
def test_summary_rejects_mixed_checkpoint_or_input_protocol(key, value):
    rows = reports()
    rows[-1][key] = value
    with pytest.raises(ValueError, match="identity"):
        results.summarize(rows)


@pytest.mark.parametrize("status", ["running", "passed", "capacity_limited", "", None])
def test_summary_rejects_unknown_status_instead_of_promoting_it(status):
    rows = reports()
    rows[-1]["status"] = status
    with pytest.raises(ValueError):
        results.summarize(rows)


def test_failure_and_capacity_limit_remain_distinct_with_no_partial_quality():
    rows = reports()
    rows[3].update(status="capacity_limit", error="NPU device out of memory")
    result = results.summarize(rows)
    assert result["status"] == "capacity_limit"
    assert result["quality"] is None and result["timing"] is None
    rows[1].update(status="failed", error="Corrupt geometry / OBS unavailable")
    result = results.summarize(rows)
    assert result["status"] == "failed"
    assert result["quality"] is None and result["timing"] is None
    assert {item["replica"] for item in result["errors"]} == {1, 3}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_summary_rejects_nonfinite_quality(value):
    rows = reports()
    rows[0]["rows"][0]["depth_absrel"] = value
    with pytest.raises(ValueError):
        results.summarize(rows)


def test_summary_rejects_missing_metric_instead_of_dropping_the_column():
    rows = reports()
    del rows[0]["rows"][0]["depth_absrel"]
    with pytest.raises(ValueError):
        results.summarize(rows)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "wrong_window"])
def test_independent_timings_require_each_replicas_first_fixed_window(defect):
    rows = reports()
    if defect == "missing":
        rows[2]["timing"].clear()
    elif defect == "duplicate":
        rows[2]["timing"] *= 2
    else:
        rows[2]["timing"][0]["sample_index"] = 10
    with pytest.raises(ValueError, match="time its first fixed window"):
        results.summarize(rows)


def test_sp_timing_requires_all_common_windows_on_every_rank():
    rows = reports()
    for row in rows:
        row["timing"] = [{"sample_index": i, "p50_ms": 100.0} for i in range(8)]
    summary = results.summarize(rows, timing_only=True)
    assert summary["quality"] is None
    assert len(summary["timing"]) == 8
    rows[7]["timing"].pop()
    with pytest.raises(ValueError, match="eight common timing windows"):
        results.summarize(rows, timing_only=True)


@pytest.mark.parametrize(
    "key,value", [("model", "omega"), ("views", 8), ("content_hw", [584, 876])]
)
def test_publication_rejects_consistent_but_wrong_cell_reports(
    tmp_path, monkeypatch, key, value
):
    rows = reports()
    for row in rows:
        row[key] = value
        atomic_json(tmp_path / f"replica{row['replica']}" / "result.json", row)
    identity = {"model": "ours", "case": {"views": 16, "content_hw": [1168, 1752]}}
    monkeypatch.setattr(
        results,
        "Publisher",
        lambda *a, **k: pytest.fail("must reject before publishing"),
    )
    with pytest.raises(ValueError, match="differs from requested cell"):
        results.publish_cell(tmp_path, ["owner", "platform"], identity)
    assert not (tmp_path / "cell.json").exists()


def test_node_execution_keeps_all_three_arms_on_the_assigned_node(
    tmp_path, monkeypatch
):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import paper_matrix_suite as suite

    node = 1  # The extra SP8 benchmark lives on node0.
    args = SimpleNamespace(
        nodes=8,
        node_rank=node,
        local=str(tmp_path / "local"),
        cache="cache",
        deps="deps",
        owner="owner",
        da3_bundle="da3",
        da3_root="da3-weights",
        warmup=10,
        iterations=50,
        resume=0,
        campaign="test",
        attempt="fresh-attempt",
        owner_run="mirror",
        output_run="platform",
        wait_timeout=60,
    )
    calls, cpu_calls = [], []
    monkeypatch.setattr(suite, "source_identity", lambda: "a" * 64)
    monkeypatch.setattr(
        suite, "cpu", lambda a, label, command, **k: cpu_calls.append((label, command))
    )
    monkeypatch.setattr(
        suite, "workers", lambda a, case, model, out: calls.append((case["id"], model))
    )
    suite.execute(args)
    cases = [case for case in study.matrix(8)["cases"] if case["node"] == node]
    assert calls == [
        (case["id"], model) for case in cases for model in ("ours", "omega", "da3")
    ]
    assert cpu_calls[0][0] == "prepare"
    assert cpu_calls[-1][0] == "collect"
    assert cpu_calls[-1][1][cpu_calls[-1][1].index("--attempt") + 1] == "fresh-attempt"
    assert {
        int(v) for v in cpu_calls[0][1][cpu_calls[0][1].index("--views") + 1 :]
    } == {case["views"] for case in cases}
    assert json.loads((tmp_path / "local/node.json").read_text())["cells"] == [
        f"{case_id}_{model}" for case_id, model in calls
    ]


def test_restarted_node_republishes_completed_sp1_and_sp8_without_model_work(
    tmp_path, monkeypatch
):
    import paper_matrix_suite as suite

    plan = study.matrix(8)
    plan.update(source_sha256="a" * 64, warmup=10, iterations=50)
    args = SimpleNamespace(
        nodes=8,
        node_rank=0,
        local=str(tmp_path),
        cache="cache",
        deps="deps",
        owner="owner",
        da3_bundle="da3",
        da3_root="weights",
        warmup=10,
        iterations=50,
        resume=1,
        campaign="test",
        attempt="retry",
        owner_run="mirror",
        output_run="platform",
        wait_timeout=60,
    )
    expected = []
    for case in plan["cases"]:
        if case["node"] != 0:
            continue
        for model in [
            *case["models"],
            *(["ours_sp8"] if case["id"] == plan["extra_sp8_case"] else []),
        ]:
            name = case["id"] + "_" + model
            identity = {
                "plan_sha256": study.digest(plan),
                "case": case,
                "model": model,
                "schema": plan["schema"],
                "campaign": args.campaign,
            }
            atomic_json(
                tmp_path / "cells" / name / "cell.json",
                {"identity": identity, "status": "complete"},
            )
            expected.append(name)
    cpu_labels = []
    monkeypatch.setattr(suite, "source_identity", lambda: "a" * 64)
    monkeypatch.setattr(
        suite, "cpu", lambda a, label, command, **k: cpu_labels.append(label)
    )
    monkeypatch.setattr(suite, "workers", lambda *a, **k: pytest.fail("must reuse SP1"))
    monkeypatch.setattr(
        suite.subprocess, "Popen", lambda *a, **k: pytest.fail("must reuse SP8")
    )
    suite.execute(args)
    assert cpu_labels[0] == "restore" and cpu_labels[-1] == "collect"
    assert "publish-sp8" in cpu_labels
    assert set(json.loads((tmp_path / "node.json").read_text())["cells"]) == set(
        expected
    )
