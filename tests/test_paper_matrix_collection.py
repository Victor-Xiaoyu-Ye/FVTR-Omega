"""Matched timing, immutable remote reuse and real local dual-publication checks."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_matrix_collect as collector
import paper_matrix_restore as restore

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.paper_eval import results, study


def replica_reports(model="ours", views=16, content_hw=(1168, 1752), latency=0.01):
    rows = []
    for replica in range(8):
        environment = {
            "device": f"npu:{replica}",
            "device_name": "Ascend910B1",
            "torch": "2.7.1+cpu",
            "torch_npu": "2.7.1",
            "python": "3.11.13",
            "allocator": {},
        }
        timing = {
            "sample_index": replica,
            "scene_id": f"scene{replica // 4}",
            "warm_seconds": {"p50": latency * (replica + 1)},
            "warmup": 1,
            "iterations": 1,
            "precision": "bf16",
            "output_tasks": "depth_camera_points",
        }
        rows.append(
            {
                "replica": replica,
                "status": "complete",
                "model": model,
                "model_identity": model + "-weights",
                "views": views,
                "content_hw": list(content_hw),
                "window_sha256": "a" * 64,
                "environment": environment,
                "timing": [timing],
                "rows": [
                    {
                        "sample_index": i,
                        "scene_id": f"scene{i // 4}",
                        "frame_ids": [f"frame_{i}_{v}" for v in range(views)],
                        "depth_absrel": 0.04,
                        "depth_edge_absrel": 0.12,
                        "pose_joint_errors_deg": [0.1, 0.2],
                        "pose_auc_5": 0.97,
                        "prediction_to_metric_scale": 2.0,
                    }
                    for i in range(replica, 48, 8)
                ],
            }
        )
    return rows


def cell(plan, case, model, campaign="campaign", *, latency=0.01):
    rows = replica_reports(model, case["views"], case["content_hw"], latency)
    summary = results.summarize(rows)
    identity = {
        "plan_sha256": study.digest(plan),
        "case": case,
        "model": model,
        "schema": plan["schema"],
        "campaign": campaign,
    }
    return dict(identity=identity, **summary)


def sp_cell(plan, campaign="campaign"):
    case = next(c for c in plan["cases"] if c["id"] == plan["extra_sp8_case"])
    rows = replica_reports("ours_sp8", case["views"], case["content_hw"])
    for row in rows:
        row.update(
            model_identity=study.CHECKPOINT_SHA,
            scene_parallel_size=8,
            window_sha256=study.input_spec(16)["files"][
                "manifests/scannetpp_eval_16v.json"
            ],
            rows=[],
            timing=[
                {
                    "sample_index": i,
                    "scene_id": f"scene{i // 4}",
                    "warm_seconds": {"p50": 0.01},
                }
                for i in range(8)
            ],
        )
    identity = {
        "plan_sha256": study.digest(plan),
        "case": case,
        "model": "ours_sp8",
        "schema": plan["schema"],
        "campaign": campaign,
    }
    return dict(identity=identity, **results.summarize(rows, timing_only=True))


def test_comparison_uses_mean_of_matched_window_device_quantiles():
    ours = results.summarize(replica_reports(latency=0.01))
    baseline = results.summarize(replica_reports("omega", latency=0.025))
    value = results.comparison(ours, baseline)
    assert value["status"] == "matched"
    assert value["speedup"] == pytest.approx(2.5)
    assert value["ours_p50_mean_ms"] == pytest.approx(45.0)
    assert value["reference_p50_mean_ms"] == pytest.approx(112.5)


def test_hardware_mismatch_keeps_quality_but_suppresses_all_speedup_claims():
    ours = results.summarize(replica_reports())
    ref_rows = replica_reports("omega", latency=0.02)
    ref_rows[7]["environment"]["device_name"] = "Ascend910B2"
    baseline = results.summarize(ref_rows)
    value = results.comparison(ours, baseline)
    assert value["status"] == "quality_only_hardware_differs"
    assert value["speedup"] is None
    assert (
        value.get("ours_p50_mean_ms") is None
        and value.get("reference_p50_mean_ms") is None
    )
    assert value["ours_quality"] == ours["quality"]
    assert value["reference_quality"] == baseline["quality"]


@pytest.mark.parametrize(
    "defect",
    ["window_sha", "frame_order", "scene", "resolution", "views", "replica_count"],
)
def test_comparison_rejects_mismatched_input_or_incomplete_replica_evidence(defect):
    ours = results.summarize(replica_reports())
    baseline = results.summarize(replica_reports("omega", latency=0.02))
    first = baseline["replicas"][0]
    if defect == "window_sha":
        first["window_sha256"] = "b" * 64
    elif defect == "frame_order":
        first["rows"][0]["frame_ids"].reverse()
    elif defect == "scene":
        first["rows"][0]["scene_id"] = "another-scene"
    elif defect == "resolution":
        for row in baseline["replicas"]:
            row["content_hw"] = [584, 876]
    elif defect == "views":
        for row in baseline["replicas"]:
            row["views"] = 8
    else:
        baseline["replicas"].pop()
    with pytest.raises(ValueError):
        results.comparison(ours, baseline)


@pytest.mark.parametrize("status", ["failed", "capacity_limit"])
def test_comparison_never_treats_failed_or_capacity_limited_cell_as_fast(status):
    ours = results.summarize(replica_reports())
    reference = results.summarize(replica_reports("omega"))
    reference["status"] = status
    value = results.comparison(ours, reference)
    assert value["status"] == "unavailable" and value.get("speedup") is None


@pytest.mark.parametrize("path", ["pose", "cloud", "scale"])
def test_summary_rejects_nonfinite_nested_geometry_evidence(path):
    rows = replica_reports()
    if path == "pose":
        rows[0]["rows"][0]["pose_joint_errors_deg"][0] = float("nan")
    elif path == "cloud":
        for row in rows:
            for sample in row["rows"]:
                sample["extra_cloud"] = {"distances": [0.1, 0.2]}
        rows[0]["rows"][0]["extra_cloud"]["distances"][1] = float("inf")
    else:
        rows[0]["rows"][0]["prediction_to_metric_scale"] = float("nan")
    with pytest.raises(ValueError):
        results.summarize(rows)


def test_optional_metric_with_one_undefined_window_is_not_silently_removed():
    rows = replica_reports()
    rows[0]["rows"][0]["depth_edge_absrel"] = None
    try:
        value = results.summarize(rows)
    except ValueError:
        return  # Strict rejection is also safe; silent column loss is not.
    assert "depth_edge_absrel" in value["quality"]
    assert value["quality"]["depth_edge_absrel"] == pytest.approx(0.12)
    counts = value.get("metric_window_counts", {})
    assert counts.get("depth_edge_absrel") == 47


def small_plan():
    plan = study.matrix(2)
    # Keep both node lanes and all three model comparisons; broad 45-cell
    # coverage is checked independently in test_paper_matrix.py.
    plan["cases"] = plan["cases"][:2]
    assert {case["node"] for case in plan["cases"]} == {0, 1}
    return plan


def store_source(tmp_path):
    plan = small_plan()
    case = next(c for c in plan["cases"] if c["node"] == 0)
    local, owner = tmp_path / "local", tmp_path / "owner"
    atomic_json(local / "plan.json", plan)
    value = cell(plan, case, "ours")
    name = case["id"] + "_ours"
    atomic_json(owner / "cells" / name / "cell.json", value)
    a = SimpleNamespace(
        local=str(local), owner_run=str(owner), campaign="campaign", node_rank=0
    )
    return a, plan, case, value, name


def test_remote_restore_rehydrates_verified_rows_and_replaces_stale_local_evidence(
    tmp_path,
):
    a, _plan, _case, value, name = store_source(tmp_path)
    out = Path(a.local) / "cells" / name
    atomic_json(out / "replica0/result.json", {"old": "must not survive"})
    restore.restore(a)
    assert json.loads((out / "cell.json").read_text()) == value
    for row in value["replicas"]:
        assert (
            json.loads((out / f"replica{row['replica']}/result.json").read_text())
            == row
        )
    assert "historical" in json.loads((out / "reuse.json").read_text())["semantics"]
    assert len(list((Path(a.local) / "cells").iterdir())) == 1


@pytest.mark.parametrize(
    "defect", ["campaign", "plan", "case", "aggregate", "model_rows", "resolution_rows"]
)
def test_remote_restore_rejects_changed_identity_or_evidence(tmp_path, defect):
    a, _plan, _case, value, name = store_source(tmp_path)
    if defect in ("campaign", "plan", "case"):
        key = {"campaign": "campaign", "plan": "plan_sha256", "case": "case"}[defect]
        value["identity"][key] = "changed"
    elif defect == "aggregate":
        value["quality"]["depth_absrel"] = 0.00001
    else:
        key, changed = (
            ("model", "omega") if defect == "model_rows" else ("content_hw", [584, 876])
        )
        for row in value["replicas"]:
            row[key] = changed
    atomic_json(Path(a.owner_run) / "cells" / name / "cell.json", value)
    with pytest.raises(ValueError):
        restore.restore(a)
    assert not (Path(a.local) / "cells" / name / "cell.json").exists()


def store_sp_source(tmp_path):
    plan = small_plan()
    # Ownership is an explicit plan field; SP8 need not share the SP1 lane.
    plan["extra_sp8_node"] = 1
    local, owner = tmp_path / "local", tmp_path / "owner"
    atomic_json(local / "plan.json", plan)
    value = sp_cell(plan)
    name = plan["extra_sp8_case"] + "_ours_sp8"
    atomic_json(owner / "cells" / name / "cell.json", value)
    a = SimpleNamespace(
        local=str(local), owner_run=str(owner), campaign="campaign", node_rank=1
    )
    return a, value, name


def test_remote_restore_reuses_completed_sp8_only_on_its_assigned_owner(tmp_path):
    a, value, name = store_sp_source(tmp_path)
    out = Path(a.local) / "cells" / name
    other = copy.copy(a)
    other.node_rank = 0
    restore.restore(other)
    assert not out.exists()
    restore.restore(a)
    assert json.loads((out / "cell.json").read_text()) == value
    assert value["quality"] is None and len(value["timing"]) == 8
    for row in value["replicas"]:
        assert (
            json.loads((out / f"replica{row['replica']}/result.json").read_text())
            == row
        )
    assert (out / "reuse.json").is_file()


@pytest.mark.parametrize(
    "defect",
    [
        "model",
        "views",
        "content_hw",
        "model_identity",
        "scene_parallel_size",
        "window_sha256",
        "missing_window",
        "aggregate_timing",
        "outer_identity",
    ],
)
def test_remote_restore_rejects_wrong_sp8_identity_or_timing(tmp_path, defect):
    a, value, name = store_sp_source(tmp_path)
    if defect == "missing_window":
        value["replicas"][7]["timing"].pop()
    elif defect == "aggregate_timing":
        # Break the saved aggregate without changing its underlying measurements.
        value["timing"] = copy.deepcopy(value["timing"])
        value["timing"][0]["warm_seconds"]["p50"] = 0.00001
    elif defect == "outer_identity":
        value["identity"]["campaign"] = "older-campaign"
    else:
        changed = {
            "model": "ours",
            "views": 8,
            "content_hw": [584, 876],
            "model_identity": "b" * 64,
            "scene_parallel_size": 4,
            "window_sha256": "b" * 64,
        }[defect]
        for row in value["replicas"]:
            row[defect] = changed
    atomic_json(Path(a.owner_run) / "cells" / name / "cell.json", value)
    with pytest.raises(ValueError):
        restore.restore(a)
    assert not (Path(a.local) / "cells" / name / "cell.json").exists()


def test_remote_restore_leaves_failed_sp8_for_retry(tmp_path):
    a, value, name = store_sp_source(tmp_path)
    value["status"] = "failed"
    atomic_json(Path(a.owner_run) / "cells" / name / "cell.json", value)
    restore.restore(a)
    assert not (Path(a.local) / "cells" / name / "cell.json").exists()


def collection_fixture(tmp_path):
    plan = small_plan()
    owner, platform = tmp_path / "owner", tmp_path / "platform"
    args = [
        SimpleNamespace(
            local=str(tmp_path / f"node{node}"),
            owner_run=str(owner),
            output_run=str(platform),
            campaign="campaign",
            node_rank=node,
            nodes=2,
            attempt="fresh",
            timeout=0,
            publish_only=node != 0,
        )
        for node in range(2)
    ]
    for a in args:
        atomic_json(Path(a.local) / "plan.json", plan)
    cells = {}
    for case in plan["cases"]:
        for model in case["models"]:
            name = case["id"] + "_" + model
            cells[name] = cell(
                plan, case, model, latency=0.01 if model == "ours" else 0.02
            )
    cells[plan["extra_sp8_case"] + "_ours_sp8"] = sp_cell(plan)
    storage = Storage("local")
    for name, value in cells.items():
        node = value["identity"]["case"]["node"]
        path = Path(args[node].local) / "cells" / name / "cell.json"
        atomic_json(path, value)
        for destination in (owner, platform):
            storage.copy(str(path), str(destination / "cells" / name / "cell.json"))
    for a in args:
        names = [
            name
            for name, value in cells.items()
            if value["identity"]["case"]["node"] == a.node_rank
        ]
        atomic_json(
            Path(a.local) / "node.json",
            {
                "status": "complete",
                "node": a.node_rank,
                "plan_sha256": study.digest(plan),
                "cells": names,
            },
        )
    return args, plan, cells


def test_complete_local_collection_dual_publishes_identical_report_and_comparisons(
    tmp_path,
):
    args, _plan, cells = collection_fixture(tmp_path)
    collector.main(args[1])
    collector.main(args[0])
    suffix = Path("attempts/fresh/report/matrix.json")
    owner = (Path(args[0].owner_run) / suffix).read_bytes()
    assert owner == (Path(args[0].output_run) / suffix).read_bytes()
    report = json.loads(owner)
    assert report["status"] == "complete" and set(report["cells"]) == set(cells)
    assert len(report["comparisons"]) == 4
    assert all(
        c["speedup"] == pytest.approx(2.0) for c in report["comparisons"].values()
    )
    for root in (args[0].owner_run, args[0].output_run):
        published = Path(root) / "attempts/fresh/report"
        assert (published / "report.html").stat().st_size > 0
        assert (
            json.loads((published / "publication_status.json").read_text())["status"]
            == "synced"
        )


def test_prior_attempt_completion_does_not_satisfy_the_fresh_attempt(tmp_path):
    args, _, _ = collection_fixture(tmp_path)
    old = copy.copy(args[1])
    old.attempt = "old"
    collector.main(old)
    with pytest.raises(TimeoutError):
        collector.main(args[0])
    assert not (Path(args[0].local) / "report/matrix.json").exists()


@pytest.mark.parametrize(
    "defect", ["wrong_attempt", "wrong_node", "wrong_cell_owner", "wrong_cell_identity"]
)
def test_collection_rejects_stale_or_misassigned_evidence_even_with_full_coverage(
    tmp_path, defect
):
    args, _, cells = collection_fixture(tmp_path)
    if defect == "wrong_cell_owner":
        # Move an entire valid cell to another node's receipt, without losing
        # coverage or creating duplicates. Case ownership must still be checked.
        name = next(
            n
            for n, c in cells.items()
            if c["identity"]["case"]["node"] == 0 and not n.endswith("sp8")
        )
        path0, path1 = (Path(a.local) / "node.json" for a in args)
        n0, n1 = json.loads(path0.read_text()), json.loads(path1.read_text())
        n0["cells"].remove(name)
        n1["cells"].append(name)
        atomic_json(path0, n0)
        atomic_json(path1, n1)
        atomic_json(Path(args[1].local) / "cells" / name / "cell.json", cells[name])
    elif defect == "wrong_cell_identity":
        name = next(n for n, c in cells.items() if c["identity"]["case"]["node"] == 1)
        cells[name]["identity"]["model"] = "wrong-model"
        for root in (
            Path(args[1].local),
            Path(args[1].owner_run),
            Path(args[1].output_run),
        ):
            atomic_json(root / "cells" / name / "cell.json", cells[name])
    collector.main(args[1])
    if defect in ("wrong_attempt", "wrong_node"):
        path = Path(args[0].owner_run) / "attempts/fresh/nodes/1/node.json"
        receipt = json.loads(path.read_text())
        receipt["attempt" if defect == "wrong_attempt" else "node"] = (
            "old" if defect == "wrong_attempt" else 0
        )
        atomic_json(path, receipt)
    with pytest.raises(ValueError):
        collector.main(args[0])
    assert not (Path(args[0].local) / "report/matrix.json").exists()
