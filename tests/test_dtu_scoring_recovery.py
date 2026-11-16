"""Exact geometry equivalence and persistent partial-result recovery, CPU only."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from fvtr.dtu_eval import metrics, scoring, surface
from fvtr.dtu_eval.protocol import SCENES
from fvtr.dtu_eval.reports import publish, read_pair
from fvtr.io.artifacts import sha256
from fvtr.io.storage import Storage


def legacy_keep(points, radius):
    tree = cKDTree(points)
    keep = np.ones(len(points), bool)
    for i in range(len(points)):
        if keep[i]:
            keep[tree.query_ball_point(points[i], radius)] = False
            keep[i] = True
    return keep


@pytest.mark.parametrize("batch,budget", [(1, 1), (7, 10), (512, 1000)])
@pytest.mark.parametrize("kind", ["random", "duplicates", "boundary", "chain"])
def test_batched_thinning_exact_original_order(batch, budget, kind):
    rng = np.random.default_rng(42)
    if kind == "random":
        points = rng.normal(size=(1000, 3))
    elif kind == "duplicates":
        points = np.repeat(rng.normal(size=(12, 3)), 30, axis=0)
        rng.shuffle(points)
    elif kind == "boundary":
        points = np.array(
            [
                [x, 0.0, 0.0]
                for x in [0, 0.2, np.nextafter(0.2, 0), np.nextafter(0.2, 1), 0.4, 0.6]
            ]
        )
    else:
        points = np.c_[np.arange(1000) * 0.19, np.zeros((1000, 2))]
    np.testing.assert_array_equal(
        surface.greedy_keep(points, 0.2, batch_size=batch, neighbor_budget=budget),
        legacy_keep(points, 0.2),
    )


def test_dense_queries_have_bounded_neighbor_materialization(monkeypatch):
    original = surface.cKDTree
    queries = []

    class RecordingTree:
        def __init__(self, points):
            self.tree = original(points)

        def query_ball_point(self, *args, **kwargs):
            result = self.tree.query_ball_point(*args, **kwargs)
            if not kwargs.get("return_length"):
                queries.append(sum(map(len, result)))
            return result

    monkeypatch.setattr(surface, "cKDTree", RecordingTree)
    points = np.zeros((2048, 3))
    keep = surface.greedy_keep(points, 0.2, neighbor_budget=100)
    assert keep.sum() == 1 and keep[0]
    assert max(queries) == len(points)
    assert sum(queries) == len(points)


def test_bounded_nearest_keeps_all_reported_statistics():
    reference = np.array([[0.0, 0.0, 0.0]])
    query = np.c_[
        np.array(
            [0, 1, 2, 5, 19, np.nextafter(20.0, 0), 20, np.nextafter(20.0, 30), 100]
        ),
        np.zeros((9, 2)),
    ]
    bounded = surface.nearest_distances(reference, query, 20, "test", batch_size=3)
    legacy = cKDTree(reference).query(query, workers=1)[0]
    np.testing.assert_array_equal(bounded < 20, legacy < 20)
    np.testing.assert_array_equal(bounded[bounded < 20], legacy[legacy < 20])
    for threshold in (1, 2, 5):
        np.testing.assert_array_equal(bounded <= threshold, legacy <= threshold)


def test_surface_exact_scalar_reference(monkeypatch):
    rng = np.random.default_rng(42)
    pred = rng.uniform(0, 5, (1500, 3))
    gt = rng.uniform(0, 5, (1200, 3))
    args = (
        pred,
        gt,
        np.ones((10, 10, 10), bool),
        np.array([[0, 0, 0], [9, 9, 9]]),
        np.array([1.0]),
        np.array([0.0, 0, 1, 0]),
    )
    actual = metrics.surface_metrics(*args)
    monkeypatch.setattr(metrics, "greedy_keep", legacy_keep)
    monkeypatch.setattr(
        metrics,
        "nearest_distances",
        lambda reference, query, *_: cKDTree(reference).query(query, workers=1)[0],
    )
    assert metrics.surface_metrics(*args) == actual


def fixture_publication(tmp_path):
    storage = Storage("local")
    roots = [str(tmp_path / "owner"), str(tmp_path / "platform")]

    def emit(relative, payload):
        publish(storage, tmp_path / "publication", roots, relative, payload)

    return storage, roots, emit


def fixture_worker(tmp_path):
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    np.savez(worker_dir / "scan1.npz", depth=np.ones((4, 2, 2)))
    row = {
        "scene": "scan1",
        "status": "complete",
        "path": "scan1.npz",
        "sha256": sha256(worker_dir / "scan1.npz"),
    }
    return worker_dir, {"identity": "identity", "status": "complete", "rows": [row]}


def test_sealed_prediction_can_restore_after_local_loss(tmp_path):
    storage, roots, emit = fixture_publication(tmp_path)
    worker_dir, worker = fixture_worker(tmp_path)
    scoring.seal_worker(storage, roots, worker_dir, worker, "prediction", emit)
    (worker_dir / "scan1.npz").unlink()
    assert scoring.restore_worker(
        storage, roots, worker_dir, "prediction", "identity", ["scan1"]
    )
    assert scoring.valid_worker(worker_dir, "identity", ["scan1"])
    with pytest.raises(ValueError, match="identity differs"):
        scoring.restore_worker(
            storage, roots, worker_dir, "prediction", "wrong", ["scan1"]
        )
    (worker_dir / "scan1.npz").write_bytes(b"corrupt")
    assert not scoring.valid_worker(worker_dir, "identity", ["scan1"])


def test_scene_pose_survives_interruption_then_terminal_failure_reuses(
    tmp_path, monkeypatch
):
    storage, roots, emit = fixture_publication(tmp_path)
    worker_dir, worker = fixture_worker(tmp_path)
    pose = {
        "surface_status": "pending",
        "camera_relative_rotation_deg": 1.0,
        "camera_translation_direction_deg": 2.0,
    }

    def interrupt(*args, progress):
        progress(pose)
        raise TimeoutError("simulated expensive surface")

    monkeypatch.setattr(scoring, "score_scene", interrupt)
    args = (
        worker["rows"][0],
        worker_dir,
        {},
        SimpleNamespace(storage=storage),
        "vendor",
        "identity",
        [],
        "prefix",
        emit,
        roots,
    )
    with pytest.raises(TimeoutError):
        scoring.score_row(*args)
    saved = read_pair(storage, roots, "prefix/scenes/scan1.json")
    assert saved["row"]["status"] == "surface_pending"
    assert saved["row"]["metrics"]["camera_relative_rotation_deg"] == 1.0
    assert not saved["metrics_complete"]
    assert not saved["publication_complete"]

    def complete(*args, progress):
        result = {
            **pose,
            "surface_status": "not_evaluable",
            "surface_error": "empty ObsMask",
        }
        progress(result)
        return result

    monkeypatch.setattr(scoring, "score_scene", complete)
    result = scoring.score_row(*args)
    assert result["status"] == "surface_not_evaluable"
    monkeypatch.setattr(
        scoring, "score_scene", lambda *a, **k: pytest.fail("must reuse")
    )
    assert scoring.score_row(*args) == result


def test_partial_surface_never_produces_22_scene_mean():
    rows = [
        {
            "scene": scene,
            "status": "complete",
            "metrics": {
                "surface_overall_mm": 1.0,
                "camera_relative_rotation_deg": 2.0,
                "camera_translation_direction_deg": 3.0,
            },
        }
        for scene in SCENES
    ]
    assert scoring.aggregate(rows)["summary"] == {"surface_overall_mm": 1.0}
    rows[1]["status"] = "surface_not_evaluable"
    del rows[1]["metrics"]["surface_overall_mm"]
    result = scoring.aggregate(rows)
    assert result["summary"] is None and result["surface_scans_complete"] == 21
    assert (
        result["pose_scans_complete"] == 22
        and result["pose_summary"]["camera_relative_rotation_deg"] == 2.0
    )
    rows[2] = {"scene": SCENES[2], "status": "capacity_limit"}
    assert scoring.aggregate(rows)["pose_summary"] is None
    with pytest.raises(ValueError, match="coverage"):
        scoring.aggregate(rows[:-1])


def test_legacy_geometry_protocol_is_not_version_bumped():
    from fvtr.dtu_eval.protocol import protocol

    assert protocol(16)["schema"] == "fvtr-dtu-fixed-view-v1"
    assert scoring.SCORING_SCHEMA == "fvtr-dtu-scoring-v2"


def test_suite_plan_skips_only_explicit_capacity(monkeypatch, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dtu_suite

    args = SimpleNamespace(
        nodes=3,
        node_rank=0,
        views=[4, 16],
        models=["ours", "omega", "da3"],
        skip_case=["da3:16"],
        reuse_audit_root="historical",
        local=str(tmp_path),
        attempt="new",
        audit_only=True,
    )
    calls = []
    monkeypatch.setattr(
        dtu_suite, "control", lambda _, mode, **kwargs: calls.append(mode)
    )
    dtu_suite.execute(args)
    plan = json.loads((tmp_path / "plan-new.json").read_text())
    assert len(plan["cases"]) == 6
    assert [r["status"] for r in plan["cases"]].count("skipped_known_capacity") == 1
    assert calls == ["init", "audit", "manifest"]
    args.skip_case = ["omega:16"]
    with pytest.raises(ValueError, match="reviewed"):
        dtu_suite.execute(args)


def test_real_score_retains_pose_on_empty_observation(tmp_path):
    from test_dtu_protocol import fixture_source

    from fvtr.dtu_eval.audit import Assets, audit_scene

    fixture_source(tmp_path / "source")
    storage = Storage("local")
    record = audit_scene(
        storage, tmp_path / "cache", str(tmp_path / "source"), "scan1", views=4
    )
    frames = record["frames"]
    for frame, position in zip(
        frames, ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]), strict=True
    ):
        pose = np.eye(4)
        pose[:3, 3] = position
        frame["extrinsics"] = pose.tolist()
    prediction = {
        "camera_indices": np.array([f["camera_index"] for f in frames]),
        "depth": np.full((4, 4, 6), 10000.0),
        "intrinsics": np.array([f["intrinsics"] for f in frames]),
        "extrinsics": np.array([f["extrinsics"] for f in frames]),
    }
    seen = []
    result = metrics.score(
        prediction,
        record,
        Assets(storage, tmp_path / "cache"),
        Path(__file__).resolve().parents[1] / "third_party/da3/src",
        progress=lambda value: seen.append(dict(value)),
    )
    assert seen[0]["surface_status"] == "pending"
    assert result["surface_status"] == "not_evaluable"
    assert np.isfinite(result["camera_relative_rotation_deg"])
    assert "surface_accuracy_mm" not in result


def test_three_node_scene_commit_collect_and_restore(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import dtu_control

    scored = []

    def fake_score(prediction, record, *args, progress):
        scored.append(record["scene"])
        result = {
            "surface_status": "pending",
            "camera_relative_rotation_deg": 1.0,
            "camera_translation_direction_deg": 2.0,
        }
        progress(result)
        if record["scene"] == "scan1":
            result.update(
                surface_status="not_evaluable", surface_error="No evaluable points"
            )
        else:
            result.update(surface_status="complete", surface_overall_mm=3.0)
        return result

    monkeypatch.setattr(scoring, "score_scene", fake_score)
    nodes = []
    for node in range(3):
        local = tmp_path / f"node{node}"
        local.mkdir()
        (local / "manifest.json").write_text(
            json.dumps({"sha256": "manifest", "rows": [{"scene": s} for s in SCENES]})
        )
        a = SimpleNamespace(
            local=local,
            cell=local / "cell",
            node_rank=node,
            nodes=3,
            identity="identity",
            model="ours",
            views=4,
            backend="local",
            cache=local / "cache",
            da3_bundle="vendor",
            root=[str(tmp_path / "owner"), str(tmp_path / f"platform{node}")],
            attempt="first",
            timeout=0,
        )
        for replica in range(8):
            directory = a.cell / f"replica{replica}"
            directory.mkdir(parents=True)
            rows = []
            for scene in SCENES[node::3][replica::8]:
                np.savez(directory / f"{scene}.npz", value=np.ones(2))
                rows.append(
                    {
                        "scene": scene,
                        "status": "complete",
                        "path": f"{scene}.npz",
                        "sha256": sha256(directory / f"{scene}.npz"),
                    }
                )
            (directory / "result.json").write_text(
                json.dumps({"identity": "identity", "status": "complete", "rows": rows})
            )
        dtu_control.score(a)
        nodes.append(a)
    assert len(scored) == 22 and set(scored) == set(SCENES)
    dtu_control.collect(nodes[0])
    result = json.loads((nodes[0].local / "summary_ours_4v.json").read_text())
    assert result["summary"] is None
    assert (
        result["surface_scans_complete"] == 21 and result["pose_scans_complete"] == 22
    )
    assert result["pose_summary"]["camera_relative_rotation_deg"] == 1.0
    # Re-score exact evidence: neither NPU nor surface recomputation is needed.
    dtu_control.score(nodes[0])
    assert len(scored) == 22
    a = nodes[0]
    a.cell = a.local / "restored_cell"
    a.attempt = "second"
    dtu_control.restore(a)
    assert scoring.valid_worker(a.cell / "replica0", "identity", [SCENES[0]])
    dtu_control.score(a)
    assert len(scored) == 22
    assert (a.cell / "result.json").exists()


def test_preview_upload_retry_and_new_platform_copy_without_recompute(
    tmp_path, monkeypatch
):
    storage, roots, emit = fixture_publication(tmp_path)
    worker_dir, worker = fixture_worker(tmp_path)
    calls = []

    def fake_score(*args, progress):
        calls.append(1)
        preview = args[4]
        (preview / "preview.png").write_bytes(b"preview bytes")
        return {
            "surface_status": "complete",
            "surface_overall_mm": 1.0,
            "camera_relative_rotation_deg": 2.0,
            "camera_translation_direction_deg": 3.0,
        }

    monkeypatch.setattr(scoring, "score_scene", fake_score)
    real_publish = scoring.publish_file
    monkeypatch.setattr(
        scoring,
        "publish_file",
        lambda *a, **k: (_ for _ in ()).throw(
            OSError("injected preview upload failure")
        ),
    )
    args = (
        worker["rows"][0],
        worker_dir,
        {},
        SimpleNamespace(storage=storage),
        "vendor",
        "identity",
        [],
        "prefix",
        emit,
        roots,
    )
    with pytest.raises(OSError, match="injected"):
        scoring.score_row(*args)
    saved = read_pair(storage, roots, "prefix/scenes/scan1.json")
    assert saved["metrics_complete"] and saved["previews_complete"]
    assert not saved["publication_complete"]
    monkeypatch.setattr(scoring, "publish_file", real_publish)
    scoring.score_row(*args)
    assert len(calls) == 1
    assert read_pair(storage, roots, "prefix/scenes/scan1.json")["publication_complete"]
    (worker_dir / "preview_scan1/preview.png").unlink()
    new_roots = [roots[0], str(tmp_path / "new_platform")]

    def new_emit(relative, value):
        publish(storage, tmp_path / "new_publication", new_roots, relative, value)

    result = scoring.score_row(*args[:-2], new_emit, new_roots)
    assert len(calls) == 1
    assert result["artifacts"]["preview.png"][1]["uri"].startswith(new_roots[1])
    assert (
        Path(result["artifacts"]["preview.png"][1]["uri"]).read_bytes()
        == b"preview bytes"
    )
