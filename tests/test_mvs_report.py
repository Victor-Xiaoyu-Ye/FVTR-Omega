import json
import threading
from types import SimpleNamespace

import pytest
import torch

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.mvs_report import build_report, cloud_vertices
from fvtr.training.observability import preview


def make_run(path):
    path.mkdir(parents=True)
    intrinsics = torch.tensor([[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]])[
        None, None
    ].repeat(1, 2, 1, 1)
    extrinsics = torch.eye(4)[None, None, :3].repeat(1, 2, 1, 1)
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    depth = (2 + x.float() / 16)[None, None].repeat(1, 2, 1, 1)
    valid = torch.ones_like(depth, dtype=torch.bool)
    valid[:, :, :1] = False
    from fvtr.losses import scene_points

    target = dict(
        depth=depth,
        valid=valid,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        points=scene_points(depth, extrinsics, intrinsics),
    )
    batch = dict(
        images=torch.rand(1, 2, 3, 16, 16),
        scene_id=["0001"],
        frame_ids=[("0002",), ("0004",)],
        supervision=["MVS-Synth synthetic GT"],
    )
    publisher = SimpleNamespace(source=path, lock=threading.RLock())
    # Include index0 and index2: both belong to rank0 at world1, and must not
    # overwrite one another under the same step directory.
    for step in (0, 1000):
        prediction = dict(
            depth=depth * (1.2 if step == 0 else 1.1),
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )
        for index in (0, 2):
            preview(
                publisher,
                step,
                batch,
                prediction,
                target,
                scene_preview=True,
                sample_index=index,
            )
    config = dict(
        data=dict(dataset="mvs_synth", views=2, resolution=[16, 16]),
        train=dict(steps=1000),
        evaluation=dict(preview_sample_indices=[0, 2]),
    )
    atomic_json(
        path / "run.json",
        dict(
            contract_sha256="a" * 64,
            config=config,
            contract=dict(world_size=1, model={}, initialization={}),
        ),
    )
    rows = [
        dict(phase="val", step=step, depth_absrel=error, depth_delta1=1 - error)
        for step, error in [(0, 0.2), (1000, 0.1)]
    ]
    (path / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_full_report_and_source_identity(tmp_path):
    run = make_run(tmp_path / "run")
    result = build_report(Storage("local"), [str(run)], tmp_path / "review")
    assert result["final_step"] == 1000
    assert result["preview_indices"] == [0, 2]
    page = (tmp_path / "review/report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and 'data-kind="target"' in page
    assert "0.10000" in page and "0.20000" in page
    assert "MVS" in page and "无 ICP" in page
    assert (run / "samples/step_00001000/sample_000002/geometry.npz").is_file()
    sample = run / "samples/step_00001000/sample_000002/sample.json"
    value = json.loads(sample.read_text())
    value["frame_ids"] = ["other", "frames"]
    atomic_json(sample, value)
    with pytest.raises(ValueError, match="different scene/frame"):
        build_report(Storage("local"), [str(run)], tmp_path / "bad-review")


def test_report_fails_on_missing_preview_or_cloud(tmp_path):
    run = make_run(tmp_path / "run")
    cloud = run / "samples/step_00000000/sample_000000/target_scene.ply"
    data = cloud.read_bytes()
    assert cloud_vertices(data)
    with pytest.raises(ValueError, match="Truncated"):
        cloud_vertices(data[:-1])
    cloud.unlink()
    with pytest.raises(IOError, match="Missing required"):
        build_report(Storage("local"), [str(run)], tmp_path / "review")


def test_report_read_falls_back_to_second_complete_copy(tmp_path):
    run = make_run(tmp_path / "run")
    result = build_report(
        Storage("local", retries=1),
        [str(tmp_path / "missing"), str(run)],
        tmp_path / "review",
    )
    assert result["final_step"] == 1000
