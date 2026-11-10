import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.training.mvs_report import build_report, cloud_vertices
from fvtr.training.observability import dashboard, preview


def make_run(path, dataset="mvs_synth", views=2):
    path.mkdir(parents=True)
    intrinsics = torch.tensor([[8.0, 0.0, 8.0], [0.0, 8.0, 8.0], [0.0, 0.0, 1.0]])[
        None, None
    ].repeat(1, views, 1, 1)
    extrinsics = torch.eye(4)[None, None, :3].repeat(1, views, 1, 1)
    y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    depth = (2 + x.float() / 16)[None, None].repeat(1, views, 1, 1)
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
        images=torch.rand(1, views, 3, 16, 16),
        scene_id=["0001"],
        frame_ids=[(f"{2 * (i + 1):04d}",) for i in range(views)],
        supervision=[
            "ScanNet++ v2 rendered mesh GT"
            if dataset == "scannetpp"
            else "MVS-Synth synthetic GT"
        ],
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
        data=dict(dataset=dataset, views=views, resolution=[16, 16]),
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


def test_sixteen_view_report_preserves_all_frame_ids_and_old_anchors(tmp_path):
    run = make_run(tmp_path / "run", "scannetpp", views=16)
    with (run / "metrics.jsonl").open("a") as handle:
        for views in (1, 2, 4, 8):
            for step in (0, 1000):
                handle.write(
                    "\n"
                    + json.dumps(
                        dict(phase=f"val_{views}v", step=step, depth_absrel=0.1)
                    )
                )
    result = build_report(Storage("local"), [str(run)], tmp_path / "review")
    assert result["data"]["views"] == 16
    assert len(result["extra_evaluations"]) == 8
    sample = json.loads(
        (run / "samples/step_00001000/sample_000000/sample.json").read_text()
    )
    assert len(sample["frame_ids"]) == len(set(sample["frame_ids"])) == 16
    assert sample["reference_index"] == 0
    assert "16帧" in (tmp_path / "review/report.html").read_text(encoding="utf-8")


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


def test_scannet_report_and_dashboard_keep_gt_provenance(tmp_path):
    run = make_run(tmp_path / "run", "scannetpp")
    run_file = run / "run.json"
    metadata = json.loads(run_file.read_text())
    # Real configured sizes are tested here without manufacturing high-res
    # predictions; small fixture arrays exercise the same report assembly.
    metadata["config"]["data"].update(
        content_resolution=[1168, 1752], resolution=[1216, 1792]
    )
    atomic_json(run_file, metadata)
    result = build_report(
        Storage("local"), [str(run)], tmp_path / "review", expected_dataset="scannetpp"
    )
    assert result["schema"] == "fvtr-scannetpp-review-v1"
    assert result["dataset"] == "scannetpp"
    assert "rendered mesh GT" in result["interpretation"]
    page = (tmp_path / "review/report.html").read_text(encoding="utf-8")
    assert "ScanNet++ v2" in page and "1752×1168" in page and "1792×1216" in page
    assert "匿名掩码允许区域" in page and "扫描网格渲染 GT" in page
    assert "内部适应划分" in page and "无 ICP" in page
    assert "MVS-Synth" not in page and "合成场景 GT" not in page
    dashboard(run)
    page = (run / "dashboard.html").read_text(encoding="utf-8")
    assert "ScanNet++ v2 rendered mesh GT" in page
    assert "anonymization-valid mask" in page and "DL3DV" not in page
    with pytest.raises(ValueError, match="Review dataset differs"):
        build_report(
            Storage("local"),
            [str(run)],
            tmp_path / "wrong",
            expected_dataset="mvs_synth",
        )


def test_scannet_report_cli_from_another_working_directory(tmp_path):
    run = make_run(tmp_path / "run", "scannetpp")
    script = Path(__file__).resolve().parents[1] / "scripts/build_scannet_report.py"
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(script),
            "--run-root",
            str(run),
            "--output",
            str(tmp_path / "review"),
            "--backend",
            "local",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ScanNet++ v2 report:" in result.stdout
    assert (tmp_path / "review/report.html").is_file()
