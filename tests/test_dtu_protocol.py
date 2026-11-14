"""Offline source corruption, exact coverage, native padding and metric fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat

from fvtr.dtu_eval import formats
from fvtr.dtu_eval.audit import audit_scene, restore_record
from fvtr.dtu_eval.metrics import fuse, surface_metrics
from fvtr.dtu_eval.protocol import SCENES, protocol
from fvtr.dtu_eval.reports import publish, publish_file, read_pair, wait_nodes
from fvtr.io.storage import Storage


def fixture_source(root):
    image_root = root / "dtu-test-1200/Rectified/scan1"
    camera_root = root / "dtu-test-1200/Cameras"
    mask_root = root / "Depths/scan1"
    for path in (image_root, camera_root, mask_root):
        path.mkdir(parents=True)
    k = np.array([[4, 0, 3], [0, 4, 2], [0, 0, 1.0]])
    for i in protocol(16)["camera_indices"]:
        Image.fromarray(np.full((4, 6, 3), 80 + i, np.uint8)).save(
            image_root / f"rect_{i + 1:03d}_3_r5000.png"
        )
        Image.fromarray(np.full((4, 6), 255, np.uint8)).save(
            mask_root / f"depth_visual_{i:04d}.png"
        )
        extrinsic = np.eye(4)
        extrinsic[0, 3] = i / 100
        text = "extrinsic\n" + "\n".join(" ".join(map(str, row)) for row in extrinsic)
        text += "\n\nintrinsic\n" + "\n".join(" ".join(map(str, row)) for row in k)
        (camera_root / f"{i:08d}_cam.txt").write_text(text)
    gt = root / "Points/stl/stl001_total.ply"
    gt.parent.mkdir(parents=True)
    gt.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 1\n1 0 1\n0 1 1\n"
    )
    obs = root / "SampleSet/mvs_data/ObsMask"
    obs.mkdir(parents=True)
    savemat(
        obs / "ObsMask1_10.mat",
        {
            "ObsMask": np.ones((3, 3, 3), np.uint8),
            "BB": np.array([[0, 0, 0], [2, 2, 2]]),
            "Res": np.array([[1.0]]),
        },
    )
    savemat(obs / "Plane1.mat", {"P": np.array([0, 0, 1.0, 0])})


def test_protocol_reference_subset_and_coverage():
    assert len(SCENES) == len(set(SCENES)) == 22
    assert protocol(16)["camera_indices"][0] == 33
    assert len(set(protocol(16)["camera_indices"])) == 16
    assert set(protocol(4)["camera_indices"]) <= set(protocol(16)["camera_indices"])
    assert protocol(16)["official_49_view_reproduction"] is False
    with pytest.raises(ValueError):
        protocol(8)


def test_actual_audit_and_pinned_cache(tmp_path):
    fixture_source(tmp_path / "source")
    record = audit_scene(
        Storage("local"), tmp_path / "cache", str(tmp_path / "source"), "scan1"
    )
    assert record["status"] == "complete" and len(record["frames"]) == 16
    assert record["native_hw"] == [4, 6] and record["gt_points"] == 3
    assert all(
        f["rgb"]["bytes"] > 0 and len(f["rgb"]["sha256"]) == 64
        for f in record["frames"]
    )
    restore_record(Storage("local"), tmp_path / "cache", record)
    item = record["frames"][0]["rgb"]
    (tmp_path / "cache" / item["cache_relative"]).write_bytes(b"corrupt")
    # Restores pinned bytes from source, not unchecked reuse.
    restore_record(Storage("local"), tmp_path / "cache", record)
    Path(item["uri"]).write_bytes(b"source changed")
    (tmp_path / "cache" / item["cache_relative"]).write_bytes(b"corrupt again")
    with pytest.raises(IOError, match="SHA256 mismatch"):
        restore_record(Storage("local"), tmp_path / "cache", record)


def test_missing_mask_does_not_become_rgb_foreground(tmp_path):
    fixture_source(tmp_path / "source")
    (tmp_path / "source/Depths/scan1/depth_visual_0033.png").unlink()
    with pytest.raises(FileNotFoundError, match="foreground mask"):
        audit_scene(
            Storage("local"), tmp_path / "cache", str(tmp_path / "source"), "scan1"
        )


def test_unknown_mask_encoding_rejected(tmp_path):
    path = tmp_path / "mask.png"
    Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(path)
    with pytest.raises(ValueError, match="Unknown"):
        formats.foreground(path)


@pytest.mark.parametrize(
    "encoding,endian", [("binary_little_endian", "<"), ("binary_big_endian", ">")]
)
def test_binary_ply_extra_properties(tmp_path, encoding, endian):
    path = tmp_path / "points.ply"
    header = f"ply\nformat {encoding} 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nend_header\n".encode()
    points = np.array(
        [(1.0, 2.0, 3.0, 4), (5.0, 6.0, 7.0, 8)],
        dtype=[
            ("x", endian + "f4"),
            ("y", endian + "f4"),
            ("z", endian + "f4"),
            ("red", "u1"),
        ],
    )
    path.write_bytes(header + points.tobytes())
    np.testing.assert_array_equal(formats.ply_points(path), [[1, 2, 3], [5, 6, 7]])
    path.write_bytes(header + points.tobytes()[:-1])
    with pytest.raises(ValueError, match="Truncated"):
        formats.ply_points(path)


def test_obs_and_plane_malformed_fail(tmp_path):
    savemat(
        tmp_path / "obs.mat",
        {
            "ObsMask": np.ones((2, 2)),
            "BB": np.array([[0, 0, 0], [1, 1, 1]]),
            "Res": [[1]],
        },
    )
    savemat(tmp_path / "plane.mat", {"P": [0, 0, 1, 0]})
    with pytest.raises(ValueError, match="ObsMask"):
        formats.observation(tmp_path / "obs.mat", tmp_path / "plane.mat")


def test_unposed_fusion_applies_masks_at_native_size():
    depth = np.full((1, 2, 2), 2.0)
    mask = np.zeros_like(depth, dtype=bool)
    mask[0, 0, 1] = True
    c2w = np.eye(4)[None]
    c2w[0, 0, 3] = 10
    points = fuse(depth, np.eye(3)[None], np.linalg.inv(c2w), mask, scale=3)
    np.testing.assert_array_equal(points, [[16, 0, 6]])


def test_surface_uses_obsmask_plane_and_reports_outliers():
    gt = np.array([[0.0, 0, 1], [2.0, 0, 1], [100.0, 0, 1], [0, 0, -1]])
    pred = np.array([[0.0, 0, 1.5], [2.0, 0, 1.5]])
    result = surface_metrics(
        pred,
        gt,
        np.ones((110, 5, 5), bool),
        np.array([[0, 0, 0], [109, 4, 4]]),
        np.array([1.0]),
        np.array([0.0, 0, 1, 0]),
    )
    assert result["surface_accuracy_mm"] == 0.5
    assert result["surface_completeness_mm"] == 0.5
    assert result["surface_completeness_outlier_fraction"] == pytest.approx(1 / 3)
    assert result["surface_recall_1mm"] == pytest.approx(2 / 3)
    assert result["gt_points_above_plane"] == 3


def test_empty_observed_surface_never_nan_success():
    with pytest.raises(ValueError, match="evaluable"):
        surface_metrics(
            np.array([[1.0, 1, 1]]),
            np.array([[1.0, 1, 1]]),
            np.zeros((3, 3, 3), bool),
            np.array([[0, 0, 0], [2, 2, 2]]),
            np.array([1.0]),
            np.array([0, 0, 1, 0]),
        )


def test_publication_conflict_and_peer_failure(tmp_path):
    roots = [str(tmp_path / "one"), str(tmp_path / "two")]
    storage = Storage("local")
    publish(
        storage,
        tmp_path / "local",
        roots,
        "attempts/a/audit/node0.json",
        {"status": "failed", "error": "mask absent"},
    )
    assert (
        read_pair(storage, roots, "attempts/a/audit/node0.json")["status"] == "failed"
    )
    with pytest.raises(RuntimeError, match="mask absent"):
        wait_nodes(storage, roots, "a", "audit", 1, 0)
    proof = json.loads(
        (tmp_path / "one/attempts/a/audit/node0.json.commit.json").read_text()
    )
    Path(proof["snapshot"]).write_text("{}")
    with pytest.raises(ValueError, match="snapshot differs"):
        read_pair(storage, roots, "attempts/a/audit/node0.json")


def test_native_rgb_padding_without_gt_input(tmp_path):
    from fvtr.dtu_eval.runner import input_images

    fixture_source(tmp_path / "source")
    record = audit_scene(
        Storage("local"), tmp_path / "cache", str(tmp_path / "source"), "scan1"
    )
    # No geometry is needed by model input construction.
    for f in record["frames"]:
        del f["intrinsics"], f["extrinsics"], f["mask"], f["camera"]
    images, transform = input_images(record, tmp_path / "cache", 4, "ours")
    assert tuple(images.shape) == (1, 4, 3, 64, 64)
    assert transform["rgb_resize"] == "none"
    assert transform["camera_indices"] == [33, 0, 16, 48]


def test_pose_sim3_reuses_vendored_alignment():
    from fvtr.dtu_eval.metrics import align_poses

    predicted = np.tile(np.eye(4), (16, 1, 1))
    predicted[:, :3, 3] = np.random.default_rng(7).normal(size=(16, 3))
    ground_truth = predicted.copy()
    ground_truth[:, :3, 3] = predicted[:, :3, 3] * 3 + [10, 20, 30]
    vendor = Path(__file__).resolve().parents[1] / "third_party/da3/src"
    scale, aligned, _ = align_poses(
        np.linalg.inv(ground_truth), np.linalg.inv(predicted), vendor
    )
    assert scale == pytest.approx(3)
    np.testing.assert_allclose(aligned, np.linalg.inv(ground_truth), atol=1e-10)


def test_fatal_preparation_interrupts_other_phase_wait(tmp_path):
    roots = [str(tmp_path / "one"), str(tmp_path / "two")]
    storage = Storage("local")
    publish(
        storage,
        tmp_path / "local",
        roots,
        "attempts/a/fatal/node1.json",
        {"status": "failed", "error": "pinned weights unavailable"},
    )
    with pytest.raises(RuntimeError, match="pinned weights unavailable"):
        wait_nodes(storage, roots, "a", "weights", 3, 0)


def test_preview_is_not_fake_dense_ground_truth(tmp_path):
    from fvtr.dtu_eval.previews import write

    image = tmp_path / "image.png"
    Image.fromarray(np.full((10, 20, 3), 100, np.uint8)).save(image)
    out = tmp_path / "preview"
    points = np.array([[0.0, 0, 1], [0, 1, 1], [1, 0, 1]])
    write(
        out,
        image,
        np.ones((10, 20)) * 1000,
        np.ones((10, 20), bool),
        points,
        points,
        {"scale": 1},
        [900, 1100],
    )
    info = json.loads((out / "preview.json").read_text())
    assert info["dense_depth_GT_available"] is False
    assert info["colors_comparable_across_models"] is True
    np.testing.assert_allclose(formats.ply_points(out / "prediction_mm.ply"), points)


def test_prediction_publication_attempts_both_destinations(tmp_path):
    class FirstFails(Storage):
        def copy(self, source, destination):
            if "/first/" in destination:
                raise OSError("injected first destination failure")
            super().copy(source, destination)

    source = tmp_path / "prediction.npz"
    source.write_bytes(b"fixture bytes")
    roots = [(tmp_path / part).as_posix() for part in ("first", "second")]
    with pytest.raises(OSError, match="injected first destination failure"):
        publish_file(FirstFails("local"), roots, source, "data/prediction.npz")
    assert (tmp_path / "second/data/prediction.npz").read_bytes() == source.read_bytes()


def test_three_nodes_with_nonshared_platform_directories(tmp_path):
    storage = Storage("local")
    owner = str(tmp_path / "shared_owner")
    for node in range(3):
        roots = [owner, str(tmp_path / f"platform_node{node}")]
        for phase in ("audit", "ours_4v"):
            payload = {
                "status": "complete",
                "node": node,
                "rows": [{"scene": s} for s in SCENES[node::3]],
            }
            publish(
                storage,
                tmp_path / f"local{node}",
                roots,
                f"attempts/a/{phase}/node{node}.json",
                payload,
            )
    for reader in range(3):
        for phase in ("audit", "ours_4v"):
            reports = wait_nodes(
                storage,
                [owner, str(tmp_path / f"platform_node{reader}")],
                "a",
                phase,
                3,
                0,
            )
            assert sorted(r["node"] for r in reports.values()) == [0, 1, 2]
            assert len([row for r in reports.values() for row in r["rows"]]) == 22
        assert not (
            tmp_path
            / f"platform_node{reader}/attempts/a/audit"
            / f"node{(reader + 1) % 3}.json"
        ).exists()


def test_uncommitted_metadata_does_not_release_peer(tmp_path):
    class FirstFails(Storage):
        def copy(self, source, destination):
            if "/owner/" in destination:
                raise OSError("owner unavailable")
            super().copy(source, destination)

    roots = [(tmp_path / part).as_posix() for part in ("owner", "platform")]
    with pytest.raises(OSError, match="owner unavailable"):
        publish(
            FirstFails("local"),
            tmp_path / "local",
            roots,
            "phase/node0.json",
            {"status": "complete"},
        )
    assert (tmp_path / "platform/phase/node0.json").is_file()
    assert read_pair(Storage("local"), roots, "phase/node0.json") is None


def test_progress_commit_keeps_immutable_snapshots(tmp_path):
    storage = Storage("local")
    roots = [str(tmp_path / "owner"), str(tmp_path / "platform")]
    publish(storage, tmp_path / "local", roots, "progress.json", {"step": 1})
    first = json.loads((tmp_path / "owner/progress.json.commit.json").read_text())
    publish(storage, tmp_path / "local", roots, "progress.json", {"step": 2})
    assert read_pair(storage, roots, "progress.json") == {"step": 2}
    assert json.loads(Path(first["snapshot"]).read_text()) == {"step": 1}


def test_mask_resize_rejects_unknown_crop_geometry(tmp_path):
    path = tmp_path / "mask.png"
    Image.fromarray(np.full((4, 6), 255, np.uint8)).save(path)
    assert formats.foreground(path, [8, 12]).shape == (8, 12)
    with pytest.raises(ValueError, match="aspect ratio"):
        formats.foreground(path, [8, 10])


def test_four_view_only_audit_reads_only_four_images(tmp_path):
    fixture_source(tmp_path / "source")
    # Deliberately remove an unconsumed sixteen-view frame.
    (tmp_path / "source/dtu-test-1200/Rectified/scan1/rect_004_3_r5000.png").unlink()
    record = audit_scene(
        Storage("local"), tmp_path / "cache", str(tmp_path / "source"), "scan1", views=4
    )
    assert record["audit_views"] == 4 and len(record["frames"]) == 4
    restore_record(Storage("local"), tmp_path / "cache", record)


def test_metadata_read_does_not_trust_cached_negative_exists(tmp_path):
    class StaleExists(Storage):
        def object_size(self, uri):
            return None

    roots = [str(tmp_path / "owner"), str(tmp_path / "platform")]
    publish(
        Storage("local"),
        tmp_path / "local",
        roots,
        "receipt.json",
        {"status": "complete"},
    )
    assert (
        read_pair(StaleExists("local"), roots, "receipt.json")["status"] == "complete"
    )


def test_depth_color_range_comes_from_same_gt_camera_for_all_models():
    from fvtr.dtu_eval.previews import reference_range

    frame = {"intrinsics": np.eye(3).tolist(), "extrinsics": np.eye(4).tolist()}
    points = np.array(
        [[0, 0, 1000.0], [0, 0, 2000.0], [0, 0, -1000.0], [10000.0, 0, 10.0]]
    )
    assert reference_range(points, frame, [10, 20]) == pytest.approx([1020, 1980])
