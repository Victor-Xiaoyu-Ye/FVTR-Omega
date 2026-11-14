"""Matched-protocol publication and independent worker ownership stay strict."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ablation_measurement as measure
from fvtr.io.storage import Storage


def setup(tmp_path, monkeypatch):
    ident = dict(
        model="ours", case=dict(views=16, content_hw=[1168, 1752]),
        checkpoint_sha256="a" * 64, checkpoint_contract_sha256="c" * 64,
        module_ablation_mode="no_spatial_recovery", window_sha256="b" * 64,
        attempt="unit01", protocol="paper_matrix_gt_scale_aligned_visible_cloud_v1",
    )
    monkeypatch.setattr(measure, "identity", lambda *a: copy.deepcopy(ident))
    args = SimpleNamespace(
        config="train.yaml", pin="pin.json", source_receipt="source.json", attempt="unit01",
        directory=str(tmp_path / "cell"), root=[str(tmp_path / "owner"), str(tmp_path / "output")],
        shared_root=str(tmp_path / "owner"), cache="sealed", deps="deps", timeout=0.01,
    )
    directory = Path(args.directory)
    directory.mkdir()
    (directory / "identity.json").write_text(json.dumps(ident))
    for replica in range(8):
        out = directory / f"replica{replica}"
        out.mkdir()
        result = dict(
            model="ours", status="complete", replica=replica, replicas=8,
            model_identity=ident["checkpoint_sha256"], module_ablation_mode=ident["module_ablation_mode"],
            views=16, content_hw=[1168, 1752], window_sha256=ident["window_sha256"],
            environment=dict(device=f"npu:{replica}", device_name="910B"),
            timing=[dict(sample_index=replica, warm_seconds=dict(p50=0.1))],
            rows=[dict(sample_index=i, scene_id=f"scene{i}", frame_ids=[f"frame{k}" for k in range(16)],
                       depth_absrel=0.1+i/1000) for i in range(replica, 48, 8)],
        )
        (out / "result.json").write_text(json.dumps(result))
    return args, ident


def test_matched_48_windows_dual_publication_and_wait(tmp_path, monkeypatch):
    args, ident = setup(tmp_path, monkeypatch)
    measure.publish(args)
    cell = measure.wait(args, storage=Storage("local"), poll=0.001)
    assert cell["status"] == "complete" and cell["sample_count"] == 48
    assert cell["identity"] == ident
    assert cell["quality"]["depth_absrel"] == pytest.approx(0.1235)
    assert len(cell["timing"]) == 8
    assert Path(args.directory, "accepted.json").is_file()


@pytest.mark.parametrize("change", [
    lambda r: r.update(model_identity="d"*64),
    lambda r: r.update(module_ablation_mode="no_query_context"),
    lambda r: r.update(window_sha256="d"*64),
    lambda r: r["rows"].pop(),
    lambda r: r["rows"][0].update(depth_absrel=float("nan")),
])
def test_invalid_measurement_is_broadcast_and_never_accepted(tmp_path, monkeypatch, change):
    args, _ = setup(tmp_path, monkeypatch)
    path = Path(args.directory) / "replica3/result.json"
    row = json.loads(path.read_text())
    change(row)
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        measure.publish(args)
    for root in args.root:
        assert json.loads(Path(root, "cell.json").read_text())["status"] == "failed"
    with pytest.raises(RuntimeError, match="failed"):
        measure.wait(args, storage=Storage("local"), poll=0.001)


def test_one_copy_never_releases_waiting_nodes(tmp_path, monkeypatch):
    args, ident = setup(tmp_path, monkeypatch)
    Path(args.root[0]).mkdir()
    Path(args.root[0], "cell.json").write_text(json.dumps(dict(identity=ident, status="complete")))
    with pytest.raises(TimeoutError):
        measure.wait(args, storage=Storage("local"), poll=0.001)


def test_node_local_platform_directory_does_not_block_other_nodes(tmp_path, monkeypatch):
    args, _ = setup(tmp_path, monkeypatch)
    measure.publish(args)
    node_zero_platform = args.root[1]
    args.root[1] = str(tmp_path / "node7-separate-output")
    args.directory = str(tmp_path / "node7-local")
    class PeerStorage(Storage):
        def object_size(self, uri):
            assert not uri.startswith(node_zero_platform)
            return super().object_size(uri)
        def read_control(self, uri, *a, **k):
            assert not uri.startswith(node_zero_platform)
            return super().read_control(uri, *a, **k)
    cell = measure.wait(args, storage=PeerStorage("local"), poll=0.001)
    assert cell["status"] == "complete"
    assert not Path(args.root[1]).exists()


def test_forged_single_copy_proof_cannot_release_peers(tmp_path, monkeypatch):
    args, _ = setup(tmp_path, monkeypatch)
    measure.publish(args)
    marker = Path(args.shared_root, "completion.json")
    proof = json.loads(marker.read_text())
    proof["destinations"].pop()
    marker.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="two verified"):
        measure.wait(args, storage=Storage("local"), poll=0.001)


def test_capacity_limit_remains_missing_quality_not_failed_training(tmp_path, monkeypatch):
    args, _ = setup(tmp_path, monkeypatch)
    path = Path(args.directory) / "replica0/result.json"
    row = json.loads(path.read_text())
    row.update(status="capacity_limit", error="device OOM")
    path.write_text(json.dumps(row))
    measure.publish(args)
    cell = measure.wait(args, storage=Storage("local"), poll=0.001)
    assert cell["status"] == "capacity_limit" and cell["quality"] is None


def test_eight_independent_devices_and_native_cli_no_inherited_collective(tmp_path, monkeypatch):
    args, ident = setup(tmp_path, monkeypatch)
    args.directory = str(tmp_path / "fresh")
    calls = []
    monkeypatch.setenv("WORLD_SIZE", "64")
    monkeypatch.setenv("MASTER_ADDR", "old-master")
    monkeypatch.setenv("GROUP_RANK", "7")
    class FakeProcess:
        returncode = 0
        def __init__(self, command, **kwargs):
            calls.append((command, kwargs["env"]))
            out = Path(command[command.index("--output")+1])
            (out / "result.json").write_text(json.dumps(dict(status="complete")))
        def poll(self):
            return self.returncode
    monkeypatch.setattr(measure.subprocess, "Popen", FakeProcess)
    measure.workers(args)
    assert len(calls) == 8
    for rank, (command, env) in enumerate(calls):
        assert env["WORLD_SIZE"] == "1" and env["RANK"] == "0" and env["LOCAL_RANK"] == str(rank)
        assert "MASTER_ADDR" not in env and "GROUP_RANK" not in env
        assert command[command.index("--views")+1] == "16"
        assert command[command.index("--source-receipt")+1] == "source.json"
        assert command[command.index("--cache")+1] == "sealed"
    with pytest.raises(FileExistsError, match="attempt exists"):
        measure.workers(args)
