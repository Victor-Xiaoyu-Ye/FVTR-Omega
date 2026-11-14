"""Output visibility is checked before the expensive distributed experiment."""

import errno
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_ablation_storage import publish_node, wait_all
from fvtr.io.storage import Storage


def test_shared_platform_and_owner_visible_to_all_eight_nodes(tmp_path):
    roots = [str(tmp_path / "platform"), str(tmp_path / "owner")]
    storage = Storage("local")
    identities = []
    for node in range(8):
        identities.append(publish_node(storage, roots, "fresh", node, 8, tmp_path / f"local{node}", {"sha256": "a"*64}))
    for node, identity in enumerate(identities):
        result = wait_all(storage, identity, tmp_path / f"local{node}", timeout=0.01, poll=0.001)
        assert result["status"] == "passed" and result["markers_verified"] == 16


def test_different_node_local_outputs_fail_before_any_model_can_start(tmp_path):
    storage = Storage("local")
    identity = None
    for node in range(8):
        roots = [str(tmp_path / f"node{node}-private-platform"), str(tmp_path / "owner")]
        current = publish_node(storage, roots, "fresh", node, 8, tmp_path / f"local{node}", {"sha256": "a"*64})
        if node == 0:
            identity = current
    with pytest.raises(ValueError, match="FVTR_SHARED_OUTPUT_ROOT"):
        wait_all(storage, identity, tmp_path / "local0", timeout=0.01, poll=0.001)


def test_missing_peer_is_bounded_and_names_the_shared_output_remedy(tmp_path):
    storage = Storage("local")
    roots = [str(tmp_path / "platform"), str(tmp_path / "owner")]
    identity = publish_node(storage, roots, "fresh", 0, 8, tmp_path / "local0", {"sha256": "a"*64})
    with pytest.raises(TimeoutError, match="FVTR_SHARED_OUTPUT_ROOT"):
        wait_all(storage, identity, tmp_path / "local0", timeout=0.01, poll=0.001)


def test_stale_own_marker_cannot_authorize_another_allocation(tmp_path):
    storage = Storage("local")
    roots = [str(tmp_path / "platform"), str(tmp_path / "owner")]
    publish_node(storage, roots, "fresh", 0, 8, tmp_path / "local0", {"sha256": "a"*64})
    with pytest.raises(ValueError, match="fresh ABLATION_ATTEMPT_ID"):
        publish_node(storage, roots, "fresh", 0, 8, tmp_path / "retry0", {"sha256": "a"*64})


def test_output_mount_rejects_rename_but_all_eight_nodes_can_publish(tmp_path, monkeypatch):
    """ModelArts permits copyfile/close but returns EPERM for atomic replace."""
    platform = tmp_path / "platform"
    roots = [str(platform), str(tmp_path / "owner")]
    replace = os.replace

    def reject_mounted_replace(source, destination, *args, **kwargs):
        if Path(destination).is_relative_to(platform):
            raise PermissionError(errno.EPERM, "Operation not permitted", str(destination))
        return replace(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", reject_mounted_replace)
    storage = Storage("local")
    identities = [
        publish_node(storage, roots, "mount", node, 8, tmp_path / f"local{node}", {"sha256": "a"*64})
        for node in range(8)
    ]
    for node, identity in enumerate(identities):
        result = wait_all(storage, identity, tmp_path / f"local{node}", timeout=2, poll=0.001)
        assert result["markers_verified"] == 16
    assert not list(platform.rglob("*.partial.*"))


def test_peer_partial_copy_is_retried_without_authorizing_incomplete_json(tmp_path, monkeypatch):
    storage = Storage("local")
    roots = [str(tmp_path / "platform"), str(tmp_path / "owner")]
    for node in range(8):
        identity = publish_node(storage, roots, "partial", node, 8, tmp_path / f"local{node}", {"sha256": "a"*64})
    peer = roots[0] + "/launcher/output-visibility/partial/node7.json"
    original_read = storage.read_control
    reads = []

    def partial_once(uri):
        if uri == peer:
            reads.append(uri)
            if len(reads) == 1:
                return b'{"schema": '
        return original_read(uri)

    monkeypatch.setattr(storage, "read_control", partial_once)
    assert wait_all(storage, identity, tmp_path / "local0", timeout=2, poll=0.001)["status"] == "passed"
    assert len(reads) == 2


def test_corrupt_copy_still_fails_writer_readback(tmp_path, monkeypatch):
    storage = Storage("local")
    original_copy = storage.copy

    def corrupt_copy(source, target):
        original_copy(source, target)
        Path(target).write_text(json.dumps({"status": "wrong"}), encoding="utf-8")

    monkeypatch.setattr(storage, "copy", corrupt_copy)
    with pytest.raises(IOError, match="marker readback differs"):
        publish_node(storage, [str(tmp_path / "platform"), str(tmp_path / "owner")], "corrupt", 0, 8, tmp_path / "local0", {"sha256": "a"*64})


@pytest.mark.parametrize("partial", [b"", b'{"schema": '])
def test_truncated_peer_never_passes_visibility(tmp_path, partial):
    storage = Storage("local")
    roots = [str(tmp_path / "platform"), str(tmp_path / "owner")]
    for node in range(8):
        identity = publish_node(storage, roots, "broken", node, 8, tmp_path / f"local{node}", {"sha256": "a"*64})
    Path(roots[0], "launcher/output-visibility/broken/node7.json").write_bytes(partial)
    with pytest.raises(TimeoutError, match="node.*7"):
        wait_all(storage, identity, tmp_path / "local0", timeout=0.01, poll=0.001)
