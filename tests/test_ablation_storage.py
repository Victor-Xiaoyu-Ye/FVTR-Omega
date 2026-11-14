"""Output visibility is checked before the expensive distributed experiment."""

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
