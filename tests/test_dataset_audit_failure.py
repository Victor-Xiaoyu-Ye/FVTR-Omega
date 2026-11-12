"""A fatal scene is durable and visible before a node finishes its shard."""

import json
from types import SimpleNamespace

import pytest

from fvtr.io.dataset_preparation import prepare_inputs
from fvtr.io.storage import Storage


def test_scene_failure_is_published_before_audit_returns(tmp_path, capsys):
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    local = tmp_path / "local"
    callbacks = []
    failure = dict(
        scene_id="scene-a",
        error_type="OSError",
        error="missing depth",
        kind="fatal_window_error",
        diagnostics={"frame": "original_17"},
    )

    def audit(*args):
        callbacks[0](failure)
        for root in roots:
            statuses = list((tmp_path / root).rglob("node0.json"))
            states = [json.loads(p.read_text()) for p in statuses]
            assert any(s.get("status") == "failed" for s in states)
            assert any(s.get("failure") == failure for s in states)
        raise RuntimeError("audit stopped immediately")

    operations = SimpleNamespace(
        bind_audit_failure=callbacks.append,
        read_source_index=lambda *args: {"scenes": ["scene-a"]},
        audit_shard=audit,
    )
    with pytest.raises(RuntimeError, match="stopped immediately"):
        prepare_inputs(
            roots,
            local,
            operations,
            {"schema": "fixture"},
            attempt_id="fresh",
            backend="local",
            storage=Storage("local"),
        )
    assert json.loads((local / "audit_failure.json").read_text())["failure"] == failure
    status = json.loads((local / "preparation_status.json").read_text())
    assert status["status"] == "failed"
    for root in roots:
        payload = json.loads((tmp_path / root / status["diagnostic_path"]).read_text())
        assert payload["failure"] == failure
    assert "dataset_audit_failed" in capsys.readouterr().out
    assert not any((tmp_path / "a").rglob("ready.json"))
