"""Reusing sealed receipts avoids writes; bad or missing mirrors are repaired."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from fvtr.io import dataset_preparation as prep
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage


@pytest.fixture
def cache(tmp_path):
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    relative = "window-cache/recipe/scene.json"
    identity = {"recipe_sha256": "recipe", "scene_id": "scene"}
    row = prep._seal({"identity": identity, "window_count": 4})
    local = tmp_path / "local.json"
    paths = [Path(root) / relative for root in roots]
    for path in [local, *paths]:
        atomic_json(path, row)
    storage = Storage("local", retries=1)
    return storage, roots, relative, identity, local, row, paths


def reuse(case, **kwargs):
    storage, roots, relative, identity, local, _, _ = case
    return prep._read_mirrors(
        storage,
        roots,
        relative,
        identity,
        local,
        repair=True,
        require_dual=True,
        immutable=True,
        **kwargs,
    )


@pytest.mark.parametrize("local_bad", [False, True])
def test_valid_mirrors_are_read_without_remote_rewrite_or_control_process(
    cache, local_bad
):
    storage, _, _, _, local, row, _ = cache
    if local_bad:
        local.write_text("broken")
    with (
        patch.object(storage, "copy", wraps=storage.copy) as copies,
        patch.object(storage, "read_control", wraps=storage.read_control) as fresh,
    ):
        assert reuse(cache) == row
    copies.assert_not_called()
    fresh.assert_not_called()
    assert json.loads(local.read_bytes()) == row


@pytest.mark.parametrize("bad_mirror", ["missing", "corrupt", "wrong_identity"])
def test_repairs_only_the_missing_or_invalid_mirror(cache, bad_mirror):
    storage, _, _, _, _, row, paths = cache
    if bad_mirror == "missing":
        paths[1].unlink()
    elif bad_mirror == "corrupt":
        paths[1].write_text("broken")
    else:
        atomic_json(paths[1], prep._seal({"identity": {"scene_id": "other"}}))
    with (
        patch.object(storage, "copy", wraps=storage.copy) as copies,
        patch.object(storage, "read_control", wraps=storage.read_control) as fresh,
    ):
        assert reuse(cache) == row
    assert [Path(call.args[1]) for call in copies.call_args_list] == [paths[1]]
    expected = 1 if bad_mirror == "missing" else 2
    assert [Path(call.args[0]) for call in fresh.call_args_list] == [
        paths[1]
    ] * expected
    assert all(json.loads(path.read_bytes()) == row for path in paths)


def test_local_success_can_restore_both_missing_mirrors(cache):
    storage, _, _, _, _, row, paths = cache
    for path in paths:
        path.unlink()
    with patch.object(storage, "copy", wraps=storage.copy) as copies:
        assert reuse(cache) == row
    assert copies.call_count == 2
    assert all(json.loads(path.read_bytes()) == row for path in paths)


def test_conflicting_valid_receipts_are_never_overwritten(cache):
    storage, _, _, identity, _, _, paths = cache
    atomic_json(paths[1], prep._seal({"identity": identity, "window_count": 9}))
    with (
        patch.object(storage, "copy", wraps=storage.copy) as copies,
        pytest.raises(ValueError, match="mirrors disagree"),
    ):
        reuse(cache)
    copies.assert_not_called()


def test_corrupt_repair_is_not_accepted(cache):
    storage, _, _, _, _, _, paths = cache
    paths[1].unlink()

    def corrupt(source, destination):
        Path(destination).write_text("{}")

    with (
        patch.object(storage, "copy", side_effect=corrupt),
        pytest.raises(OSError, match="receipt readback differs"),
    ):
        reuse(cache)


def test_mutable_exchange_reads_keep_the_fresh_control_path(cache):
    storage, roots, relative, identity, _, row, _ = cache
    with patch.object(storage, "read_control", wraps=storage.read_control) as fresh:
        assert (
            prep._read_mirrors(storage, roots, relative, identity, require_dual=True)
            == row
        )
    assert fresh.call_count == 2


def test_stale_corrupt_data_cache_is_rechecked_before_repair_or_strict_merge(cache):
    storage, roots, relative, identity, _, row, paths = cache
    read_bytes = storage.read_bytes

    def cached(uri, **kwargs):
        return (
            b"broken cached bytes"
            if Path(uri) == paths[1]
            else read_bytes(uri, **kwargs)
        )

    with (
        patch.object(storage, "read_bytes", side_effect=cached),
        patch.object(
            storage, "read_control", side_effect=lambda uri: Path(uri).read_bytes()
        ) as fresh,
        patch.object(storage, "copy", wraps=storage.copy) as copies,
    ):
        assert reuse(cache) == row
        assert (
            prep._read_mirrors(
                storage, roots, relative, identity, require_dual=True, immutable=True
            )
            == row
        )
    assert fresh.call_count == 2
    copies.assert_not_called()
