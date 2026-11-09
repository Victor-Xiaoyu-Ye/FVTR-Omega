"""Snapshot reuse must not GET absent objects or weaken mandatory SHA checks."""

import json
from pathlib import Path

import pytest

from fvtr.io import dataset_preparation as preparation
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage


@pytest.fixture
def publication(tmp_path):
    local = tmp_path / "source"
    relative = "manifests/records/scene.json"
    atomic_json(local / relative, {"frames": ["first", "second"]})
    atomic_json(
        local / "bundle.json",
        {
            "schema": "fvtr-experiment-v1",
            "files": [{"path": relative, "sha256": sha256(local / relative)}],
        },
    )
    roots = [(tmp_path / name).as_posix() for name in ("mirror-a", "mirror-b")]
    return local, relative, roots


def publish(case, storage):
    local, relative, roots = case
    return preparation.publish_snapshot(
        storage, roots, local, {"version": 1}, [relative],
        lambda *_: None, reuse_existing=True,
    )


def test_initial_publish_never_checksums_unpublished_objects(publication, monkeypatch):
    storage = Storage("local", retries=1)
    checksums = []
    original = storage.checksum

    def checked(uri):
        checksums.append(uri)
        assert Path(uri).is_file(), "Pre-upload GET would cause repeated OBS 404s"
        return original(uri)

    monkeypatch.setattr(storage, "checksum", checked)
    ready = publish(publication, storage)
    assert len(checksums) == 4  # One payload + bundle, on both mirrors.
    for root in publication[2]:
        assert json.loads((Path(root) / "ready.json").read_text()) == ready


def test_partial_snapshot_reuses_valid_repairs_bad_and_copies_missing(
    publication, monkeypatch
):
    local, relative, roots = publication
    storage = Storage("local", retries=1)
    ready = publish(publication, storage)
    snapshot = ready["snapshot"]
    damaged = Path(roots[0]) / snapshot / relative
    missing = Path(roots[1]) / snapshot / relative
    damaged.write_bytes(b"corrupt")
    missing.unlink()
    original_copy, original_checksum = storage.copy, storage.checksum
    copied, checked = [], []

    def copy(src, dst):
        copied.append(Path(dst))
        return original_copy(src, dst)

    def checksum(uri):
        checked.append(Path(uri))
        assert Path(uri).is_file(), "Known missing objects must be copied first"
        return original_checksum(uri)

    monkeypatch.setattr(storage, "copy", copy)
    monkeypatch.setattr(storage, "checksum", checksum)
    assert publish(publication, storage) == ready
    payload_copies = [p for p in copied if "snapshots" in p.parts]
    assert payload_copies == [damaged, missing]
    assert checked.count(damaged) == 2  # Detect corruption, then verify repair.
    assert checked.count(missing) == 1  # Verify after copy only.
    assert damaged.read_bytes() == missing.read_bytes() == (local / relative).read_bytes()


def test_list_failure_is_fatal_but_other_destination_is_attempted(
    publication, monkeypatch
):
    storage = Storage("local", retries=1)
    ready = publish(publication, storage)
    original_list = storage.list
    listed = []

    def listing(prefix, delimiter="/"):
        if delimiter == "":
            listed.append(prefix)
            if prefix.startswith(publication[2][0]):
                raise PermissionError("Injected LIST permission failure")
        return original_list(prefix, delimiter)

    monkeypatch.setattr(storage, "list", listing)
    with pytest.raises(IOError, match="LIST permission failure"):
        publish(publication, storage)
    assert listed == [root + "/" + ready["snapshot"] for root in publication[2]]
    report = json.loads((publication[0] / "input_publication.json").read_text())
    assert report["status"] == "failed" and len(report["errors"]) == 1


def test_failed_readback_never_publishes_ready_for_that_mirror(
    publication, monkeypatch
):
    storage = Storage("local", retries=1)
    copy = storage.copy
    local, relative, roots = publication

    def corrupt(src, dst):
        copy(src, dst)
        if dst.startswith(roots[0]) and dst.endswith(relative):
            Path(dst).write_bytes(b"damaged-after-upload")

    monkeypatch.setattr(storage, "copy", corrupt)
    with pytest.raises(IOError, match="snapshot checksum differs"):
        publish(publication, storage)
    assert not (Path(roots[0]) / "ready.json").exists()
    assert (Path(roots[1]) / "ready.json").exists()
    report = json.loads((local / "input_publication.json").read_text())
    assert report["status"] == "failed" and len(report["errors"]) == 1
