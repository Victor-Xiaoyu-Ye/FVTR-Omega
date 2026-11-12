"""Reused semantics must still bind every byte and the entire parent contract."""

import copy
import json

import pytest

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.scannet_prepared_validation import PreparedRecords, VerifiedSemanticCache


def record(root, name, payload):
    path = root / "manifests/records" / f"{name}.json"
    atomic_json(path, payload)
    return {
        "id": name,
        "record_path": f"records/{name}.json",
        "record_sha256": sha256(path),
        "record_bytes": path.stat().st_size,
        "split": "train",
        "frames": 16,
    }


@pytest.fixture
def case(tmp_path):
    source, local = tmp_path / "parent", tmp_path / "derived"
    raw = {"id": "a", "frames": [{"camera": [1, 2, 3]}]}
    descriptor = record(source, "a", raw)
    parent = {
        "scenes": [descriptor],
        "roots": ["obs://original"],
        "data_transform": {"resolution": [960, 1280]},
        "convention": "OpenCV",
    }
    atomic_json(source / "manifests/scannetpp.json", parent)
    atomic_json(source / "bundle.json", {"pinned": True})
    windows = {"a": [[str(i) for i in range(16)]]}
    recipe = {
        "scene_ids": ["a"],
        "window_policy": "connected16_v1",
        "parent_manifest_sha256": sha256(source / "manifests/scannetpp.json"),
        "parent_bundle_sha256": sha256(source / "bundle.json"),
    }
    derived = record(local, "a", dict(raw, training_windows=windows["a"]))
    manifest = dict(
        parent,
        scenes=[derived],
        window_policy=recipe["window_policy"],
        parent_manifest_sha256=recipe["parent_manifest_sha256"],
    )
    return source, local, recipe, windows, manifest


def test_exact_parent_plus_window_plan(case):
    source, local, recipe, windows, manifest = case
    check = PreparedRecords(source, recipe, windows)
    check.validate_manifest(manifest)
    assert (
        check.record(local, manifest["scenes"][0])["training_windows"] == windows["a"]
    )


@pytest.mark.parametrize(
    "change", ["camera", "windows", "descriptor", "bytes", "parent_bytes"]
)
def test_modified_record_cannot_hide_behind_new_descriptor_sha(case, change):
    source, local, recipe, windows, manifest = case
    check = PreparedRecords(source, recipe, windows)
    descriptor = manifest["scenes"][0]
    path = local / "manifests" / descriptor["record_path"]
    payload = json.loads(path.read_text())
    if change == "camera":
        payload["frames"][0]["camera"][0] = 99
    elif change == "windows":
        payload["training_windows"][0].reverse()
    elif change == "descriptor":
        descriptor["split"] = "val"
    elif change == "bytes":
        path.write_text("corrupt")
    else:
        (source / "manifests/records/a.json").write_text("corrupt")
    if change in ("camera", "windows"):
        descriptor = record(local, "a", payload)
    with pytest.raises(ValueError):
        check.record(local, descriptor)


@pytest.mark.parametrize(
    "change", ["roots", "convention", "transform", "duplicate", "unknown"]
)
def test_manifest_cannot_change_parent_contract(case, change):
    source, _, recipe, windows, manifest = case
    altered = copy.deepcopy(manifest)
    if change == "roots":
        altered["roots"] = ["obs://other"]
    elif change == "convention":
        altered["convention"] = "OpenGL"
    elif change == "transform":
        altered["data_transform"]["resolution"] = [256, 448]
    elif change == "duplicate":
        altered["scenes"] *= 2
    else:
        altered["extra"] = True
    with pytest.raises(ValueError):
        PreparedRecords(source, recipe, windows).validate_manifest(altered)


def seal(root, value):
    atomic_json(root / "data.json", value)
    atomic_json(
        root / "bundle.json",
        {
            "schema": "fvtr-experiment-v1",
            "files": [{"path": "data.json", "sha256": sha256(root / "data.json")}],
        },
    )


def test_semantic_memo_still_revalidates_payload_bytes(tmp_path):
    calls = []
    seal(tmp_path, {"original": True})
    check = VerifiedSemanticCache(lambda *args: calls.append(args), ("data.json",))
    check(tmp_path, {"version": 1})
    check(tmp_path, {"version": 1})
    assert len(calls) == 1
    (tmp_path / "data.json").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        check(tmp_path, {"version": 1})
    assert len(calls) == 1
    seal(tmp_path, {"new": True})
    check(tmp_path, {"version": 1})
    check(tmp_path, {"version": 2})
    assert len(calls) == 3


def test_failed_semantics_are_never_memoized(tmp_path):
    seal(tmp_path, {"original": True})
    calls = []

    def reject(*args):
        calls.append(args)
        raise ValueError("invalid semantics")

    check = VerifiedSemanticCache(reject, ("data.json",))
    for _ in range(2):
        with pytest.raises(ValueError, match="invalid semantics"):
            check(tmp_path, {})
    assert len(calls) == 2
