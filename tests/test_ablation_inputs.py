"""Sealed reuse must stage training scenes too, never reconstruct windows."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from fvtr.io.ablation_inputs import stage_metadata
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage


def source(tmp_path, views=16, bad_record=False):
    experiment, bundle = "sealed-test", "a" * 64
    root = tmp_path / "owner/fvtr_omega/dependencies/experiments" / experiment
    snap = root / "snapshots" / bundle
    scenes = []
    for split in ("train", "val"):
        record = snap / "manifests/records" / (split + ".json")
        atomic_json(
            record, {"id": split, "opaque_precomputed_training_windows": [1, 2]}
        )
        scenes.append(
            {
                "id": split,
                "split": split,
                "record_path": f"records/{split}.json",
                "record_sha256": sha256(record),
            }
        )
    if bad_record:
        scenes[0]["record_path"] = "../escape.json"
    manifest = snap / "manifests/scannetpp.json"
    windows = snap / "manifests" / f"scannetpp_eval_{views}v.json"
    atomic_json(manifest, {"scenes": scenes})
    atomic_json(windows, {"fixed": ["val"]})
    atomic_json(
        root / "ready.json",
        {"bundle_sha256": bundle, "snapshot": f"snapshots/{bundle}"},
    )
    return (
        {
            "experiment": experiment,
            "bundle": None,
            "files": {
                "manifests/scannetpp.json": sha256(manifest),
                f"manifests/scannetpp_eval_{views}v.json": sha256(windows),
            },
        },
        root,
        snap,
    )


def test_all_training_records_cached_reused_without_remote_reads(tmp_path):
    spec, root, _ = source(tmp_path)
    with patch("fvtr.io.ablation_inputs.input_spec", return_value=spec):
        result = stage_metadata(
            tmp_path / "cache", str(tmp_path / "owner"), 16, storage=Storage("local")
        )
        assert result["records"] == 2 and result["training_records"]
        assert (Path(result["local"]) / "manifests/records/train.json").is_file()
        root.rename(root.with_name("source-now-unavailable"))
        with patch.object(Storage, "copy", side_effect=AssertionError("remote call")):
            again = stage_metadata(
                tmp_path / "cache",
                str(tmp_path / "owner"),
                16,
                storage=Storage("local"),
            )
        assert result == again


def test_validation_anchor_does_not_stage_training_records(tmp_path):
    spec, _, _ = source(tmp_path, 4)
    with patch("fvtr.io.ablation_inputs.input_spec", return_value=spec):
        result = stage_metadata(
            tmp_path / "cache", str(tmp_path / "owner"), 4, storage=Storage("local")
        )
    assert result["records"] == 1 and not result["training_records"]
    assert not (Path(result["local"]) / "manifests/records/train.json").exists()


def test_existing_experiment_cache_is_verified_and_reused(tmp_path):
    spec, root, snap = source(tmp_path)
    old = tmp_path / "experiments" / spec["experiment"]
    old.parent.mkdir()
    snap.rename(old)
    atomic_json(old / "ready.json", json.loads((root / "ready.json").read_text()))
    root.rename(root.with_name("no-remote"))
    with patch("fvtr.io.ablation_inputs.input_spec", return_value=spec):
        result = stage_metadata(
            tmp_path / "cache",
            str(tmp_path / "owner"),
            16,
            storage=Storage("local"),
            reuse_dirs=[old.parent],
        )
    assert result["records"] == 2


@pytest.mark.parametrize("fault", ["corrupt", "missing"])
def test_record_failure_is_not_accepted_as_ready(tmp_path, fault):
    spec, _, snap = source(tmp_path)
    record = snap / "manifests/records/train.json"
    if fault == "corrupt":
        record.write_text("{}")
    else:
        record.unlink()
    with (
        patch("fvtr.io.ablation_inputs.input_spec", return_value=spec),
        pytest.raises(IOError),
    ):
        stage_metadata(
            tmp_path / "cache", str(tmp_path / "owner"), 16, storage=Storage("local")
        )


def test_manifest_record_path_cannot_escape_snapshot(tmp_path):
    spec, _, _ = source(tmp_path, bad_record=True)
    with (
        patch("fvtr.io.ablation_inputs.input_spec", return_value=spec),
        pytest.raises(ValueError, match="record path"),
    ):
        stage_metadata(
            tmp_path / "cache", str(tmp_path / "owner"), 16, storage=Storage("local")
        )
