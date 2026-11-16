"""Archive recovery preserves exact validation identities, not new window planning."""

import copy
import json

import pytest

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.paper_eval import extended_data as data
from fvtr.paper_eval.study import BASE_HASHES, CHECKPOINT_SHA, input_spec


def fixture(tmp_path, monkeypatch):
    sealed, archive, output = (
        tmp_path / name for name in ("sealed", "archive", "output")
    )
    scenes = []
    for i in range(12):
        scene = f"scene{i:02d}"
        frames = [f"frame{j}" for j in range(4)]
        record = {
            "id": scene,
            "split": "val",
            "frames": frames,
            "source_indices": dict(zip(frames, range(4))),
            "frame_entries": {f: {"frame_name": f} for f in frames},
            "payload_sha256": {
                f: {
                    "image": "a" * 64,
                    "rendered_depth": "b" * 64,
                    "anon_mask": "c" * 64,
                }
                for f in frames
            },
        }
        path = sealed / "records" / f"{scene}.json"
        atomic_json(path, record)
        scenes.append(
            {
                "id": scene,
                "split": "val",
                "frames": frames,
                "record_path": f"records/{scene}.json",
                "record_sha256": sha256(path),
            }
        )
    manifest = sealed / "scannetpp.json"
    atomic_json(
        manifest, {"scenes": scenes, "roots": {"source_root": "obs://old/source"}}
    )
    monkeypatch.setattr(data, "PARENT_MANIFEST_SHA256", sha256(manifest))
    rows = [
        {
            "sample_index": index,
            "scene_id": f"scene{index // 4:02d}",
            "frame_ids": [f"frame{index % 4}"],
        }
        for index in range(48)
    ]
    for model, identity in (
        ("ours", CHECKPOINT_SHA),
        ("omega", BASE_HASHES["omega_sha256"]),
    ):
        replicas = [
            {
                "replica": r,
                "status": "complete",
                "model": model,
                "model_identity": identity,
                "views": 1,
                "content_hw": [1168, 1752],
                "window_sha256": input_spec(1)["files"][
                    "manifests/scannetpp_eval_1v.json"
                ],
                "rows": rows[r::8],
            }
            for r in range(8)
        ]
        atomic_json(
            archive / "cells" / f"r1752x1168_1v_{model}" / "cell.json",
            {"status": "complete", "replicas": replicas},
        )
    return manifest, archive, output


def test_recovery_relocates_bucket_without_claiming_original_window_bytes(
    tmp_path, monkeypatch
):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    receipt = data.export_windows(manifest, archive, output, [1])
    dataset = data.ArchivedScanNetWindows(
        output, 1, "obs://new/source/", expected_sha256=receipt["sha256"]
    )
    assert len(dataset) == 48
    assert dataset.roots == {"source_root": "obs://new/source"}
    assert (
        dataset.original_window_sha256
        == input_spec(1)["files"]["manifests/scannetpp_eval_1v.json"]
    )
    assert dataset.window_fingerprint != dataset.original_window_sha256
    assert dataset.recovery == "archived_rows_recovery"
    assert dataset.rows[8] == {
        "sample_index": 8,
        "scene_id": "scene02",
        "frame_ids": ["frame0"],
    }


@pytest.mark.parametrize("defect", ["missing", "reordered", "wrong_peer_frames"])
def test_missing_order_and_cross_model_disagreement_fail_export(
    tmp_path, monkeypatch, defect
):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    path = archive / "cells/r1752x1168_1v_omega/cell.json"
    value = json.loads(path.read_text())
    rows = value["replicas"][0]["rows"]
    if defect == "missing":
        rows.pop()
    elif defect == "reordered":
        rows.reverse()
    else:
        rows[0]["frame_ids"] = ["frame1"]
    atomic_json(path, value)
    with pytest.raises(ValueError, match="samples|disagree"):
        data.export_windows(manifest, archive, output, [1])


def test_training_scene_cannot_enter_validation_replay(tmp_path, monkeypatch):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    value = json.loads(manifest.read_text())
    value["scenes"][0]["split"] = "train"
    atomic_json(manifest, value)
    monkeypatch.setattr(data, "PARENT_MANIFEST_SHA256", sha256(manifest))
    with pytest.raises(ValueError, match="non-validation"):
        data.export_windows(manifest, archive, output, [1])


def test_sealed_record_hash_cannot_be_changed(tmp_path, monkeypatch):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    path = manifest.parent / "records/scene00.json"
    value = json.loads(path.read_text())
    value["payload_sha256"]["frame0"]["image"] = "d" * 64
    atomic_json(path, value)
    with pytest.raises(ValueError, match="record SHA256"):
        data.export_windows(manifest, archive, output, [1])


def test_recovered_bundle_and_evidence_are_hash_bound(tmp_path, monkeypatch):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    receipt = data.export_windows(manifest, archive, output, [1])
    original = json.loads((output / "windows/1v.json").read_text())
    changed = copy.deepcopy(original)
    changed["windows"][0]["frame_ids"] = ["frame1"]
    atomic_json(output / "windows/1v.json", changed)
    with pytest.raises(ValueError, match="payload SHA256"):
        data.ArchivedScanNetWindows(
            output, 1, "obs://new/source", expected_sha256=receipt["sha256"]
        )


def test_frame_loading_receives_original_payload_hashes(tmp_path, monkeypatch):
    manifest, archive, output = fixture(tmp_path, monkeypatch)
    receipt = data.export_windows(manifest, archive, output, [1])
    dataset = data.ArchivedScanNetWindows(
        output, 1, "obs://new/source", expected_sha256=receipt["sha256"]
    )
    from fvtr.data import scannetpp

    def checked_read(storage, roots, scene_id, entry, expected):
        assert roots["source_root"] == "obs://new/source"
        assert scene_id == "scene00" and entry["frame_name"] == "frame0"
        assert expected == {
            "image": "a" * 64,
            "rendered_depth": "b" * 64,
            "anon_mask": "c" * 64,
        }
        raise ValueError("SHA checked loader invoked")

    monkeypatch.setattr(scannetpp, "load_frame", checked_read)
    with pytest.raises(ValueError, match="SHA checked loader invoked"):
        dataset[0]
