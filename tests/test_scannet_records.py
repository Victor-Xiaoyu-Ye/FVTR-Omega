"""Bounded scene records keep the same metadata and atomic-write guarantees."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.scannet_records import RECORD_LIMIT, write_four_view_record


def large_scene(base, count):
    """Many ordinary camera records and stride<=8 pairs, without fake padding."""
    template = base["frame_entries"][base["frames"][0]]
    checksums = base["payload_sha256"][base["frames"][0]]
    frames = [f"DSC{i:05d}" for i in range(count)]
    entries = {}
    for i, name in enumerate(frames):
        pose = deepcopy(template["transform_matrix"])
        pose[0][3] = i * 0.001
        entries[name] = dict(
            template,
            frame_name=name,
            source_index=i,
            file_path=f"images/{name}.jpg",
            image=f"images/{name}.jpg",
            anon_mask=f"anon_masks/{name}.jpg",
            rendered_depth=f"rendered_depth/{name}.exr",
            transform_matrix=pose,
        )
    pairs = [
        [frames[i], frames[j]]
        for i in range(count)
        for j in range(i + 1, min(count, i + 9))
    ]
    return dict(
        base,
        frames=frames,
        frame_entries=entries,
        source_indices=dict(zip(frames, range(count))),
        payload_sha256={name: checksums for name in frames},
        training_pairs=pairs,
        pair_count=len(pairs),
    )


def test_small_record_keeps_existing_bytes_and_all_fields(tmp_path):
    record = {
        "id": "test",
        "frames": ["帧一"],
        "training_windows": [],
        "nested": {"x": [1.2, True, None]},
    }
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    atomic_json(old, record)
    result = write_four_view_record(new, record)
    assert old.read_bytes() == new.read_bytes()
    assert result == {"record_sha256": sha256(new), "record_bytes": new.stat().st_size}
    assert json.loads(new.read_bytes()) == record


def test_compact_record_still_over_limit_fails_before_replacing_file(tmp_path):
    path = tmp_path / "record.json"
    path.write_bytes(b"original")
    record = {
        "id": "too_big",
        "frames": ["f"],
        "training_windows": [],
        "payload": "x" * RECORD_LIMIT,
    }
    with pytest.raises(
        ValueError, match="after compaction.*too_big.*compact_bytes.*limit_bytes"
    ):
        write_four_view_record(path, record)
    assert path.read_bytes() == b"original"
    assert not list(tmp_path.glob("*.partial.*"))


def test_failed_replace_preserves_existing_record(tmp_path):
    path = tmp_path / "record.json"
    path.write_bytes(b"original")
    with (
        patch("fvtr.io.scannet_records.os.replace", side_effect=OSError("read-only")),
        pytest.raises(OSError, match="read-only"),
    ):
        write_four_view_record(path, {"id": "small"})
    assert path.read_bytes() == b"original"
    assert not list(tmp_path.glob("*.partial.*"))
