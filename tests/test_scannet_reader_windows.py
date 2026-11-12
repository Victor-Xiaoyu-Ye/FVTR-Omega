"""Published records are consumed directly, including after LRU eviction."""

from unittest.mock import patch

import pytest
from test_scannet_multiframe import build, source  # noqa: F401

from fvtr.data import scannet_windows
from fvtr.data.scannetpp import ScanNetPPOnline
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import sha256


def test_reader_never_replans_pinned_windows(source):  # noqa: F811 -- pytest fixture
    local, _ = build(source)
    manifest = local / multi.MANIFEST
    with (
        patch.object(
            scannet_windows,
            "four_view_windows",
            side_effect=AssertionError("replanned"),
        ),
        patch.object(
            scannet_windows,
            "windows_for_policy",
            side_effect=AssertionError("replanned"),
        ),
    ):
        reader = ScanNetPPOnline(
            manifest,
            "train",
            views=4,
            window_policy=scannet_windows.POLICY,
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
        assert reader.fingerprint == sha256(manifest)
        first = reader[31]
        reader._records.clear()
        second = reader[31]
        assert first["frame_ids"] == second["frame_ids"]
        assert first["reference_index"] == second["reference_index"] == 0
        descriptor = reader.scenes[0]
        record = manifest.parent / descriptor["record_path"]
        record.write_bytes(record.read_bytes() + b" ")
        reader._records.clear()
        with pytest.raises(ValueError, match="SHA256|record"):
            reader._scene_record(descriptor)
