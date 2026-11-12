"""Pinned historical anchors remain exact without repeating scene algorithms."""

import copy
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import test_scannet_experiment as parent_fixtures

from fvtr.io import scannet_anchor_reuse as reuse
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import atomic_json, sha256


@pytest.fixture(scope="module", params=[4, 8])
def reviewed_snapshot(request, tmp_path_factory):
    """Build each genuine historical format once; each test gets separate copies."""
    case = parent_fixtures.ScanNetPreparationTest()
    case.setUp()
    try:
        # The base fixture has fewer than eight valid frames. Extend its tiny
        # RGB/depth/camera source before running the original preparation code.
        for name in case.recipe["scene_ids"]:
            path = case.source / name / "scene_meta.json"
            meta = multi.read_json(path)
            first = meta["frames"][0]
            for index in range(10, 24):
                frame = f"DSC{index:05d}"
                entry = copy.deepcopy(first)
                entry.update(frame_name=frame, transform_matrix=np.eye(4).tolist())
                entry["transform_matrix"][0][3] = index * 0.001
                for key, folder, suffix in (
                    ("image", "images", "jpg"),
                    ("anon_mask", "anon_masks", "jpg"),
                    ("rendered_depth", "rendered_depth", "exr"),
                ):
                    entry[key] = f"{folder}/{frame}.{suffix}"
                    (case.source / name / entry[key]).write_bytes(
                        (case.source / name / first[key]).read_bytes()
                    )
                entry["file_path"] = entry["image"]
                meta["frames"].append(entry)
            covpath = "covisibility/v0/pairwise_covisibility--24x24.npy"
            cov = np.full((24, 24), 80, np.float32)
            np.fill_diagonal(cov, 100)
            np.save(case.source / name / covpath, cov)
            meta["scene_modalities"]["pairwise_covisibility"]["scene_key"] = covpath
            atomic_json(path, meta)
        case.prepare()
        base = tmp_path_factory.mktemp(f"historical_{request.param}v")
        roots = [str(base / "a"), str(base / "b")]
        local = base / "local"
        ready = multi.prepare_inputs(
            roots,
            local,
            case.local,
            views=request.param,
            evaluation_scenes=1,
            windows_per_scene=1,
            attempt_id="original",
            workers=1,
            timeout=30,
            backend="local",
            storage=case.storage,
        )
        yield {
            "case": case,
            "views": request.param,
            "roots": roots,
            "local": local,
            "ready": ready,
        }
    finally:
        case.doCleanups()


@pytest.fixture
def sealed(reviewed_snapshot, monkeypatch, tmp_path):
    """Only test pins vary; production pins remain immutable reviewed constants."""
    base = reviewed_snapshot
    views = base["views"]
    roots = [str(tmp_path / "original-a"), str(tmp_path / "original-b")]
    local = tmp_path / "original-local"
    parent = tmp_path / "parent"
    shutil.copytree(base["local"], local)
    shutil.copytree(base["case"].local, parent)
    for original, target in zip(base["roots"], roots):
        shutil.copytree(original, target)
    ready = base["ready"]
    kind = "four" if views == 4 else "eight"
    spec = copy.deepcopy(reuse.INPUTS[kind])
    spec["bundle"] = ready["bundle_sha256"]
    spec["files"] = {name: sha256(local / name) for name in spec["files"]}
    monkeypatch.setitem(reuse.INPUTS, kind, spec)
    return {
        "case": base["case"],
        "parent": parent,
        "views": views,
        "roots": roots,
        "local": local,
        "ready": ready,
        "cache": tmp_path / "cache",
    }


def stage(sealed, **kwargs):
    options = {
        "views": sealed["views"],
        "attempt_id": "reuse",
        "timeout": 30,
        "backend": "local",
        "interval": 0.01,
        "storage": sealed["case"].storage,
    }
    options.update(kwargs)
    roots = options.pop("roots", sealed["roots"])
    local = options.pop("local", sealed["cache"])
    return reuse.stage_anchors(roots, local, sealed["parent"], **options)


def test_three_nodes_reuse_exact_bytes_and_leader_repairs_missing_mirror(sealed):
    roots = [sealed["roots"][0], str(sealed["cache"].parent / "new-output")]
    copied = []
    storage = sealed["case"].storage
    original = storage.copy

    def copy_recorded(src, dst):
        copied.append((str(src), str(dst)))
        return original(src, dst)

    forbidden = AssertionError("Anchor reuse must not rerun scene algorithms")
    with (
        patch.object(multi, "WindowBuilder", side_effect=forbidden),
        patch.object(multi, "windows_for_policy", side_effect=forbidden),
        patch.object(multi, "ScanNetPPOnline", side_effect=forbidden),
        patch.object(multi, "load_frame", side_effect=forbidden),
        patch.object(multi, "load_geometry_frame", side_effect=forbidden),
        patch.object(storage, "copy", side_effect=copy_recorded),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        results = list(
            pool.map(
                lambda rank: stage(
                    sealed,
                    roots=roots,
                    local=sealed["cache"] / f"node{rank}",
                    nodes=3,
                    node_rank=rank,
                ),
                range(3),
            )
        )
    assert results == [sealed["ready"]] * 3
    files = json.loads((sealed["local"] / "bundle.json").read_text())["files"]
    for root in roots:
        assert multi.read_json(Path(root) / "ready.json") == sealed["ready"]
        for item in files:
            assert (
                sha256(Path(root) / sealed["ready"]["snapshot"] / item["path"])
                == item["sha256"]
            )
    snapshot_copies = [(src, dst) for src, dst in copied if "/snapshots/" in dst]
    assert snapshot_copies
    assert all("node0" in src and roots[1] in dst for src, dst in snapshot_copies)
    for rank in range(3):
        receipt = multi.read_json(
            sealed["cache"] / f"node{rank}" / "anchor_reuse_receipt.json"
        )
        assert receipt["ready"] == sealed["ready"]
        assert not receipt["source_audit_rerun"]
        assert not receipt["window_selection_rerun"]


def test_missing_ready_never_rebuilds_even_with_valid_local_snapshot(sealed):
    for root in sealed["roots"]:
        (Path(root) / "ready.json").unlink()
    with (
        patch.object(multi, "WindowBuilder", side_effect=AssertionError("rebuild")),
        pytest.raises(FileNotFoundError, match="anchor ready is required"),
    ):
        stage(sealed, local=sealed["local"])


def test_damaged_local_and_remote_records_repair_from_intact_copy(sealed):
    bundle = multi.read_json(sealed["local"] / "bundle.json")
    record = next(
        item["path"] for item in bundle["files"] if "/records/" in item["path"]
    )
    expected = (sealed["local"] / record).read_bytes()
    (sealed["local"] / record).write_bytes(b"damaged local record")
    damaged = Path(sealed["roots"][1]) / sealed["ready"]["snapshot"] / record
    damaged.write_bytes(b"damaged remote record")
    assert stage(sealed, local=sealed["local"]) == sealed["ready"]
    assert (sealed["local"] / record).read_bytes() == expected
    assert damaged.read_bytes() == expected


def test_other_well_formed_ready_cannot_replace_reviewed_anchor(sealed):
    # A new well-formed SHA/ready cannot authorize a different historical bundle.
    for root in sealed["roots"]:
        changed = dict(
            sealed["ready"], bundle_sha256="a" * 64, snapshot="snapshots/" + "a" * 64
        )
        atomic_json(Path(root) / "ready.json", changed)
    with pytest.raises(ValueError, match="differs from reviewed bundle"):
        stage(sealed)


def test_conflicting_ready_recipe_fails_before_publication(sealed):
    marker = Path(sealed["roots"][1]) / "ready.json"
    atomic_json(marker, dict(sealed["ready"], recipe_sha256="b" * 64))
    with pytest.raises(ValueError, match="ready mirrors disagree"):
        stage(sealed)


def test_parent_bundle_identity_must_match_even_when_anchors_are_intact(sealed):
    path = sealed["parent"] / "bundle.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="parent_bundle_sha256"):
        stage(sealed)


def test_unverifiable_second_copy_cannot_complete(sealed):
    storage = sealed["case"].storage
    original = storage.checksum
    failed = str(
        Path(sealed["roots"][1]) / sealed["ready"]["snapshot"] / reuse.MANIFEST
    )

    def corrupt_readback(uri):
        value = original(uri)
        return dict(value, sha256="f" * 64) if Path(uri) == Path(failed) else value

    with (
        patch.object(storage, "checksum", side_effect=corrupt_readback),
        pytest.raises(OSError, match="input publication failed"),
    ):
        stage(sealed)
    assert not (sealed["cache"] / "anchor_reuse_receipt.json").exists()
