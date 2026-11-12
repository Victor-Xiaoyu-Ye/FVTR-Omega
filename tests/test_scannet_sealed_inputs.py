"""Published native16 snapshots reuse sealed decisions, never beam or raw geometry."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import test_main16_recovery as recovery_fixtures
import test_sixteen_view as fixtures

from fvtr.io import main16_recovery as recovery
from fvtr.io import scannet_multiframe as multi
from fvtr.io import scannet_sealed_inputs as sealed
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.experiment import fingerprint


@pytest.fixture(scope="module", params=[False, True], ids=["legacy", "recovery"])
def published(request, tmp_path_factory):
    source = fixtures.source.__wrapped__()
    case = next(source)
    try:
        base = tmp_path_factory.mktemp("sealed_native16")
        if request.param:
            recovery_fixtures.extend_training_source(case)
            old, old_roots = recovery_fixtures.old_builder(case, base)
            bad = next(n for n, d in old.descriptors.items() if d["split"] == "train")
            recovery_fixtures.fail_geometry(old, bad)
            for name in old.descriptors:
                if name != bad:
                    old.audit_scene(name)
            local, roots = recovery_fixtures.recover(case, base, old, old_roots)
            ready = multi.read_json(Path(roots[0]) / "ready.json")
        else:
            local, roots, ready = fixtures.build(case, base)
        yield {
            "case": case,
            "local": local,
            "roots": roots,
            "ready": ready,
            "recovery": request.param,
        }
    finally:
        source.close()


@pytest.fixture
def snapshot(published, tmp_path):
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]
    for original, target in zip(published["roots"], roots):
        shutil.copytree(original, target)
    parent, local = tmp_path / "parent", tmp_path / "original"
    shutil.copytree(published["case"].local, parent)
    shutil.copytree(published["local"], local)
    return dict(
        published, roots=roots, parent=parent, local=local, cache=tmp_path / "cache"
    )


def stage(snapshot, **kwargs):
    options = {
        "geometry_recovery": snapshot["recovery"],
        "evaluation_scenes": 1,
        "windows_per_scene": 4,
        "attempt_id": "reuse",
        "timeout": 60,
        "backend": "local",
        "interval": 0.01,
        "storage": snapshot["case"].storage,
    }
    options.update(kwargs)
    return sealed.stage_sealed_inputs(
        options.pop("roots", snapshot["roots"]),
        options.pop("local", snapshot["cache"]),
        snapshot["parent"],
        **options,
    )


def reseal(snapshot, mutate):
    """Self-consistent hashes do not authorize a wrong policy or incomplete audit."""
    local = snapshot["local"]
    mutate(local)
    bundle = multi.read_json(local / "bundle.json")
    for item in bundle["files"]:
        item["sha256"] = sha256(local / item["path"])
    atomic_json(local / "bundle.json", bundle)
    digest = sha256(local / "bundle.json")
    ready = dict(
        snapshot["ready"],
        bundle_sha256=digest,
        snapshot="snapshots/" + digest,
        recipe_sha256=fingerprint(multi.read_json(local / "source/recipe.json")),
    )
    for root in snapshot["roots"]:
        target = Path(root) / ready["snapshot"]
        target.mkdir(parents=True)
        for name in ["bundle.json", *(item["path"] for item in bundle["files"])]:
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local / name, destination)
        atomic_json(Path(root) / "ready.json", ready)


def test_eight_nodes_stage_and_repair_without_building_windows_or_geometry(snapshot):
    roots = [snapshot["roots"][0], str(snapshot["cache"].parent / "new-output")]
    forbidden = AssertionError("Sealed reuse must not recompute source decisions")
    with (
        patch.object(multi, "WindowBuilder", side_effect=forbidden),
        patch.object(multi, "windows_for_policy", side_effect=forbidden),
        patch.object(recovery, "windows_for_policy", side_effect=forbidden),
        patch.object(multi, "ScanNetPPOnline", side_effect=forbidden),
        patch.object(multi, "load_frame", side_effect=forbidden),
        patch.object(multi, "load_geometry_frame", side_effect=forbidden),
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        results = list(
            pool.map(
                lambda rank: stage(
                    snapshot,
                    roots=roots,
                    local=snapshot["cache"] / f"node{rank}",
                    nodes=8,
                    node_rank=rank,
                ),
                range(8),
            )
        )
    assert results == [snapshot["ready"]] * 8
    for rank in range(8):
        receipt = multi.read_json(
            snapshot["cache"] / f"node{rank}/sealed_reuse_receipt.json"
        )
        assert receipt["ready"] == snapshot["ready"]
        assert receipt["window_selection_rerun"] is False
        assert receipt["source_audit_rerun"] is False
    assert multi.read_json(Path(roots[1]) / "ready.json") == snapshot["ready"]


def test_absent_ready_is_the_only_builder_fallback(snapshot):
    for root in snapshot["roots"]:
        (Path(root) / "ready.json").unlink()
    assert stage(snapshot) is None


def test_corrupt_and_conflicting_ready_do_not_fallback(snapshot):
    marker = Path(snapshot["roots"][1]) / "ready.json"
    marker.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError):
        stage(snapshot)
    atomic_json(marker, dict(snapshot["ready"], recipe_sha256="1" * 64))
    with pytest.raises(ValueError, match="mirrors disagree"):
        stage(snapshot)


def test_parent_identity_and_recovery_mode_cannot_change(snapshot):
    with pytest.raises(ValueError, match="parent/policy/recovery recipe"):
        stage(snapshot, geometry_recovery=not snapshot["recovery"])
    path = snapshot["parent"] / "bundle.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="parent/policy/recovery recipe"):
        stage(snapshot)


def test_existing_local_ready_cannot_be_replaced(snapshot):
    snapshot["cache"].mkdir()
    atomic_json(
        snapshot["cache"] / "input_ready.json",
        dict(snapshot["ready"], recipe_sha256="f" * 64),
    )
    with pytest.raises(ValueError, match="local ready differs"):
        stage(snapshot)


def test_incomplete_geometry_is_rejected_even_after_rehashing(snapshot):
    def mutate(local):
        path = local / "audit/multiframe.json"
        audit = multi.read_json(path)
        row = next(row for row in audit["scenes"] if row["window_count"])
        row["geometry_chunks"].clear()
        row.update(multi.shared._seal(row))
        atomic_json(path, audit)

    reseal(snapshot, mutate)
    with pytest.raises(ValueError, match="geometry audit is incomplete"):
        stage(snapshot)


def test_invalid_policy_cannot_hide_behind_ready_and_new_hash(snapshot):
    def mutate(local):
        path = local / "source/recipe.json"
        recipe = multi.read_json(path)
        recipe["window_policy"] = "eight_view_connected_v1"
        atomic_json(path, recipe)

    reseal(snapshot, mutate)
    with pytest.raises(ValueError, match="parent/policy/recovery recipe"):
        stage(snapshot)


def test_bad_record_bytes_are_repaired_from_the_other_mirror(snapshot):
    bundle = multi.read_json(snapshot["local"] / "bundle.json")
    item = next(row for row in bundle["files"] if "/records/" in row["path"])
    damaged = Path(snapshot["roots"][1]) / snapshot["ready"]["snapshot"] / item["path"]
    damaged.write_bytes(b"bad record")
    assert stage(snapshot) == snapshot["ready"]
    assert sha256(damaged) == item["sha256"]


def test_wrong_view_count_never_uses_the_fast_path(snapshot):
    with pytest.raises(ValueError, match="requires sixteen views"):
        stage(snapshot, views=8)


def test_transport_failure_is_not_a_cache_miss(snapshot):
    with (
        patch.object(snapshot["case"].storage, "list", side_effect=OSError("offline")),
        pytest.raises(OSError, match="offline"),
    ):
        stage(snapshot)
