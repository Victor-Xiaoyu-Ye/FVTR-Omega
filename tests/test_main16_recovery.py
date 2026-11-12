"""Local v4 evidence migration and v5 exclusions; no OBS/NPU acceptance claim."""

import copy
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import test_sixteen_view as fixtures

from fvtr.data.scannet_windows import selected_edges
from fvtr.io import main16_recovery as recovery
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.visibility_geometry import WindowGeometryError

source = fixtures.source


def extend_training_source(case):
    """Five synthetic training scenes permit one explicit exclusion at80% coverage."""
    path = case.local / multi.MANIFEST
    manifest = multi.read_json(path)
    original = next(d for d in manifest["scenes"] if d["split"] == "train")
    original_record = multi.read_json(
        case.local / "manifests" / original["record_path"]
    )
    for name in ("dd03", "ee04", "ff05"):
        shutil.copytree(case.source / original["id"], case.source / name)
        meta_path = case.source / name / "scene_meta.json"
        metadata = multi.read_json(meta_path)
        metadata["scene_name"] = name
        atomic_json(meta_path, metadata)
        record = dict(
            copy.deepcopy(original_record), id=name, metadata_sha256=sha256(meta_path)
        )
        relative = f"records/{name}.json"
        record_path = case.local / "manifests" / relative
        atomic_json(record_path, record)
        descriptor = dict(
            copy.deepcopy(original),
            id=name,
            metadata_sha256=record["metadata_sha256"],
            record_path=relative,
            record_sha256=sha256(record_path),
            record_bytes=record_path.stat().st_size,
        )
        manifest["scenes"].append(descriptor)
    atomic_json(path, manifest)


def old_builder(case, tmp_path):
    roots = [str(tmp_path / "old-a"), str(tmp_path / "old-b")]
    b = multi.WindowBuilder(
        case.local, case.storage, roots, evaluation_scenes=1, views=16
    )
    b.local = tmp_path / "old-local"
    return b, roots


def recover(case, tmp_path, old, roots, nodes=1, attempt="recover"):
    destinations = [str(tmp_path / "new-a"), str(tmp_path / "new-b")]

    def run(rank):
        return multi.prepare_inputs(
            destinations,
            tmp_path / f"new-node{rank}",
            case.local,
            nodes=nodes,
            node_rank=rank,
            attempt_id=attempt,
            workers=1,
            timeout=180,
            interval=0.2,
            backend="local",
            storage=case.storage,
            evaluation_scenes=1,
            views=16,
            recovery_roots=roots,
            recovery_local=old.local,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        ready = list(pool.map(run, range(nodes)))
    assert ready == [ready[0]] * nodes
    return tmp_path / "new-node0", destinations


def fail_geometry(builder, name):
    frame = builder.windows[name][0][0]
    original = multi.load_geometry_frame

    def corrupt(*args, **kwargs):
        data = original(*args, **kwargs)
        if args[2] == name and args[3]["frame_name"] == frame:
            data["depth"] *= 0.5
        return data

    with patch.object(multi, "load_geometry_frame", side_effect=corrupt):
        with pytest.raises(WindowGeometryError) as error:
            builder.audit_scene(name)
    return error.value.details


def test_full_migration_reuses_geometry_and_keeps_fixed16_and_all_pending_scenes(
    source, tmp_path
):
    extend_training_source(source)
    old, roots = old_builder(source, tmp_path)
    bad = next(n for n, d in old.descriptors.items() if d["split"] == "train")
    details = fail_geometry(old, bad)
    for name in old.descriptors:
        if name != bad:
            old.audit_scene(name)
    before = {str(f): sha256(f) for root in roots for f in Path(root).rglob("*.json")}
    with patch.object(
        multi,
        "load_geometry_frame",
        side_effect=AssertionError("must reuse raw geometry"),
    ):
        local, _ = recover(source, tmp_path, old, roots, nodes=8)
    assert before == {
        str(f): sha256(f) for root in roots for f in Path(root).rglob("*.json")
    }
    recipe = multi.read_json(local / "source/recipe.json")
    assert recipe["schema"] == recovery.SCHEMA
    assert recovery.legacy_recipe(recipe) == old.recipe
    multi.validate_payload(local, recipe)
    with patch.object(
        multi.ScanNetPPOnline, "_scene_record", side_effect=AssertionError("no semantic window replay")
    ), patch.object(
        multi, "windows_for_policy", side_effect=AssertionError("no builder window replay")
    ):
        fast = multi.WindowBuilder(
            source.local, source.storage, [str(tmp_path / "new-a"), str(tmp_path / "new-b")],
            evaluation_scenes=1, views=16, recovery_roots=roots, recovery_local=old.local,
            prepared_windows=old.windows,
        )
        assert fast.recipe == recipe
        multi.validate_payload(local, recipe, source=source.local, prepared_windows=old.windows)
    audit = multi.read_json(local / "audit/multiframe.json")
    assert len(audit["scenes"]) == 6
    assert audit["coverage"]["train"]["fraction"] == 0.8
    assert audit["selected_evaluation_scenes"] == old.selected
    assert audit["exclusions"] == [
        {"scene_id": bad, "split": "train", "exclusion": recovery.EXCLUSION}
    ]
    row = next(r for r in audit["scenes"] if r["scene_id"] == bad)
    payload = multi.read_json(local / row["quarantine"]["path"])
    assert payload["geometry_failure"] == details
    assert payload["source_diagnostic_sha256"] == multi.fingerprint(details)
    assert row["quarantine"]["coverage"]["failed_edges"]
    assert row["audited_edge_count"] == 0
    for row in audit["scenes"]:
        for descriptor in row["geometry_chunks"]:
            chunk = multi.read_json(local / descriptor["path"])
            assert chunk["recovery_provenance"][
                "source_recipe_sha256"
            ] == multi.fingerprint(old.recipe)
    with patch.object(
        multi, "load_geometry_frame", side_effect=AssertionError("sealed retry")
    ), patch.object(
        multi, "windows_for_policy", side_effect=AssertionError("reuse cached plan")
    ):
        recover(source, tmp_path, old, roots, attempt="retry")


def test_partial_legacy_chunks_reuse_and_complete_missing_work(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr(multi, "GEOMETRY_EDGES_PER_CHUNK", 64)
    old, roots = old_builder(source, tmp_path)
    for name in old.descriptors:
        old.audit_scene(name)
    name = next(iter(old.descriptors))
    number = 1
    relative = multi.geometry_chunk_paths(old.recipe, name, number)[0]
    for root in [old.local, *map(Path, roots)]:
        (root / relative).unlink()
    original = multi.measure_pair
    with patch.object(multi, "measure_pair", wraps=original) as measured:
        local, _ = recover(source, tmp_path, old, roots)
    assert measured.call_count == 128
    multi.validate_payload(local, multi.read_json(local / "source/recipe.json"))


def test_fixed16_geometry_failure_is_fatal_and_broadcast_immediately(source, tmp_path):
    old, roots = old_builder(source, tmp_path)
    fail_geometry(old, old.selected[0])
    with pytest.raises(RuntimeError, match="failed immediately"):
        recover(source, tmp_path, old, roots)
    failure = multi.read_json(tmp_path / "new-node0/audit_failure.json")
    assert old.selected[0] in str(failure)
    assert not (tmp_path / "new-a/ready.json").exists()


@pytest.mark.parametrize(
    "exception",
    [OSError("read failed"), ValueError("SHA256 differs"), ValueError("shape differs")],
)
def test_io_and_payload_errors_never_become_quality_exclusions(
    source, tmp_path, exception
):
    old, roots = old_builder(source, tmp_path)
    with patch.object(multi, "load_geometry_frame", side_effect=exception):
        with pytest.raises(RuntimeError, match="failed immediately"):
            recover(source, tmp_path, old, roots)
    assert not list((tmp_path / "new-a").glob("quarantine-cache/**/*.json"))
    assert not (tmp_path / "new-a/ready.json").exists()
    failure = multi.read_json(tmp_path / "new-node0/audit_failure.json")
    assert failure["failure"]["error_type"] == type(exception).__name__


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(source_record_sha256="0" * 64),
        lambda d: d.update(
            protocol=dict(d["protocol"], max_median_relative_z_error=0.2)
        ),
        lambda d: d["geometry"].pop(),
        lambda d: d["geometry"][0]["directions"].pop(),
        lambda d: d["geometry"][0]["directions"][0].update(overlap_fraction=100),
        lambda d: d["geometry"][0]["directions"][0].update(source_frame_id="forged"),
    ],
)
def test_negative_evidence_cannot_quarantine_if_malformed(source, tmp_path, mutate):
    old, roots = old_builder(source, tmp_path)
    name = next(n for n, d in old.descriptors.items() if d["split"] == "train")
    details = fail_geometry(old, name)
    mutate(details)
    with pytest.raises((ValueError, KeyError)):
        recovery.validate_diagnostic(
            details,
            old.recipe,
            old.record(name),
            old.descriptors[name]["record_sha256"],
            old.windows[name],
        )


def test_import_provenance_cannot_relabel_an_unrelated_receipt(source, tmp_path):
    old, roots = old_builder(source, tmp_path)
    name = next(iter(old.descriptors))
    old.audit_scene(name)
    record = old.record(name)
    edges = selected_edges(record, old.windows[name])
    recipe = recovery.enable_recipe(old.recipe)
    src = recovery.RecoverySource(source.storage, roots, old.local, recipe)
    chunk = src.chunk(name, record, 0, edges, recipe)
    chunk["recovery_provenance"]["source_content_sha256"] = "0" * 64
    chunk = multi.shared._seal(chunk)
    with pytest.raises(ValueError, match="provenance"):
        multi.validate_geometry_chunk(chunk, recipe, record, 0, edges)
