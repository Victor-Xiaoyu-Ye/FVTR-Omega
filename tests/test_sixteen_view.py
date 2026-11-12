"""Native16 complete-split edge evidence, immutable old anchors and failure safety."""

import copy
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import test_scannet_experiment as source_fixture
import yaml
from fvtr.data.scannet_windows import (
    EIGHT_POLICY,
    SIXTEEN_POLICY,
    geometry_directions,
    selected_edges,
    sixteen_view_windows,
)
from fvtr.data.scannetpp import ScanNetPPOnline, load_geometry_frame
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import atomic_json, sha256


def graph(count=50):
    frames = [f"frame{i:04d}" for i in range(count)]
    return dict(
        frames=frames,
        source_indices={f: i for i, f in enumerate(frames)},
        training_pairs=[
            list(p)
            for p in combinations(frames, 2)
            if int(p[1][-4:]) - int(p[0][-4:]) <= 8
        ],
    )


def test_connected_sixteen_graph_not_clique_and_no_repeat_or_ordinal_compression():
    scene = graph()
    windows = sixteen_view_windows(scene)
    assert windows and len({w[0] for w in windows}) == len(windows)
    assert all(len(w) == len(set(w)) == 16 for w in windows)
    assert windows == sixteen_view_windows(
        dict(scene, training_pairs=scene["training_pairs"][::-1])
    )
    assert (
        scene["source_indices"][windows[0][-1]] - scene["source_indices"][windows[0][0]]
        > 15
    )
    for window in windows:
        directions = geometry_directions(scene, window, SIXTEEN_POLICY)
        assert len(directions) < 16 * 15
        assert all((j, i) in directions for i, j in directions)
        assert all((j - 1, j) in directions for j in range(4, 16))
        assert all(
            sum((i, j) in directions for i in range(j)) >= 2 for j in range(4, 16)
        )
    # A long chain with a valid initial clique still has insufficient redundancy.
    chain = dict(
        scene,
        training_pairs=[list(p) for p in combinations(scene["frames"][:4], 2)]
        + [[scene["frames"][i], scene["frames"][i + 1]] for i in range(3, 49)],
    )
    assert sixteen_view_windows(chain) == []
    assert sixteen_view_windows(graph(15)) == []
    # A wide four-view seed must not hide a valid tight native16 sequence.
    for count in (16, 17, 20):
        tight = graph(count)
        assert len(sixteen_view_windows(tight)) == count - 15
    bad = dict(
        scene,
        training_pairs=scene["training_pairs"]
        + [[scene["frames"][0], scene["frames"][20]]],
    )
    with pytest.raises(ValueError, match="ordinals"):
        sixteen_view_windows(bad)


@pytest.fixture
def source():
    case = source_fixture.ScanNetPreparationTest()
    case.setUp()
    try:
        for name in case.recipe["scene_ids"]:
            path = case.source / name / "scene_meta.json"
            meta = multi.read_json(path)
            original = copy.deepcopy(meta["frames"][0])
            for i in range(10, 40):
                frame = f"DSC{i:05d}"
                entry = copy.deepcopy(original)
                entry.update(frame_name=frame, transform_matrix=np.eye(4).tolist())
                entry["transform_matrix"][0][3] = i * 0.001
                for key, folder, suffix in (
                    ("image", "images", "jpg"),
                    ("anon_mask", "anon_masks", "jpg"),
                    ("rendered_depth", "rendered_depth", "exr"),
                ):
                    entry[key] = f"{folder}/{frame}.{suffix}"
                    (case.source / name / entry[key]).write_bytes(
                        (case.source / name / original[key]).read_bytes()
                    )
                entry["file_path"] = entry["image"]
                meta["frames"].append(entry)
            covpath = "covisibility/v0/pairwise_covisibility--40x40.npy"
            covariance = np.full((40, 40), 80, np.float32)
            np.fill_diagonal(covariance, 100)
            np.save(case.source / name / covpath, covariance)
            meta["scene_modalities"]["pairwise_covisibility"]["scene_key"] = covpath
            atomic_json(path, meta)
        case.prepare()
        yield case
    finally:
        case.doCleanups()


def build(case, tmp_path, nodes=1, attempt="sixteen", views=16):
    roots = [str(tmp_path / "a"), str(tmp_path / "b")]

    def one(rank):
        return multi.prepare_inputs(
            roots,
            tmp_path / f"node{rank}",
            case.local,
            nodes=nodes,
            node_rank=rank,
            attempt_id=attempt,
            workers=1,
            timeout=90,
            interval=0.01,
            backend="local",
            storage=case.storage,
            evaluation_scenes=1,
            views=views,
        )

    with ThreadPoolExecutor(max_workers=nodes) as pool:
        ready = list(pool.map(one, range(nodes)))
    assert ready == [ready[0]] * nodes
    return tmp_path / "node0", roots, ready[0]


def dataset(local, split="train", **kwargs):
    return ScanNetPPOnline(
        local / multi.MANIFEST,
        split,
        views=16,
        window_policy=SIXTEEN_POLICY,
        resolution=(40, 48),
        content_resolution=(32, 40),
        backend="local",
        **kwargs,
    )


def materializer():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "prepare_sixteen", root / "scripts/prepare_multiframe_inputs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eight_node_full_parent_split_all_selected_edges_reader_and_reuse(
    source, tmp_path, monkeypatch
):
    monkeypatch.setattr(multi, "GEOMETRY_EDGES_PER_CHUNK", 64)
    raw_reads = []
    original = source.storage.read_bytes

    def read(uri, *args, **kwargs):
        raw_reads.append(str(uri))
        return original(uri, *args, **kwargs)

    with patch.object(source.storage, "read_bytes", side_effect=read):
        local, roots, ready = build(source, tmp_path, nodes=8)
    assert not any("/images/" in p.replace("\\", "/") for p in raw_reads)
    recipe = multi.read_json(local / "source/recipe.json")
    assert recipe["schema"] == "fvtr-scannetpp-multiframe-recipe-v4"
    multi.validate_payload(local, recipe)
    audit = multi.read_json(local / "audit/multiframe.json")
    parent = multi.read_json(source.local / multi.MANIFEST)
    manifest = multi.read_json(local / multi.MANIFEST)
    assert {s["id"]: s["split"] for s in parent["scenes"]} == {
        s["id"]: s["split"] for s in manifest["scenes"]
    }
    assert len(manifest["scenes"]) == 3 > recipe["evaluation_scenes"]
    assert audit["exclusions"] == []
    bundle = multi.read_json(local / "bundle.json")
    listed = {entry["path"] for entry in bundle["files"]}
    rows = {row["scene_id"]: row for row in audit["scenes"]}
    for split in ("train", "val"):
        data = dataset(local, split)
        count = 0
        for desc in data.scenes:
            record = data._scene_record(desc)
            count += len(record["training_windows"])
            row = rows[desc["id"]]
            expected = selected_edges(record, record["training_windows"])
            seen = []
            for number, chunk in enumerate(row["geometry_chunks"]):
                assert chunk["path"] in listed
                evidence = multi.read_json(local / chunk["path"])
                seen.extend(tuple(g["frame_ids"]) for g in evidence["geometry"])
                assert all(
                    [(d["source"], d["target"]) for d in g["directions"]]
                    == [(0, 1), (1, 0)]
                    for g in evidence["geometry"]
                )
                assert all(
                    d["passed"] for g in evidence["geometry"] for d in g["directions"]
                )
            assert seen == expected
            assert row["audited_edge_count"] == len(expected)
        assert audit["coverage"][split]["window_count"] == count
        assert audit["coverage"][split]["fraction"] == 1
        assert (
            audit["coverage"][split]["audited_directions"]
            == 2 * audit["coverage"][split]["audited_edges"]
        )
        sample = data[7]
        assert sample["images"].shape == (16, 3, 40, 48)
        assert len(set(sample["frame_ids"])) == 16 and sample["reference_index"] == 0
        assert sample["frame_indices"].tolist() != list(range(16))
        assert sample["content_rect"].tolist() == [4, 4, 32, 40]
    reports = [
        multi.read_json(tmp_path / f"node{i}/report.json")["report"] for i in range(8)
    ]
    assert sum(len(r["scenes"]) for r in reports) == 3
    assert all(r["failures"] == [] for r in reports)
    with patch.object(
        multi,
        "load_geometry_frame",
        side_effect=AssertionError("Reuse sealed geometry"),
    ):
        assert build(source, tmp_path, attempt="retry")[2] == ready
    # A selected training edge cannot vanish, even after recomputing receipt hashes.
    train = next(row for row in rows.values() if row["split"] == "train")
    path = local / train["geometry_chunks"][0]["path"]
    chunk = multi.read_json(path)
    chunk["geometry"][0]["directions"].pop()
    chunk = multi.shared._seal(chunk)
    atomic_json(path, chunk)
    train["geometry_chunks"][0]["content_sha256"] = chunk["content_sha256"]
    audit["scenes"] = [multi.shared._seal(row) for row in audit["scenes"]]
    atomic_json(local / "audit/multiframe.json", audit)
    with pytest.raises(ValueError, match="bidirectional"):
        multi.validate_payload(local, recipe)


def test_training_geometry_failure_is_fatal_and_dual_published(source, tmp_path):
    builder = multi.WindowBuilder(
        source.local, source.storage, source.roots, evaluation_scenes=1, views=16
    )
    train = next(n for n, d in builder.descriptors.items() if d["split"] == "train")
    target = builder.windows[train][0][0]
    original = multi.load_geometry_frame

    def corrupt(*args, **kwargs):
        value = original(*args, **kwargs)
        if args[2] == train and args[3]["frame_name"] == target:
            value["depth"] *= 0.5
        return value

    with (
        patch.object(multi, "load_geometry_frame", side_effect=corrupt),
        pytest.raises(ValueError, match="without exclusions"),
    ):
        build(source, tmp_path)
    report = multi.read_json(tmp_path / "node0/report.json")["report"]
    failure = next(f for f in report["failures"] if f["scene_id"] == train)
    assert failure["kind"] == "fatal_window_error"
    detail = failure["diagnostics"]
    assert detail["scope"] == "all_training_and_validation_window_edges"
    assert any(not d["passed"] for g in detail["geometry"] for d in g["directions"])
    for root in (tmp_path / "a", tmp_path / "b"):
        assert not (root / "ready.json").exists()
        diagnostic = (
            root / f"window-diagnostics/{detail['recipe_sha256']}/{train}/00000.json"
        )
        assert multi.read_json(diagnostic) == detail
        assert not (
            root / f"window-cache/{detail['recipe_sha256']}/{train}.json"
        ).exists()


def test_training_source_io_error_never_becomes_exclusion(source, tmp_path):
    builder = multi.WindowBuilder(
        source.local, source.storage, source.roots, evaluation_scenes=1, views=16
    )
    name = next(n for n, d in builder.descriptors.items() if d["split"] == "train")
    frame = builder.windows[name][0][0]
    (source.source / name / f"rendered_depth/{frame}.exr").unlink()
    with pytest.raises(ValueError, match="without exclusions"):
        build(source, tmp_path)
    report = multi.read_json(tmp_path / "node0/report.json")["report"]
    assert any(
        f["scene_id"] == name and f["kind"] == "fatal_window_error"
        for f in report["failures"]
    )
    assert not (tmp_path / "a/ready.json").exists()


def test_graph_exclusions_have_explicit_full_split_denominators(source, tmp_path):
    with (
        patch.object(multi, "windows_for_policy", return_value=[]),
        pytest.raises(ValueError, match="coverage insufficient"),
    ):
        build(source, tmp_path)
    audit = multi.read_json(tmp_path / "node0/quality_gate.json")
    assert audit["coverage"]["train"]["parent_scenes"] == 2
    assert audit["coverage"]["train"]["window_count"] == 0
    assert audit["coverage"]["val"]["parent_scenes"] == 1
    assert len(audit["exclusions"]) == 3
    assert all(
        row["exclusion"] == "no_sixteen_view_connected_window"
        for row in audit["scenes"]
    )
    assert not (tmp_path / "a/ready.json").exists()


def test_old_four_eight_anchor_bytes_and_materialized_actual_hashes(
    source, tmp_path, monkeypatch
):
    four, _, _ = build(source, tmp_path / "four", views=4)
    eight, _, _ = build(source, tmp_path / "eight", views=8)
    old = {
        str(p): p.read_bytes()
        for folder in (four, eight)
        for p in folder.rglob("*.json")
    }
    local, _, _ = build(source, tmp_path / "sixteen")
    monkeypatch.setenv("FVTR_FOUR_INPUT", str(four))
    monkeypatch.setenv("FVTR_EIGHT_INPUT", str(eight))
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(
        (root / "configs/scannetpp_quality_v16_joint8.yaml").read_text()
    )
    cfg["data"].update(views=16, window_policy=SIXTEEN_POLICY)
    cfg["evaluation"]["additional"].insert(
        0,
        dict(
            name="8v",
            views=8,
            windows="${FVTR_EIGHT_INPUT}/manifests/scannetpp_eval_8v.json",
            data_override=dict(
                manifest="${FVTR_EIGHT_INPUT}/manifests/scannetpp.json",
                window_policy=EIGHT_POLICY,
            ),
        ),
    )
    template, output = tmp_path / "template.yaml", tmp_path / "config.yaml"
    template.write_text(yaml.safe_dump(cfg))
    module = materializer()
    module.write_config(template, output, local)
    pinned = yaml.safe_load(output.read_text())["evaluation"]["expected_data"]
    assert pinned["manifest_sha256"] == sha256(local / multi.MANIFEST)
    assert pinned["window_sha256"] == sha256(
        local / "manifests/scannetpp_eval_16v.json"
    )
    assert (
        pinned["additional_manifest_sha256"]
        == [sha256(eight / multi.MANIFEST)] + [sha256(four / multi.MANIFEST)] * 3
    )
    assert pinned["additional_window_sha256"] == [
        sha256(eight / "manifests/scannetpp_eval_8v.json")
    ] + [sha256(four / f"manifests/scannetpp_eval_{v}v.json") for v in (4, 2, 1)]
    assert all(Path(p).read_bytes() == content for p, content in old.items())
    cfg["evaluation"]["additional"][0].pop("data_override")
    template.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="old manifests"):
        module.write_config(template, output, local)


def test_cli_prepares_both_old_anchors_and_full_sixteen_with_same_node_shard(
    tmp_path, monkeypatch
):
    module = materializer()
    four, eight = tmp_path / "four", tmp_path / "eight"
    monkeypatch.setenv("FVTR_FOUR_INPUT", str(four))
    monkeypatch.setenv("FVTR_EIGHT_INPUT", str(eight))
    config = {
        "data": {"views": 16, "window_policy": SIXTEEN_POLICY},
        "evaluation": {
            "additional": [
                {
                    "views": v,
                    "windows": str(
                        (eight if v == 8 else four)
                        / f"manifests/scannetpp_eval_{v}v.json"
                    ),
                    "data_override": {
                        "manifest": str((eight if v == 8 else four) / multi.MANIFEST),
                        "window_policy": EIGHT_POLICY if v == 8 else "covisible4_v1",
                    },
                }
                for v in (8, 4, 2, 1)
            ]
        },
    }
    template = tmp_path / "template.yaml"
    template.write_text(yaml.safe_dump(config))
    args = [
        "prepare_multiframe_inputs.py",
        "--root",
        "sixteen-a",
        "--root",
        "sixteen-b",
        "--parent-root",
        "parent-a",
        "--parent-root",
        "parent-b",
        "--parent-local",
        str(tmp_path / "parent"),
        "--local",
        str(tmp_path / "sixteen"),
        "--nodes",
        "8",
        "--node-rank",
        "7",
        "--attempt-id",
        "main16",
        "--config-template",
        str(template),
        "--config-output",
        str(tmp_path / "output.yaml"),
        "--anchor-local",
        str(four),
        "--anchor-root",
        "four-a",
        "--anchor-root",
        "four-b",
        "--eight-anchor-local",
        str(eight),
        "--eight-anchor-root",
        "eight-a",
        "--eight-anchor-root",
        "eight-b",
    ]
    monkeypatch.setattr(module.sys, "argv", args)
    with (
        patch.object(
            module, "stage_parent", return_value=tmp_path / "parent"
        ) as parent,
        patch.object(
            module, "prepare_inputs", return_value={"sealed": True}
        ) as prepare,
        patch.object(module, "stage_anchors", return_value={"sealed": True}) as anchors,
        patch.object(module, "stage_sealed_inputs", return_value=None) as sealed,
        patch.object(module, "write_config") as materialize,
    ):
        module.main()
    assert [call.kwargs["views"] for call in anchors.call_args_list] == [4, 8]
    assert [call.kwargs["views"] for call in prepare.call_args_list] == [16]
    assert all(
        call.kwargs["nodes"] == 8 and call.kwargs["node_rank"] == 7
        for call in [
            *anchors.call_args_list,
            *prepare.call_args_list,
            *sealed.call_args_list,
        ]
    )
    assert anchors.call_args_list[0].args[0] == ["four-a", "four-b"]
    assert anchors.call_args_list[1].args[0] == ["eight-a", "eight-b"]
    assert prepare.call_args_list[0].args[0] == ["sixteen-a", "sixteen-b"]
    assert parent.call_count == materialize.call_count == sealed.call_count == 1
    with (
        patch.object(module, "stage_parent", return_value=tmp_path / "parent"),
        patch.object(module, "stage_anchors"),
        patch.object(module, "stage_sealed_inputs", return_value={"sealed": True}),
        patch.object(
            module,
            "prepare_inputs",
            side_effect=AssertionError("ready must bypass builder"),
        ),
        patch.object(module, "write_config") as materialize,
    ):
        module.main()
    materialize.assert_called_once()


def test_geometry_loader_reuses_rgb_audit_but_checks_depth_mask_hash(source):
    builder = multi.WindowBuilder(
        source.local, source.storage, source.roots, evaluation_scenes=1, views=16
    )
    name = next(iter(builder.descriptors))
    record = builder.record(name)
    frame = record["frames"][0]
    entry = record["frame_entries"][frame]
    expected = record["payload_sha256"][frame]
    with patch.object(
        source.storage, "read_bytes", wraps=source.storage.read_bytes
    ) as reader:
        loaded = load_geometry_frame(
            source.storage, builder.manifest["roots"], name, entry, expected
        )
    assert "rgb" not in loaded and reader.call_count == 2
    assert all("images/" not in call.args[0] for call in reader.call_args_list)
    wrong = dict(expected, rendered_depth="0" * 64)
    with pytest.raises(ValueError, match="SHA256"):
        load_geometry_frame(
            source.storage, builder.manifest["roots"], name, entry, wrong
        )
