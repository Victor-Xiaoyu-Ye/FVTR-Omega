"""Eight real views: connected audited graphs, sealed data and fixed old anchors."""

import copy
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

import test_scannet_experiment as source_fixture
from fvtr.data.scannet_windows import (
    EIGHT_POLICY,
    eight_view_windows,
    geometry_directions,
)
from fvtr.data.scannetpp import ScanNetPPOnline
from fvtr.io import scannet_multiframe as multi
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.training.evaluation_specs import evaluation_data


def test_eight_real_frames_can_span_beyond_eight_ordinals_and_require_redundancy():
    frames = [str(i) for i in range(30)]
    scene = dict(
        frames=frames,
        source_indices={f: int(f) for f in frames},
        training_pairs=[
            [a, b] for a, b in combinations(frames, 2) if int(b) - int(a) <= 8
        ],
    )
    windows = eight_view_windows(scene)
    assert windows and all(len(set(w)) == 8 for w in windows)
    assert max(int(w[-1]) - int(w[0]) for w in windows) > 8
    assert len({w[0] for w in windows}) == len(windows)
    assert windows == eight_view_windows(
        dict(scene, training_pairs=scene["training_pairs"][::-1])
    )
    directions = geometry_directions(scene, windows[0], EIGHT_POLICY)
    assert 12 < len(directions) < 56
    assert all((b, a) in directions for a, b in directions)
    assert all(sum((i, j) in directions for i in range(j)) >= 2 for j in range(4, 8))
    with pytest.raises(ValueError, match="ordinals"):
        eight_view_windows(
            dict(scene, training_pairs=scene["training_pairs"] + [["0", "20"]])
        )
    assert (
        eight_view_windows(
            dict(scene, training_pairs=[[str(i), str(i + 1)] for i in range(29)])
        )
        == []
    )


def test_three_node_preparation_reader_reuse_and_old_anchor_pins(tmp_path, monkeypatch):
    case = source_fixture.ScanNetPreparationTest()
    case.setUp()
    try:
        for name in case.recipe["scene_ids"]:
            path = case.source / name / "scene_meta.json"
            meta = multi.read_json(path)
            original = copy.deepcopy(meta["frames"][0])
            for i in range(10, 24):
                f = f"DSC{i:05d}"
                entry = copy.deepcopy(original)
                entry.update(frame_name=f, transform_matrix=np.eye(4).tolist())
                entry["transform_matrix"][0][3] = i * 0.001
                for key, folder, suffix in (
                    ("image", "images", "jpg"),
                    ("anon_mask", "anon_masks", "jpg"),
                    ("rendered_depth", "rendered_depth", "exr"),
                ):
                    entry[key] = f"{folder}/{f}.{suffix}"
                    (case.source / name / entry[key]).write_bytes(
                        (case.source / name / original[key]).read_bytes()
                    )
                entry["file_path"] = entry["image"]
                meta["frames"].append(entry)
            covpath = "covisibility/v0/pairwise_covisibility--24x24.npy"
            covariance = np.full((24, 24), 80, np.float32)
            np.fill_diagonal(covariance, 100)
            np.save(case.source / name / covpath, covariance)
            meta["scene_modalities"]["pairwise_covisibility"]["scene_key"] = covpath
            atomic_json(path, meta)
        case.prepare()
        roots = [str(tmp_path / "eight-a"), str(tmp_path / "eight-b")]

        def prepare(rank):
            return multi.prepare_inputs(
                roots,
                tmp_path / f"node{rank}",
                case.local,
                nodes=3,
                node_rank=rank,
                attempt_id="eight",
                workers=1,
                timeout=30,
                interval=0.01,
                backend="local",
                storage=case.storage,
                evaluation_scenes=1,
                views=8,
            )

        with ThreadPoolExecutor(max_workers=3) as pool:
            ready = list(pool.map(prepare, range(3)))
        assert ready[0] == ready[1] == ready[2]
        local = tmp_path / "node0"
        recipe = multi.read_json(local / "source/recipe.json")
        multi.validate_payload(local, recipe)
        ds = ScanNetPPOnline(
            local / multi.MANIFEST,
            "val",
            views=8,
            window_policy=EIGHT_POLICY,
            window_manifest=local / "manifests/scannetpp_eval_8v.json",
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
        sample = ds[0]
        assert len(set(sample["frame_ids"])) == 8 and sample["reference_index"] == 0
        assert sample["images"].shape == (8, 3, 40, 48)
        assert torch.isfinite(sample["depth"]).all()
        training = ScanNetPPOnline(
            local / multi.MANIFEST,
            "train",
            views=8,
            window_policy=EIGHT_POLICY,
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
        assert len(set(training[27]["frame_ids"])) == 8
        with patch.object(
            multi, "load_frame", side_effect=AssertionError("No raw re-audit on reuse")
        ):
            assert (
                multi.prepare_inputs(
                    roots,
                    tmp_path / "again",
                    case.local,
                    nodes=1,
                    attempt_id="retry",
                    backend="local",
                    storage=case.storage,
                    evaluation_scenes=1,
                    views=8,
                )
                == ready[0]
            )
        # The 8v materializer pins the independent old four-view snapshot, not a
        # freshly selected 8v prefix with a different sample/scene denominator.
        four = tmp_path / "four"
        multi.prepare_inputs(
            [str(tmp_path / "four-a"), str(tmp_path / "four-b")],
            four,
            case.local,
            attempt_id="four",
            backend="local",
            storage=case.storage,
            evaluation_scenes=1,
        )
        monkeypatch.setenv("FVTR_FOUR_INPUT", str(four))
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "quality_materializer", root / "scripts/prepare_multiframe_inputs.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = tmp_path / "config.yaml"
        module.write_config(
            root / "configs/scannetpp_quality_v16_joint8.yaml", output, local
        )
        cfg = yaml.safe_load(output.read_text())
        assert (
            cfg["evaluation"]["expected_data"]["additional_manifest_sha256"]
            == [sha256(four / multi.MANIFEST)] * 3
        )
        assert cfg["evaluation"]["expected_data"]["manifest_sha256"] == sha256(
            local / multi.MANIFEST
        )
        extra = cfg["evaluation"]["additional"][0]
        assert evaluation_data(cfg["data"], extra)["window_policy"] == "covisible4_v1"
        with pytest.raises(ValueError, match="only select"):
            evaluation_data(
                cfg["data"], dict(extra, data_override={"resolution": [1, 1]})
            )
    finally:
        case.doCleanups()
