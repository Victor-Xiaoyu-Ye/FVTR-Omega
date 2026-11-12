"""Small node barriers must catch divergence before expensive preparation/model work."""

import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "main16_launch_sync", PROJECT / "scripts/check_main16_launch.py"
)
launch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launch)


def write_config(root):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("manifest", "windows", "old-manifest", "old-windows"):
        atomic_json(root / (name + ".json"), {"kind": name})
    pointer = {
        "schema": "fvtr-checkpoint-v1",
        "step": 1800,
        "bytes": 100,
        "sha256": "a" * 64,
        "contract_sha256": "b" * 64,
        "path": "checkpoints/step_00001800.pt",
    }
    atomic_json(
        root / "source.json",
        {
            "schema": "fvtr-inference-source-v1",
            "pointer": pointer,
            "path": str(root / "parent.pt"),
        },
    )
    cfg = {
        "model": {
            "name": "fastvithd_omega",
            "scene_parallel_size": 8,
            "encoder_checkpoint": str(root / "encoder.pt"),
            "omega_checkpoint": str(root / "omega.pt"),
            "scene_tokens": {"version": 2, "tokens": 8},
        },
        "initialization": {
            "full_model_receipt": str(root / "source.json"),
            "expected_source_sha256": "a" * 64,
        },
        "data": {
            "manifest": str(root / "manifest.json"),
            "views": 16,
            "resolution": [1216, 1792],
            "seed": 3419,
        },
        "evaluation": {
            "windows": str(root / "windows.json"),
            "at_start": True,
            "additional": [
                {
                    "name": "8v",
                    "views": 8,
                    "every": 250,
                    "windows": str(root / "old-windows.json"),
                    "data_override": {
                        "manifest": str(root / "old-manifest.json"),
                        "window_policy": "covisible8_connected_v1",
                    },
                }
            ],
            "expected_data": {
                "manifest_sha256": sha256(root / "manifest.json"),
                "window_sha256": sha256(root / "windows.json"),
                "additional_manifest_sha256": [sha256(root / "old-manifest.json")],
                "additional_window_sha256": [sha256(root / "old-windows.json")],
            },
        },
        "train": {"steps": 4096, "learning_rate": 1e-5, "accumulation_steps": 4},
        "longrun": {"max_device_memory_fraction": 0.85},
        "runtime": {
            "output_dir": str(root / "run"),
            "resume": False,
            "destinations": [str(root / "output"), "obs://bucket/run"],
            "device": "npu",
            "require_dual_write": True,
        },
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path, cfg


def run_nodes(tmp_path, configs=None):
    def run(node):
        return launch.wait_ready(
            Storage("local", retries=1),
            str(tmp_path / "shared"),
            node,
            8,
            tmp_path / f"local{node}.json",
            3,
            configs[node] if configs else None,
            poll_seconds=0.01,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run, node) for node in range(8)]
        return futures


@pytest.mark.parametrize("with_config", [False, True])
def test_eight_nodes_agree_with_node_local_paths(tmp_path, with_config):
    configs = (
        [write_config(tmp_path / f"node{node}")[0] for node in range(8)]
        if with_config
        else None
    )
    results = [future.result() for future in run_nodes(tmp_path, configs)]
    assert all(
        row["status"] == "ready" and row["peer_nodes"] == list(range(8))
        for row in results
    )
    assert all(row["source"] == results[0]["source"] for row in results)
    assert all(row["config"] == results[0]["config"] for row in results)
    for node in range(8):
        assert (
            json.loads((tmp_path / "shared" / f"node{node}.json").read_text())["node"]
            == node
        )


def test_config_mismatch_fails_all_nodes(tmp_path):
    configs = [write_config(tmp_path / f"node{node}")[0] for node in range(8)]
    cfg = yaml.safe_load(configs[7].read_text())
    cfg["train"]["learning_rate"] *= 2
    configs[7].write_text(yaml.safe_dump(cfg))
    futures = run_nodes(tmp_path, configs)
    for future in futures:
        with pytest.raises(ValueError, match="Main16 launch differs.*config"):
            future.result()


def test_source_mismatch_is_immediate_not_timeout(tmp_path, monkeypatch):
    source = {"sha256": "a" * 64, "files": 42, "version": 1}
    monkeypatch.setattr(launch, "source_fingerprint", lambda: source)
    atomic_json(
        tmp_path / "shared/node1.json",
        {
            "schema": launch.SCHEMA,
            "nodes": 2,
            "node": 1,
            "config": None,
            "source": dict(source, sha256="b" * 64),
        },
    )
    with pytest.raises(ValueError, match="node 1.*source"):
        launch.wait_ready(
            Storage("local"),
            str(tmp_path / "shared"),
            0,
            2,
            tmp_path / "local.json",
            10,
        )


def test_missing_node_times_out_and_names_pending(tmp_path, capsys):
    with pytest.raises(TimeoutError, match=r"pending nodes=\[1, 2\]"):
        launch.wait_ready(
            Storage("local"),
            str(tmp_path / "shared"),
            0,
            3,
            tmp_path / "local.json",
            0.1,
            poll_seconds=0.01,
        )
    assert '"pending_nodes": [1, 2]' in capsys.readouterr().out
    assert not (tmp_path / "local.json").exists()


def test_stale_own_attempt_is_not_overwritten(tmp_path):
    uri = tmp_path / "shared/node0.json"
    atomic_json(uri, {"previous": "immutable"})
    previous = uri.read_bytes()
    with pytest.raises(ValueError, match="fresh attempt/phase"):
        launch.wait_ready(
            Storage("local"), str(uri.parent), 0, 1, tmp_path / "local.json", 1
        )
    assert uri.read_bytes() == previous


@pytest.mark.parametrize("field", ["data", "evaluation", "initialization", "runtime"])
def test_scientific_changes_remain_in_identity(tmp_path, field):
    path, cfg = write_config(tmp_path)
    before = launch.config_identity(path)
    if field == "data":
        cfg[field]["views"] = 8
    elif field == "evaluation":
        cfg[field]["additional"][0]["every"] = 100
    elif field == "initialization":
        cfg[field]["continue_sample_stream"] = True
    else:
        cfg[field]["resume"] = True
    path.write_text(yaml.safe_dump(cfg))
    assert launch.config_identity(path) != before


@pytest.mark.parametrize("file", ["manifest", "windows", "old-manifest", "old-windows"])
def test_changed_local_data_is_rejected(tmp_path, file):
    path, _ = write_config(tmp_path)
    atomic_json(tmp_path / (file + ".json"), {"changed": True})
    with pytest.raises(ValueError, match="differs from its SHA256 pin"):
        launch.config_identity(path)


def test_wrong_initialization_pin_rejected(tmp_path):
    path, cfg = write_config(tmp_path)
    cfg["initialization"]["expected_source_sha256"] = "c" * 64
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Initialization receipt differs"):
        launch.config_identity(path)


def test_missing_evaluation_pin_rejected(tmp_path):
    path, cfg = write_config(tmp_path)
    cfg["evaluation"]["expected_data"]["additional_window_sha256"] = []
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="SHA256 pins are incomplete"):
        launch.config_identity(path)


def test_no_torch_import_in_fresh_process():
    source = (
        "import importlib.util,sys; "
        f"s=importlib.util.spec_from_file_location('launch',{str(SPEC.origin)!r}); "
        "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", source],
        check=True,
        cwd=PROJECT,
        env=dict(os.environ, PYTHONPATH=str(PROJECT / "src")),
    )


def test_real_main16_template_and_input_writer(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "main16_prepare_for_launch_test",
        PROJECT / "scripts/prepare_multiframe_inputs.py",
    )
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    identities = []
    for node in range(2):
        base = tmp_path / f"node{node}"
        _, synthetic = write_config(base)
        directories = {
            "FVTR_EXPERIMENT": base / "sixteen",
            "FVTR_FOUR_INPUT": base / "four",
            "FVTR_EIGHT_INPUT": base / "eight",
        }
        for key, directory in directories.items():
            monkeypatch.setenv(key, directory.as_posix())
            atomic_json(directory / "manifests/scannetpp.json", {"role": key})
            for views in (1, 2, 4, 8, 16):
                atomic_json(
                    directory / f"manifests/scannetpp_eval_{views}v.json",
                    {"role": key, "views": views},
                )
        for key, value in {
            "FVTR_DEPS": (base / "deps").as_posix(),
            "FVTR_FULL_MODEL_RECEIPT": (base / "source.json").as_posix(),
            "MAIN16_PARENT_SHA256": synthetic["initialization"][
                "expected_source_sha256"
            ],
            "FVTR_RUN_DIR": (base / "runs").as_posix(),
            "FVTR_CURRENT_OUTPUT": (base / "output").as_posix(),
            "FVTR_MIRROR_OUTPUT": "obs://bucket/run",
        }.items():
            monkeypatch.setenv(key, value)
        template = base / "budget-template.yaml"
        template.write_text(
            os.path.expandvars(
                (PROJECT / "configs/scannetpp_main16_v17.yaml").read_text(
                    encoding="utf-8"
                )
            ),
            encoding="utf-8",
        )
        output = base / "main16.yaml"
        prepare.write_config(template, output, directories["FVTR_EXPERIMENT"])
        identity = launch.config_identity(output)
        assert identity["data"]["views"] == 16
        assert identity["model"]["scene_parallel_size"] == 8
        assert len(identity["evaluation"]["additional"]) == 4
        identities.append(identity)
    assert identities[0] == identities[1]
