"""Own trained intervention identity and the existing metric/render/timing path."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from test_paper_matrix_runner import FixedWindows, LocalRuntime, TinyReconstructor

from fvtr.data.scannetpp import data_transform_spec, data_transform_sha256
from fvtr.experiments import ablation_v19
from fvtr.io.artifacts import sha256
from fvtr.paper_eval import ablation, runner
from fvtr.paper_eval.study import BASE_HASHES, input_spec


SOURCE = {"version": 1, "files": 10, "sha256": "c" * 64}


def config(tmp_path):
    return ablation_v19.config(
        Path(__file__).resolve().parents[1],
        "no_scene_context",
        inputs={
            str(v): {"local": str(tmp_path / f"input{v}")} for v in (1, 2, 4, 8, 16)
        },
        deps=tmp_path / "deps",
        source_receipt=tmp_path / "parent.json",
        output=tmp_path / "training",
        destinations=["local-one", "local-two"],
    )


def source(tmp_path, cfg, mutate=None, *, step=4096, alias="final"):
    model = torch.nn.Linear(2, 2)
    policy, _ = ablation.validate_training_config(cfg)
    transform = data_transform_spec()
    contract = {
        "schema": "fvtr-training-v12",
        "module_ablation_version": 1,
        "model": copy.deepcopy(policy),
        "train": copy.deepcopy(cfg["train"]),
        "world_size": 64,
        "views": 16,
        "resolution": [1216, 1792],
        "dataset": "scannetpp",
        "data_transform": transform,
        "data_transform_sha256": data_transform_sha256(transform),
        "manifest_sha256": input_spec(16)["files"]["manifests/scannetpp.json"],
        "evaluation": {
            "window_sha256": input_spec(16)["files"][
                "manifests/scannetpp_eval_16v.json"
            ]
        },
        "initialization": {
            "source_pointer": {"sha256": ablation_v19.PARENT_SHA, "step": 1800}
        },
        "longrun": {"scientific_source": SOURCE},
        **BASE_HASHES,
    }
    if mutate:
        mutate(contract)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    path = tmp_path / "final.pt"
    torch.save(
        dict(
            model=model.state_dict(),
            step=step,
            contract=contract,
            contract_sha256=digest,
            source_tree=SOURCE,
        ),
        path,
    )
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        step=step,
        bytes=path.stat().st_size,
        sha256=sha256(path),
        path=f"checkpoints/step_{step:08d}_final.pt",
        contract_sha256=digest,
    )
    receipt = dict(
        schema="fvtr-inference-source-v1", alias=alias, pointer=pointer, path=str(path)
    )
    receipt_path = tmp_path / "source.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return model, cfg_path, receipt_path, pointer


def mocked_bases(monkeypatch):
    monkeypatch.setattr(ablation, "source_fingerprint", lambda **_: SOURCE)
    monkeypatch.setattr(
        ablation,
        "sha256",
        lambda path: BASE_HASHES[
            "encoder_sha256"
            if Path(path).name == "fastvithd_apple.safetensors"
            else "omega_sha256"
        ],
    )
    monkeypatch.setattr(ablation, "build_model", lambda _: torch.nn.Linear(2, 2))


def test_real_strict_loader_uses_own_final_and_retains_intervention_identity(
    tmp_path, monkeypatch
):
    cfg = config(tmp_path)
    original, cfg_path, receipt, pointer = source(tmp_path, cfg)
    mocked_bases(monkeypatch)
    model, identity = ablation.load_ablation_model(cfg_path, receipt, "deps")
    torch.testing.assert_close(
        model.state_dict(), original.state_dict(), rtol=0, atol=0
    )
    assert identity["model_identity"] == pointer["sha256"]
    assert identity["model_identity"] != runner.CHECKPOINT_SHA
    assert identity["module_ablation_mode"] == "no_scene_context"
    assert identity["training_parent_sha256"] == ablation_v19.PARENT_SHA
    assert identity["training_source_tree"] == SOURCE


@pytest.mark.parametrize(
    "defect", ["mode", "parent", "views", "budget", "manifest", "source"]
)
def test_wrong_trained_policy_parent_budget_or_data_is_rejected(
    tmp_path, monkeypatch, defect
):
    cfg = config(tmp_path)

    def mutate(contract):
        if defect == "mode":
            contract["model"]["module_ablation"]["mode"] = "no_query_context"
        elif defect == "parent":
            contract["initialization"]["source_pointer"]["sha256"] = "d" * 64
        elif defect == "views":
            contract["views"] = 8
        elif defect == "budget":
            contract["train"]["steps"] = 1024
        elif defect == "manifest":
            contract["manifest_sha256"] = "a" * 64
        else:
            contract["longrun"]["scientific_source"] = dict(SOURCE, sha256="f" * 64)

    _, cfg_path, receipt, _ = source(tmp_path, cfg, mutate)
    mocked_bases(monkeypatch)
    with pytest.raises(ValueError):
        ablation.load_ablation_model(cfg_path, receipt, "deps")


@pytest.mark.parametrize("step,alias", [(64, "final"), (4096, "best")])
def test_pilot_and_nonfinal_receipts_never_become_final_results(tmp_path, step, alias):
    _, cfg_path, receipt, _ = source(tmp_path, config(tmp_path), step=step, alias=alias)
    with pytest.raises(ValueError, match="final"):
        ablation.load_ablation_model(cfg_path, receipt, "deps")


def test_callback_model_uses_real_shared_metrics_previews_and_timing(
    tmp_path, monkeypatch
):
    data, model, runtime = FixedWindows(), TinyReconstructor(), LocalRuntime("cpu")
    monkeypatch.setattr(
        runner,
        "load_model",
        lambda *_: pytest.fail("Default checkpoint loader must not run"),
    )
    monkeypatch.setattr(runner, "dataset", lambda *_: data)
    monkeypatch.setattr(runner, "Runtime", lambda _: runtime)
    args = SimpleNamespace(
        output=str(tmp_path),
        model="ours",
        content_hw=[12, 18],
        views=2,
        replica=0,
        replicas=8,
        cpu_threads=1,
        device="cpu",
        cache="unused",
        deps="unused",
        da3_bundle=None,
        backend="local",
        warmup=1,
        iterations=1,
        cloud_points=256,
    )
    identity = dict(model_identity="b" * 64, module_ablation_mode="no_query_context")
    result = runner.run_replica(
        args, model_loader=lambda _: model, identity_callback=lambda *_: identity
    )
    assert result["status"] == "complete", result.get("traceback")
    assert (
        result["model_identity"] == "b" * 64
        and result["module_ablation_mode"] == "no_query_context"
    )
    assert len(result["rows"]) == 6 and len(result["timing"]) == 1
    assert result["rows"][0]["cloud_fscore_1cm"] == pytest.approx(1.0)
    assert (tmp_path / "samples/sample_000000/prediction.ply").is_file()
    assert model.forward_calls == 10 and runtime.closed
    invalid = runner.run_replica(
        args,
        model_loader=lambda _: model,
        identity_callback=lambda *_: dict(identity, views=1),
    )
    assert invalid["status"] == "failed" and "overwrite" in invalid["error"]


def test_custom_loader_requires_identity_and_cannot_override_protocol(tmp_path):
    args = SimpleNamespace(
        output=str(tmp_path),
        model="ours",
        content_hw=[1168, 1752],
        views=16,
        replica=0,
        replicas=8,
    )
    result = runner.run_replica(args, model_loader=lambda _: None)
    assert result["status"] == "failed" and "identity callback" in result["error"]
