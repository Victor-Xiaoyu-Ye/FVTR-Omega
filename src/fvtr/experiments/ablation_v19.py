"""Matched module retraining from the reviewed joint4 parent, never final4096."""

import copy
from pathlib import Path

import yaml

from fvtr.experiments.paper_v18 import PARENTS
from fvtr.paper_eval.study import digest, input_spec

SCHEMA = "fovea3r-module-ablation-v1"
ARMS = ("no_spatial_recovery", "no_query_context", "no_scene_context")
CORE_ARMS = ARMS[:2]
STEPS = 4096
PARENT_RUN, PARENT_STEP, PARENT_SHA = PARENTS["joint4"]
TEMPLATE_SHA = "e777e7f60c1b6d54fc48a871b46121442f469f57af3d4c8e9ed50a7d1069e95d"
DISABLED_GROUPS = {
    "full": (),
    "no_scene_context": ("scene_tokens",),
    "no_query_context": ("hr_memory", "scene_tokens"),
    "no_spatial_recovery": ("detail_skip", "detail_recovery"),
}


def plan():
    return {
        "schema": SCHEMA,
        "arms": list(ARMS),
        "default_arms": list(CORE_ARMS),
        "default_plan": "core",
        "parent": {"run": PARENT_RUN, "step": PARENT_STEP, "sha256": PARENT_SHA},
        "steps": STEPS,
        "nodes": 8,
        "processes_per_node": 8,
        "scene_parallel_size": 8,
        "content_hw": [1168, 1752],
        "views": 16,
        "scenes_per_update": 32,
        "full_result": "scannetpp_main16_v17_main16_20261112_startup_04",
        "interpretation": {
            "no_scene_context": "Remove scene conditioning; HR decoder reads 64 local memory keys only.",
            "no_query_context": "Remove the dependent HR-memory and Scene-Token path together.",
            "no_spatial_recovery": "Remove S2/S3 skip and S1/S2 detail paths; retain learned upsampling and DPT.",
        },
    }


def expected_data(views, additional):
    spec = input_spec(views)
    result = {
        "manifest_sha256": spec["files"]["manifests/scannetpp.json"],
        "window_sha256": spec["files"][f"manifests/scannetpp_eval_{views}v.json"],
        "additional_window_sha256": [
            input_spec(v)["files"][f"manifests/scannetpp_eval_{v}v.json"]
            for v in additional
        ],
    }
    if additional:
        result["additional_manifest_sha256"] = [
            input_spec(v)["files"]["manifests/scannetpp.json"] for v in additional
        ]
    return result


def config(project, mode, *, inputs, deps, source_receipt, output, destinations):
    if mode not in DISABLED_GROUPS:
        raise ValueError(f"Unknown module intervention: {mode}")
    if len(destinations) != 2 or len(set(destinations)) != 2:
        raise ValueError("Ablation requires two distinct publication roots")
    template = yaml.safe_load(
        (Path(project) / "configs/scannetpp_main16_v17.yaml").read_text(
            encoding="utf-8"
        )
    )
    if digest(template) != TEMPLATE_SHA:
        raise ValueError(
            "Reviewed main16 template changed; re-establish matched ablation settings"
        )
    cfg = copy.deepcopy(template)
    cfg["model"]["module_ablation"] = {"version": 1, "mode": mode}
    for name, file in (
        ("encoder_checkpoint", "fastvithd_apple.safetensors"),
        ("omega_checkpoint", "vggt_omega_1b_416_reproduce.pt"),
    ):
        cfg["model"][name] = str(Path(deps) / "checkpoints" / file)
    cfg["initialization"] = {
        "full_model_receipt": str(source_receipt),
        "expected_source_sha256": PARENT_SHA,
        "expected_source_step": PARENT_STEP,
    }
    path = lambda v, name: str(Path(inputs[str(v)]["local"]) / "manifests" / name)
    cfg["data"]["manifest"] = path(16, "scannetpp.json")
    cfg["evaluation"]["windows"] = path(16, "scannetpp_eval_16v.json")
    for item in cfg["evaluation"]["additional"]:
        v = item["views"]
        item["windows"] = path(v, f"scannetpp_eval_{v}v.json")
        item["data_override"]["manifest"] = path(v, "scannetpp.json")
    cfg["evaluation"]["expected_data"] = expected_data(16, [8, 4, 2, 1])
    cfg["train"]["steps"] = STEPS
    cfg["train"]["parameter_groups"] = [
        g
        for g in cfg["train"]["parameter_groups"]
        if g["name"] not in DISABLED_GROUPS[mode]
    ]
    cfg["runtime"].update(output_dir=str(output), destinations=list(destinations))
    # No environment placeholders remain: each node receives the same scientific
    # settings; only its explicitly local paths may differ.
    if "${" in yaml.safe_dump(cfg):
        raise ValueError("Unexpanded variable in ablation configuration")
    return cfg


def trusted_four(cfg, inputs):
    result = copy.deepcopy(cfg)
    local = Path(inputs["4"]["local"]) / "manifests"
    result["data"].update(
        views=4, manifest=str(local / "scannetpp.json"), window_policy="covisible4_v1"
    )
    result["evaluation"].update(
        windows=str(local / "scannetpp_eval_4v.json"),
        additional=[],
        expected_data=expected_data(4, []),
    )
    return result
